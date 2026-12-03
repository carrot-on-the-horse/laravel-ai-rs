//! Ported from tests/Feature/Tools/LoadSkillTest.php.
//!
//! PHP writes each test's skills into `base_path('skills-<random>')`; here they go into a
//! temporary directory. PHP's `Closure|Skill|string` sources are `SkillSource`s, and a closure
//! returns a `Vec<Skill>`, so "keyed closure results" are two closures returning one skill each.
//! The frontmatter is read with a small YAML reader, and invalid YAML is `Error::Parse` naming the
//! file, from `LoadSkill::skills()`.
//!
//! Skipped: none.

use std::path::{Path, PathBuf};

use laravel::testing::prelude::*;
use laravel_ai_rs::skills::{Skill, SkillSource};
use laravel_ai_rs::tools::LoadSkill;
use laravel_ai_rs::{Agent, Error, Tool, ToolRequest};
use serde_json::{Value, json};

struct Skills {
    dir: tempfile::TempDir,
}

impl Skills {
    fn new() -> Self {
        Self { dir: tempfile::tempdir().unwrap() }
    }

    fn path(&self) -> PathBuf {
        self.dir.path().to_path_buf()
    }

    /// The `skill()` helper: a skill directory holding a `SKILL.md`.
    fn skill(&self, directory: &str, frontmatter: &str, body: &str) -> PathBuf {
        let path = self.dir.path().join(directory);
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(path.join("SKILL.md"), format!("---\n{frontmatter}\n---\n\n{body}")).unwrap();
        path
    }

    fn tool(&self) -> LoadSkill {
        LoadSkill::new([self.path()])
    }
}

/// The `bundle()` helper.
fn bundle(path: &Path, file: &str, contents: impl AsRef<[u8]>) {
    let target = path.join(file);
    std::fs::create_dir_all(target.parent().unwrap()).unwrap();
    std::fs::write(target, contents).unwrap();
}

fn request(arguments: Value) -> ToolRequest {
    let Value::Object(map) = arguments else { unreachable!() };
    ToolRequest::new(map)
}

async fn handle(tool: &LoadSkill, arguments: Value) -> String {
    tool.handle(request(arguments)).await.unwrap()
}

fn name_schema(tool: &LoadSkill) -> Value {
    let schema = tool.schema();
    schema.iter().find(|(name, _)| name == "name").unwrap().1.to_value()
}

#[test]
fn it_lists_every_discovered_skill_alphabetically_in_its_description() {
    let skills = Skills::new();
    skills.skill("pdf", "name: pdf\ndescription: 'Extract PDF text. Use when: handling PDFs.'", "Body.");
    skills.skill("audit", "name: audit\ndescription: Review invoices.", "Body.");

    assert_eq!(
        skills.tool().description(),
        "Load a skill's instructions before performing a task matching the skill's description. Pass a path to read one of the skill's bundled files instead.\n\n\
         Available skills:\n\
         - audit: Review invoices.\n\
         - pdf: Extract PDF text. Use when: handling PDFs."
    );
}

#[tokio::test]
async fn it_returns_a_skill_body_without_its_frontmatter_and_lists_the_bundled_files() {
    let skills = Skills::new();
    let path = skills.skill("pdf", "name: pdf\ndescription: Extract PDF text.", "# Extracting\n\nRun the script.");

    bundle(&path, "references/spec.md", "Spec.");
    bundle(&path, "scripts/extract.py", "print(1)");

    let result = handle(&skills.tool(), json!({"name": "pdf"})).await;

    assert!(result.contains("<skill_content name=\"pdf\">"));
    assert!(result.contains("# Extracting"));
    assert!(!result.contains("description: Extract PDF text."));
    assert!(result.contains("Run the script.\n\n<skill_resources>\nreferences/spec.md\nscripts/extract.py\n</skill_resources>"));
}

#[tokio::test]
async fn it_reads_a_file_bundled_with_a_skill() {
    let skills = Skills::new();
    let path = skills.skill("pdf", "name: pdf\ndescription: Extract PDF text.", "Body.");

    bundle(&path, "references/spec.md", "The spec.");

    assert_eq!(handle(&skills.tool(), json!({"name": "pdf", "path": "references/spec.md"})).await, "The spec.");
}

#[tokio::test]
async fn it_will_not_read_a_binary_or_oversized_bundled_file() {
    let skills = Skills::new();
    let path = skills.skill("pdf", "name: pdf\ndescription: Extract PDF text.", "Body.");

    bundle(&path, "assets/logo.png", b"\x89PNG\x00\xff");
    bundle(&path, "references/huge.md", "a".repeat(256 * 1024 + 1));

    let tool = skills.tool();

    assert_eq!(
        handle(&tool, json!({"name": "pdf", "path": "assets/logo.png"})).await,
        "File [assets/logo.png] appears to be binary and cannot be read as text."
    );
    assert_eq!(
        handle(&tool, json!({"name": "pdf", "path": "references/huge.md"})).await,
        "File [references/huge.md] is too large to read inline."
    );
}

#[tokio::test]
async fn it_will_not_read_a_binary_or_oversized_in_memory_file() {
    let tool = LoadSkill::new([Skill::new("pdf", "Extract PDF text.", "Body.")
        .with_files([("logo.png", b"\x89PNG\x00\xff".to_vec()), ("huge.md", "a".repeat(256 * 1024 + 1).into_bytes())])]);

    assert_eq!(
        handle(&tool, json!({"name": "pdf", "path": "logo.png"})).await,
        "File [logo.png] appears to be binary and cannot be read as text."
    );
    assert_eq!(handle(&tool, json!({"name": "pdf", "path": "huge.md"})).await, "File [huge.md] is too large to read inline.");
}

#[tokio::test]
async fn it_will_not_read_a_file_outside_of_the_skill_directory() {
    let skills = Skills::new();
    skills.skill("pdf", "name: pdf\ndescription: Extract PDF text.", "Body.");
    skills.skill("secret", "name: secret\ndescription: Secrets.", "Do not leak.");

    assert_eq!(
        handle(&skills.tool(), json!({"name": "pdf", "path": "../secret/SKILL.md"})).await,
        "File [../secret/SKILL.md] is not bundled with skill [pdf]."
    );
}

#[test]
fn it_skips_a_skill_without_a_description_but_loads_one_whose_name_does_not_match_its_directory() {
    let skills = Skills::new();
    skills.skill("no-description", "name: no-description", "Body.");
    skills.skill("renamed", "name: actual-name\ndescription: Still loads.", "Body.");

    assert_eq!(name_schema(&skills.tool())["enum"], json!(["actual-name"]));
}

#[tokio::test]
async fn it_resolves_object_and_closure_sources_and_lets_the_earliest_source_win_a_collision() {
    let skills = Skills::new();
    skills.skill("pdf", "name: pdf\ndescription: From the directory.", "Body.");

    let tool = LoadSkill::new([
        SkillSource::from(Skill::new("invoices", "Review invoices.", "Check the totals.").with_files([("notes.md", "Notes.")])),
        SkillSource::using(|| vec![Skill::new("pdf", "From the closure.", "Closure body.")]),
        SkillSource::from(skills.path()),
    ]);

    let description = tool.description();
    assert!(description.contains("- pdf: From the closure."));
    assert!(!description.contains("From the directory."));

    let instructions = handle(&tool, json!({"name": "invoices"})).await;
    assert!(instructions.contains("Check the totals."));
    assert!(instructions.contains("<skill_resources>\nnotes.md\n</skill_resources>"));

    assert_eq!(handle(&tool, json!({"name": "invoices", "path": "notes.md"})).await, "Notes.");
}

#[test]
fn it_lets_the_earliest_source_win_a_collision_between_keyed_closure_results() {
    let tool = LoadSkill::new([
        SkillSource::using(|| vec![Skill::new("pdf", "From the first closure.", "First.")]),
        SkillSource::using(|| vec![Skill::new("pdf", "From the second closure.", "Second.")]),
    ]);

    assert!(tool.description().contains("- pdf: From the first closure."));
}

#[tokio::test]
async fn it_keeps_a_numeric_skill_name_a_string_in_the_schema() {
    let tool = LoadSkill::new([Skill::new("123", "Numeric.", "Body.")]);

    assert_eq!(name_schema(&tool)["enum"], json!(["123"]));
    assert!(handle(&tool, json!({"name": "123"})).await.contains("<skill_content name=\"123\">"));
}

#[tokio::test]
async fn it_reports_an_unknown_skill_and_an_empty_source() {
    let skills = Skills::new();

    assert_eq!(handle(&skills.tool(), json!({"name": "missing"})).await, "Skill [missing] does not exist.");
    assert!(name_schema(&skills.tool()).get("enum").is_none());
}

/// The test app's base path is the crate root, so `resources/skills` is written there.
fn resources_app() -> Application {
    Application::configure().for_testing(env!("CARGO_MANIFEST_DIR")).create()
}

#[laravel::test(app = resources_app)]
async fn it_discovers_skills_in_the_resources_directory_by_default() {
    let skills = laravel::config().app.resource_path("skills");
    std::fs::create_dir_all(skills.join("pdf")).unwrap();
    std::fs::write(skills.join("pdf/SKILL.md"), "---\nname: pdf\ndescription: Extract PDF text.\n---\n\nBody.").unwrap();

    let description = LoadSkill::default().description();

    std::fs::remove_dir_all(laravel::config().app.resource_path("skills")).unwrap();
    let _ = std::fs::remove_dir(laravel::config().app.resource_path(""));

    assert!(description.contains("- pdf: Extract PDF text."), "{description}");
}

#[test]
fn it_parses_frontmatter_as_yaml() {
    let skills = Skills::new();
    skills.skill("comment", "name: comment # trailing comment\ndescription: Strips comments.", "Body.");
    skills.skill("multiline", "name: multiline\ndescription: \"Spans\n  two lines.\"", "Body.");
    skills.skill("escaped", "name: escaped\ndescription: 'The team''s invoices.'", "Body.");
    skills.skill("folded", "name: folded\ndescription: > # a comment\n  Folded text.", "Body.");

    let description = skills.tool().description();
    assert!(description.contains("- comment: Strips comments."));
    assert!(description.contains("- multiline: Spans two lines."));
    assert!(description.contains("- escaped: The team's invoices."));
    assert!(description.contains("- folded: Folded text."));
}

#[test]
fn it_throws_on_frontmatter_that_is_not_valid_yaml() {
    let skills = Skills::new();
    let path = skills.skill("pdf", "name: pdf\ndescription: Use when: handling PDFs.", "Body.");

    let tool = skills.tool();
    let Err(Error::Parse(message)) = tool.skills() else { panic!("expected a parse error") };

    let file = std::fs::canonicalize(&path).unwrap().join("SKILL.md");
    assert!(message.contains(&file.display().to_string()), "{message}");
}

#[tokio::test]
async fn it_lists_no_resources_for_a_skill_pointed_at_a_missing_directory() {
    let skills = Skills::new();
    let tool = LoadSkill::new([Skill::new("ghost", "Gone.", "Body.").with_path(skills.path().join("missing"))]);

    let result = handle(&tool, json!({"name": "ghost"})).await;

    assert!(result.contains("Body."));
    assert!(!result.contains("<skill_resources>"));
}

#[test]
fn it_squishes_every_skill_description_into_one_catalog_line() {
    let skills = Skills::new();
    skills.skill("pdf", "description: >\n  Extract PDF text.\n\n  Use when handling PDFs.\nname: pdf", "Body.");

    let tool = LoadSkill::new([SkillSource::from(skills.path()), Skill::new("audit", "Review invoices.\n  Flag duplicates.", "Body.").into()]);

    let description = tool.description();
    assert!(description.contains("- audit: Review invoices. Flag duplicates.\n"), "{description}");
    assert!(description.ends_with("- pdf: Extract PDF text. Use when handling PDFs."), "{description}");
}

struct NoSkills;

impl Agent for NoSkills {
    fn instructions(&self) -> String {
        String::new()
    }
}

#[test]
fn an_agent_without_skills_does_not_receive_the_load_skill_tool() {
    assert!(LoadSkill::merge_into(Vec::new(), &NoSkills).is_empty());
}

//! The tool that loads an agent's skills (PHP's `Laravel\Ai\Tools\LoadSkill`).

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, OnceLock};

use crate::json_schema::{JsonSchema, Type};
use crate::skills::{Skill, SkillSource};
use crate::tool::{Tool, ToolError, ToolRequest};
use crate::{Agent, Error};

/// The most bytes read from a bundled file.
pub const MAX_BYTES: usize = 256 * 1024;

/// Offers the model a catalog of skills, and loads a skill's instructions or one of its bundled
/// files when called.
pub struct LoadSkill {
    sources: Vec<SkillSource>,
    skills: OnceLock<Result<BTreeMap<String, Skill>, String>>,
}

impl Default for LoadSkill {
    /// Loads the skills in the application's `resources/skills` directory.
    fn default() -> Self {
        Self::new(Vec::<SkillSource>::new())
    }
}

impl LoadSkill {
    /// A tool loading the skills of `sources`, the earliest source winning a name used twice.
    /// Without sources, it loads the skills in `resources/skills`.
    pub fn new<S: Into<SkillSource>>(sources: impl IntoIterator<Item = S>) -> Self {
        Self { sources: sources.into_iter().map(Into::into).collect(), skills: OnceLock::new() }
    }

    /// PHP's `LoadSkill::mergeInto()`: `tools` plus a tool loading the agent's skills. When the
    /// tools already hold a `LoadSkill`, the skills are merged into it, with a warning.
    pub fn merge_into(mut tools: Vec<Arc<dyn Tool>>, agent: &dyn Agent) -> Vec<Arc<dyn Tool>> {
        let skills = agent.skills();
        if skills.is_empty() {
            return tools;
        }

        for tool in tools.iter_mut() {
            if let Some(existing) = tool.as_load_skill() {
                tracing::warn!(
                    "Agent [{}] declares both skills and a LoadSkill tool; its skills were merged into that tool.",
                    agent.name()
                );
                *tool = Arc::new(existing.with_skills(skills));
                return tools;
            }
        }

        tools.push(Arc::new(LoadSkill::new(skills)));
        tools
    }

    /// A copy of the tool that also loads `sources`.
    pub fn with_skills<S: Into<SkillSource>>(&self, sources: impl IntoIterator<Item = S>) -> Self {
        let mut all = if self.sources.is_empty() { vec![SkillSource::Resources] } else { self.sources.clone() };
        all.extend(sources.into_iter().map(Into::into));
        Self { sources: all, skills: OnceLock::new() }
    }

    /// Every skill the tool loads, by name. Fails when a skill's frontmatter is not valid YAML.
    pub fn skills(&self) -> Result<&BTreeMap<String, Skill>, Error> {
        self.skills.get_or_init(|| self.resolve().map_err(|e| e.to_string())).as_ref().map_err(|e| Error::Parse(e.clone()))
    }

    fn resolve(&self) -> Result<BTreeMap<String, Skill>, Error> {
        let defaults = [SkillSource::Resources];
        let sources = if self.sources.is_empty() { &defaults[..] } else { &self.sources[..] };
        let mut skills = BTreeMap::new();

        for source in sources {
            let found = match source {
                SkillSource::Skill(skill) => vec![skill.clone()],
                SkillSource::Using(closure) => closure(),
                SkillSource::Directory(directory) => discover(directory)?,
                SkillSource::Resources => discover(&laravel::config().app.resource_path("skills"))?,
            };
            for skill in found {
                skills.entry(skill.name.clone()).or_insert(skill);
            }
        }

        Ok(skills)
    }

    /// The tool's description, failing when a skill can't be read.
    pub fn try_description(&self) -> Result<String, Error> {
        let mut lines = vec![
            "Load a skill's instructions before performing a task matching the skill's description. Pass a path to read one of the skill's bundled files instead.\n\nAvailable skills:".to_string(),
        ];
        for skill in self.skills()?.values() {
            lines.push(format!("- {}: {}", skill.name, squish(&skill.description)));
        }
        Ok(lines.join("\n"))
    }

    fn instructions(skill: &Skill) -> String {
        let resources = resources(skill);
        let resources = if resources.is_empty() {
            String::new()
        } else {
            format!(
                "\n\n<skill_resources>\n{}\n</skill_resources>\nRead one of these files by calling this tool again with the skill name and the file's path.",
                resources.join("\n")
            )
        };

        format!("<skill_content name=\"{}\">\n{}{}\n</skill_content>", skill.name, skill.instructions, resources)
    }

    fn resource(skill: &Skill, path: &str) -> String {
        let contents = match skill.files.get(path) {
            Some(contents) => Some(contents.clone()),
            None => read(skill, path),
        };

        match contents {
            None => format!("File [{path}] is not bundled with skill [{}].", skill.name),
            Some(bytes) if bytes.len() > MAX_BYTES => format!("File [{path}] is too large to read inline."),
            Some(bytes) => String::from_utf8(bytes).unwrap_or_else(|_| format!("File [{path}] appears to be binary and cannot be read as text.")),
        }
    }
}

#[async_trait::async_trait]
impl Tool for LoadSkill {
    /// The skill catalog. When a skill can't be read, it is the error's message instead; the
    /// call itself then fails with it.
    fn description(&self) -> String {
        self.try_description().unwrap_or_else(|e| e.to_string())
    }

    fn schema(&self) -> Vec<(String, Type)> {
        let mut name = JsonSchema::string().description("The name of the skill to load.").required();

        // An empty enum matches no value at all and is rejected outright under strict schemas...
        let names: Vec<String> = self.skills().map(|s| s.keys().cloned().collect()).unwrap_or_default();
        if !names.is_empty() {
            name = name.enum_values(names);
        }

        vec![
            ("name".into(), name),
            ("path".into(), JsonSchema::string().description("A bundled file path listed by the skill, read instead of the skill's instructions.")),
        ]
    }

    fn as_load_skill(&self) -> Option<&LoadSkill> {
        Some(self)
    }

    async fn handle(&self, request: ToolRequest) -> Result<String, ToolError> {
        let name = request_string(&request, "name");
        let skills = self.skills().map_err(|e| ToolError::new(e.to_string()))?;

        let Some(skill) = skills.get(&name) else {
            return Ok(format!("Skill [{name}] does not exist."));
        };

        let path = request_string(&request, "path");

        Ok(if path.trim().is_empty() { Self::instructions(skill) } else { Self::resource(skill, &path) })
    }
}

/// PHP's `$request->string($key)`: a scalar argument as text, else empty.
fn request_string(request: &ToolRequest, key: &str) -> String {
    match request.get(key) {
        Some(serde_json::Value::String(text)) => text.clone(),
        Some(serde_json::Value::Number(n)) => n.to_string(),
        Some(serde_json::Value::Bool(true)) => "1".into(),
        _ => String::new(),
    }
}

/// PHP's `Str::squish()`.
fn squish(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The skills in `directory`'s subdirectories, in name order.
fn discover(directory: &Path) -> Result<Vec<Skill>, Error> {
    let Ok(entries) = std::fs::read_dir(directory) else {
        return Ok(Vec::new());
    };

    let mut directories: Vec<_> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| path.join("SKILL.md").is_file())
        .filter(|path| !path.file_name().is_some_and(|n| n.to_string_lossy().starts_with('.')))
        .collect();
    directories.sort();

    let mut skills = Vec::new();
    for path in directories {
        skills.extend(Skill::from_directory(&path)?);
    }
    Ok(skills)
}

/// A file in the skill's directory, read one byte past the limit so oversized files show. `None`
/// when the file is missing or outside the directory.
fn read(skill: &Skill, path: &str) -> Option<Vec<u8>> {
    let directory = std::fs::canonicalize(skill.path.as_ref()?).ok()?;
    let file = std::fs::canonicalize(directory.join(path)).ok()?;

    if !file.is_file() || file == directory || !file.starts_with(&directory) {
        return None;
    }

    let mut contents = Vec::new();
    std::fs::File::open(&file).ok()?.take(MAX_BYTES as u64 + 1).read_to_end(&mut contents).ok()?;
    Some(contents)
}

/// The paths of the files bundled with the skill.
fn resources(skill: &Skill) -> Vec<String> {
    if !skill.files.is_empty() {
        return skill.files.keys().cloned().collect();
    }

    let Some(root) = skill.path.as_deref().filter(|p| p.is_dir()) else {
        return Vec::new();
    };

    let mut files = Vec::new();
    walk(root, root, &mut files);
    files.retain(|path| path != "SKILL.md");
    files.sort();
    files
}

/// Collects the files under `directory`, skipping hidden ones like Symfony's Finder.
fn walk(root: &Path, directory: &Path, files: &mut Vec<String>) {
    let Ok(entries) = std::fs::read_dir(directory) else { return };

    for entry in entries.filter_map(Result::ok) {
        if entry.file_name().to_string_lossy().starts_with('.') {
            continue;
        }
        let path = entry.path();
        if path.is_dir() {
            walk(root, &path, files);
        } else if let Ok(relative) = path.strip_prefix(root) {
            files.push(relative.components().map(|c| c.as_os_str().to_string_lossy()).collect::<Vec<_>>().join("/"));
        }
    }
}

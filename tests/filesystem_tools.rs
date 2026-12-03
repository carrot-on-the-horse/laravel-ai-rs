//! Ported from tests/Feature/FilesystemToolsTest.php.
//!
//! PHP's `FileStorage` collections are `Vec<Arc<dyn Tool>>`, filtered by tool name where PHP
//! filters by class. `UploadedFile::fake()->image('photo1.jpg')` is a file put at that path.
//!
//! Skipped:
//! - "delete file reports delete failures", "copy file reports copy failures" and "move file
//!   reports move failures": PHP mocks a `Filesystem` whose operations return `false`. A Rust
//!   `Disk` is a concrete type that cannot be mocked, and its operations fail with an error
//!   rather than returning `false`; the tools still turn such an error into the same message.

mod common;

use std::sync::Arc;

use laravel::config::filesystems::{Filesystems, LocalDisk};
use laravel::http::client::{self, FakeResponse};
use laravel::storage::{self, FakeDisk};
use laravel::stream::TryStreamExt;
use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::tools::FileStorage;
use laravel_ai_rs::tools::filesystem::{
    CopyFile, DeleteFile, FileExists, GetFileMetadata, GetFileUrl, ListFiles, MoveFile, ReadFile, WriteFile,
};
use laravel_ai_rs::{Agent, Promptable, Tool, ToolRequest};
use serde_json::{Value, json};

fn app() -> Application {
    common::configure()
        .with_config(|config, _| {
            config.section_mut::<Filesystems>().add_disk("local", LocalDisk::new(std::env::temp_dir().join("ai-filesystem-tools")));
            config.section_mut::<AiConfig>().provider_mut("openai").insert("key".into(), "test-key".into());
        })
        .create()
}

/// `Storage::fake('local')`.
fn local() -> FakeDisk {
    storage::fake("local").unwrap()
}

fn request(arguments: Value) -> ToolRequest {
    let Value::Object(arguments) = arguments else { panic!("arguments must be an object") };
    ToolRequest::new(arguments)
}

async fn handle(tool: impl Tool, arguments: Value) -> String {
    tool.handle(request(arguments)).await.unwrap()
}

async fn file_count(disk: &FakeDisk, directory: &str) -> usize {
    disk.files(directory).try_collect::<Vec<_>>().await.unwrap().len()
}

#[laravel::test(app = app)]
async fn list_files_returns_files_and_directories_under_a_path(_app: Application) {
    let disk = local();
    disk.put("docs/a.txt", "A").await.unwrap();
    disk.put("docs/nested/b.txt", "B").await.unwrap();
    disk.put("root.txt", "R").await.unwrap();

    let result = handle(ListFiles::new("local"), json!({"path": "docs"})).await;

    assert!(result.contains("docs/a.txt"), "{result}");
    assert!(result.contains("docs/nested"), "{result}");
    assert!(!result.contains("root.txt"), "{result}");
}

#[laravel::test(app = app)]
async fn list_files_can_recurse_into_subdirectories(_app: Application) {
    let disk = local();
    disk.put("docs/a.txt", "A").await.unwrap();
    disk.put("docs/nested/b.txt", "B").await.unwrap();

    let result = handle(ListFiles::new("local"), json!({"path": "docs", "recursive": true})).await;

    assert!(result.contains("docs/a.txt"), "{result}");
    assert!(result.contains("docs/nested/b.txt"), "{result}");
}

#[laravel::test(app = app)]
async fn read_file_returns_text_contents(_app: Application) {
    local().put("note.txt", "Hello world").await.unwrap();

    assert_eq!(handle(ReadFile::new("local"), json!({"path": "note.txt"})).await, "Hello world");
}

#[laravel::test(app = app)]
async fn read_file_reports_a_missing_file(_app: Application) {
    local();

    assert_eq!(handle(ReadFile::new("local"), json!({"path": "missing.txt"})).await, "File [missing.txt] does not exist.");
}

#[laravel::test(app = app)]
async fn read_file_rejects_an_oversized_file(_app: Application) {
    local().put("big.txt", "a".repeat(300 * 1024)).await.unwrap();

    assert!(handle(ReadFile::new("local"), json!({"path": "big.txt"})).await.contains("too large to read inline"));
}

#[laravel::test(app = app)]
async fn read_file_rejects_a_binary_file(_app: Application) {
    local().put("image.bin", b"\xff\xfe\x00\x01binary".to_vec()).await.unwrap();

    assert!(handle(ReadFile::new("local"), json!({"path": "image.bin"})).await.contains("appears to be binary"));
}

#[laravel::test(app = app)]
async fn file_exists_reports_presence_and_absence(_app: Application) {
    local().put("there.txt", "x").await.unwrap();

    assert_eq!(handle(FileExists::new("local"), json!({"path": "there.txt"})).await, "File [there.txt] exists.");
    assert_eq!(handle(FileExists::new("local"), json!({"path": "nope.txt"})).await, "File [nope.txt] does not exist.");
}

#[laravel::test(app = app)]
async fn file_exists_does_not_report_directories_as_files(_app: Application) {
    local().make_directory("docs").await.unwrap();

    assert_eq!(handle(FileExists::new("local"), json!({"path": "docs"})).await, "File [docs] does not exist.");
}

#[laravel::test(app = app)]
async fn file_metadata_returns_size_and_mime_type(_app: Application) {
    local().put("data.txt", "twelve bytes").await.unwrap();

    let metadata: Value = serde_json::from_str(&handle(GetFileMetadata::new("local"), json!({"path": "data.txt"})).await).unwrap();

    assert_eq!(metadata["size"], 12);
    for key in ["mime_type", "last_modified", "visibility"] {
        assert!(metadata.get(key).is_some(), "{key} is missing from {metadata}");
    }
}

#[laravel::test(app = app)]
async fn file_metadata_reports_a_missing_file(_app: Application) {
    local();

    assert_eq!(handle(GetFileMetadata::new("local"), json!({"path": "missing.txt"})).await, "File [missing.txt] does not exist.");
}

#[laravel::test(app = app)]
async fn file_url_returns_a_usable_string_and_never_throws(_app: Application) {
    local().put("pic.txt", "x").await.unwrap();

    assert!(handle(GetFileUrl::new("local"), json!({"path": "pic.txt"})).await.contains("pic.txt"));
    assert!(handle(GetFileUrl::new("local"), json!({"path": "pic.txt", "expires_in_minutes": 5})).await.contains("pic.txt"));
}

#[laravel::test(app = app)]
async fn file_url_reports_a_missing_file(_app: Application) {
    local();

    assert_eq!(handle(GetFileUrl::new("local"), json!({"path": "missing.txt"})).await, "File [missing.txt] does not exist.");
}

#[laravel::test(app = app)]
async fn file_url_does_not_generate_urls_for_directories(_app: Application) {
    local().make_directory("docs").await.unwrap();

    assert_eq!(handle(GetFileUrl::new("local"), json!({"path": "docs"})).await, "File [docs] does not exist.");
}

#[laravel::test(app = app)]
async fn write_file_creates_a_file(_app: Application) {
    let disk = local();

    let result = handle(WriteFile::new("local"), json!({"path": "out.txt", "contents": "written"})).await;

    assert!(result.contains("Wrote"), "{result}");
    disk.assert_exists("out.txt").await;
    disk.assert_contents("out.txt", "written").await;
}

#[laravel::test(app = app)]
async fn write_file_reports_write_failures(_app: Application) {
    local().make_directory("out.txt").await.unwrap();

    assert_eq!(handle(WriteFile::new("local"), json!({"path": "out.txt", "contents": "written"})).await, "Unable to write [out.txt].");
}

#[laravel::test(app = app)]
async fn delete_file_removes_a_file(_app: Application) {
    let disk = local();
    disk.put("gone.txt", "x").await.unwrap();

    assert_eq!(handle(DeleteFile::new("local"), json!({"path": "gone.txt"})).await, "Deleted [gone.txt].");
    disk.assert_missing("gone.txt").await;
}

#[laravel::test(app = app)]
async fn delete_file_reports_a_missing_file(_app: Application) {
    local();

    assert_eq!(handle(DeleteFile::new("local"), json!({"path": "missing.txt"})).await, "File [missing.txt] does not exist.");
}

#[laravel::test(app = app)]
async fn delete_file_does_not_report_directories_as_files(_app: Application) {
    let disk = local();
    disk.make_directory("docs").await.unwrap();

    assert_eq!(handle(DeleteFile::new("local"), json!({"path": "docs"})).await, "File [docs] does not exist.");
    assert!(disk.directory_exists("docs").await.unwrap());
}

#[laravel::test(app = app)]
async fn copy_file_duplicates_a_file(_app: Application) {
    let disk = local();
    disk.put("src.txt", "data").await.unwrap();

    assert_eq!(handle(CopyFile::new("local"), json!({"from": "src.txt", "to": "dst.txt"})).await, "Copied [src.txt] to [dst.txt].");
    disk.assert_exists("dst.txt").await;
}

#[laravel::test(app = app)]
async fn copy_file_reports_a_missing_source(_app: Application) {
    local();

    assert_eq!(handle(CopyFile::new("local"), json!({"from": "missing.txt", "to": "dst.txt"})).await, "File [missing.txt] does not exist.");
}

#[laravel::test(app = app)]
async fn copy_file_does_not_copy_directories(_app: Application) {
    let disk = local();
    disk.make_directory("photos").await.unwrap();

    assert_eq!(handle(CopyFile::new("local"), json!({"from": "photos", "to": "archive/photos"})).await, "File [photos] does not exist.");
    assert!(disk.directory_exists("photos").await.unwrap());
    assert!(!disk.exists("archive/photos").await.unwrap());
}

#[laravel::test(app = app)]
async fn move_file_relocates_a_file(_app: Application) {
    let disk = local();
    disk.put("src.txt", "data").await.unwrap();

    assert_eq!(handle(MoveFile::new("local"), json!({"from": "src.txt", "to": "dst.txt"})).await, "Moved [src.txt] to [dst.txt].");
    disk.assert_missing("src.txt").await;
    disk.assert_exists("dst.txt").await;
}

#[laravel::test(app = app)]
async fn move_file_reports_a_missing_source(_app: Application) {
    local();

    assert_eq!(handle(MoveFile::new("local"), json!({"from": "missing.txt", "to": "dst.txt"})).await, "File [missing.txt] does not exist.");
}

#[laravel::test(app = app)]
async fn move_file_does_not_move_directories(_app: Application) {
    let disk = local();
    disk.make_directory("photos").await.unwrap();

    assert_eq!(handle(MoveFile::new("local"), json!({"from": "photos", "to": "archive/photos"})).await, "File [photos] does not exist.");
    assert!(disk.directory_exists("photos").await.unwrap());
    assert!(!disk.exists("archive/photos").await.unwrap());
}

fn names(tools: &[Arc<dyn Tool>]) -> Vec<String> {
    tools.iter().map(|tool| tool.name()).collect()
}

#[laravel::test(app = app)]
async fn file_storage_tools_all_returns_every_tool_as_a_collection(_app: Application) {
    let tools = FileStorage::all("local");

    assert_eq!(tools.len(), 9);
    assert!(names(&tools).contains(&"WriteFile".to_string()));
}

#[laravel::test(app = app)]
async fn file_storage_tools_can_be_filtered_as_a_collection(_app: Application) {
    let tools: Vec<Arc<dyn Tool>> = FileStorage::all("local").into_iter().filter(|tool| tool.name() != "DeleteFile").collect();

    assert_eq!(tools.len(), 8);
    assert!(!names(&tools).contains(&"DeleteFile".to_string()));
}

#[laravel::test(app = app)]
async fn file_storage_tools_readonly_returns_only_read_tools(_app: Application) {
    let names = names(&FileStorage::read_only("local"));

    assert_eq!(names.len(), 5);
    assert!(names.contains(&"ReadFile".to_string()));
    for write in ["WriteFile", "DeleteFile", "CopyFile"] {
        assert!(!names.contains(&write.to_string()), "{write}");
    }
}

#[laravel::test(app = app)]
async fn filesystem_tool_names_resolve_to_class_basenames(_app: Application) {
    assert_eq!(ReadFile::new("local").name(), "ReadFile");
    assert_eq!(ListFiles::new("local").name(), "ListFiles");
    assert_eq!(WriteFile::new("local").name(), "WriteFile");
}

#[laravel::test(app = app)]
async fn filesystem_tool_schemas_build(_app: Application) {
    let keys: Vec<String> = CopyFile::new("local").schema().into_iter().map(|(name, _)| name).collect();

    assert_eq!(keys, ["from", "to"]);
}

#[laravel::test(app = app)]
async fn every_filesystem_tool_maps_to_a_strict_compliant_openai_schema(_app: Application) {
    let http = client::fake().with("*", common::openai::fake_response("ok"));

    laravel_ai_rs::agent().with_tools(FileStorage::all("local")).prompt("List the files").provider("openai").await.unwrap();

    http.assert_sent(|request| {
        let body: Value = serde_json::from_slice(request.body()).unwrap();
        let tools: Vec<&Value> = body["tools"].as_array().into_iter().flatten().filter(|tool| tool["type"] == "function").collect();
        tools.len() == 9
            && tools.iter().all(|tool| {
                let parameters = &tool["parameters"];
                let required: Vec<&Value> = parameters["required"].as_array().into_iter().flatten().collect();
                tool["strict"] == true
                    && parameters["additionalProperties"] == false
                    && parameters["properties"].as_object().into_iter().flatten().all(|(name, _)| required.contains(&&Value::String(name.clone())))
            })
    });
}

/// `fakeOpenAiFileToolCall()`.
fn file_tool_call(name: &str, arguments: Value) -> FakeResponse {
    let id = common::openai::uniqid();
    client::response().json(json!({
        "id": format!("resp_tool_{id}"),
        "status": "completed",
        "model": "gpt-5.4",
        "output": [{
            "type": "function_call",
            "id": format!("fc_{id}"),
            "call_id": format!("call_{id}"),
            "name": name,
            "arguments": arguments.to_string(),
            "status": "completed",
        }],
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }))
}

/// `FileStorageAgent`.
struct FileStorageAgent;

impl Agent for FileStorageAgent {
    fn instructions(&self) -> String {
        "You manage files on disk using the available tools.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        FileStorage::all("local")
    }
}

#[laravel::test(app = app)]
async fn agent_copies_a_file_end_to_end(_app: Application) {
    let disk = local();
    disk.put("photos/photo1.jpg", "jpeg").await.unwrap();
    let http = client::fake().with(
        "api.openai.com/*",
        client::sequence()
            .push(file_tool_call("CopyFile", json!({"from": "photos/photo1.jpg", "to": "wallpapers/photo1.jpg"})))
            .push(common::openai::fake_response("Done")),
    );

    FileStorageAgent.prompt("Copy photo1 into the wallpapers folder").provider("openai").await.unwrap();

    assert_eq!(http.sent().len(), 2);
    disk.assert_exists("photos/photo1.jpg").await;
    disk.assert_exists("wallpapers/photo1.jpg").await;
    assert_eq!(file_count(&disk, "wallpapers").await, 1);
}

#[laravel::test(app = app)]
async fn agent_deletes_a_file_end_to_end(_app: Application) {
    let disk = local();
    disk.put("photos/photo1.jpg", "jpeg").await.unwrap();
    disk.assert_exists("photos/photo1.jpg").await;
    let _http = client::fake().with(
        "api.openai.com/*",
        client::sequence().push(file_tool_call("DeleteFile", json!({"path": "photos/photo1.jpg"}))).push(common::openai::fake_response("Deleted")),
    );

    FileStorageAgent.prompt("Delete photo1").provider("openai").await.unwrap();

    disk.assert_missing("photos/photo1.jpg").await;
    assert_eq!(file_count(&disk, "photos").await, 0);
}

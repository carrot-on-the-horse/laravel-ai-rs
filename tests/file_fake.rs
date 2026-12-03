//! Ported from tests/Feature/FileFakeTest.php.
//!
//! Uploaded files reach the tests through a route, as an application receives them. Not
//! ported: storing an upload that failed, which Laravel for Rust rejects before a handler runs.

mod common;

use laravel::config::filesystems::{Filesystems, LocalDisk};
use laravel::http::UploadedFile;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel::validation::{Valid, Validate};
use laravel_ai_rs::files::{Document, FileResponse, Files, FileSource, FakeFileResponse};
use laravel_ai_rs::Error;

const DOCUMENT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/document.txt");
const REPORT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/report.txt");

#[derive(serde::Deserialize, Validate)]
#[validate(anyone)]
struct Upload {
    #[validate(required)]
    file: UploadedFile,
}

async fn store_upload(Valid(form): Valid<Upload>) -> String {
    if !Files::is_faked() {
        Files::fake(());
    }
    Files::put(&form.file).await.unwrap();
    let stored = Files::stored().pop().unwrap();
    let same_path = matches!(&stored.file.source, FileSource::Local { path, .. } if path == form.file.path());
    format!("{}|{}|{}|{}", stored.name().unwrap_or_default(), stored.mime_type().unwrap_or_default(), stored.text().trim(), same_path)
}

async fn put_upload_named(Valid(form): Valid<Upload>) -> String {
    if !Files::is_faked() {
        Files::fake(());
    }
    Document::from_upload(&form.file, None).put().name("renamed-report.txt").await.unwrap();
    Files::stored().pop().unwrap().name().unwrap_or_default()
}

fn app() -> Application {
    common::configure()
        .with_config(|config, _| {
            config.section_mut::<Filesystems>().add_disk("docs", LocalDisk::new(std::env::temp_dir().join("ai-file-fake-docs")));
        })
        .with_routing(|routing, _| {
            routing.api(|route| {
                route.post("/store", store_upload);
                route.post("/store-named", put_upload_named);
            });
        })
        .create()
}

fn report_attachment() -> client::Attachment {
    client::Attachment::from_data("I am an expense report.", "report.txt").mime("text/plain")
}

#[laravel::test(app = app)]
async fn files_can_be_faked(_app: Application) {
    Files::fake(vec![
        FakeFileResponse::from("first-content"),
        FakeFileResponse::using(|id| format!("content-for-{id}")),
        FileResponse::new("id", Some("application/json"), Some("third-content")).into(),
    ]);

    let response = Files::get("file_1").await.unwrap();
    assert_eq!(response.id, "file_1");
    assert_eq!(response.content.as_deref(), Some("first-content"));

    let response = Files::get("file_2").await.unwrap();
    assert_eq!(response.id, "file_2");
    assert_eq!(response.content.as_deref(), Some("content-for-file_2"));

    let response = Files::get("file_3").await.unwrap();
    assert_eq!(response.id, "id");
    assert_eq!(response.content.as_deref(), Some("third-content"));
}

#[laravel::test(app = app)]
async fn files_can_be_faked_with_no_predefined_responses(_app: Application) {
    Files::fake(());

    let response = Files::get("file_1").await.unwrap();
    assert_eq!(response.id, "file_1");
    assert_eq!(response.content.as_deref(), Some("fake-content"));

    let response = Files::get("file_2").await.unwrap();
    assert_eq!(response.id, "file_2");
    assert_eq!(response.content.as_deref(), Some("fake-content"));
}

#[laravel::test(app = app)]
async fn files_can_be_faked_with_a_closure(_app: Application) {
    Files::fake(FakeFileResponse::using(|id| format!("content-for-{id}")));

    assert_eq!(Files::get("file_1").await.unwrap().content.as_deref(), Some("content-for-file_1"));
    assert_eq!(Files::get("file_2").await.unwrap().content.as_deref(), Some("content-for-file_2"));
}

#[laravel::test(app = app)]
async fn files_can_prevent_stray_operations(_app: Application) {
    Files::fake(()).prevent_stray_operations();

    assert!(matches!(Files::get("file_1").await, Err(Error::Runtime(_))));
}

#[laravel::test(app = app)]
async fn can_assert_file_was_stored(app: Application) {
    Files::fake(());

    let id = Document::from_string("Hello, World!", Some("text/plain")).named("document.txt").put().await.unwrap().id;
    assert_eq!(Files::fake_id("document.txt"), id);

    Document::from_path(DOCUMENT).put().await.unwrap();

    Files::assert_stored(|file| file.text() == "Hello, World!");
    Files::assert_stored(|file| file.text().trim() == "I am a local document.");
    Files::assert_stored(|file| file.name().as_deref() == Some("document.txt"));
    Files::assert_stored(|file| file.mime_type().as_deref() == Some("text/plain"));
    Files::assert_not_stored(|file| file.mime_type().as_deref() == Some("application/json"));

    let response = app.post("/api/store").attach("file", report_attachment()).await;
    response.assert_ok();
    assert!(response.text().starts_with("report.txt|text/plain|I am an expense report.|"));
}

#[laravel::test(app = app)]
async fn can_assert_no_files_were_stored(_app: Application) {
    Files::fake(());

    Files::assert_nothing_stored();
}

#[laravel::test(app = app)]
async fn can_store_an_uploaded_file_from_its_path(app: Application) {
    let response = app.post("/api/store").attach("file", report_attachment()).await;

    response.assert_ok();
    assert!(response.text().starts_with("report.txt|text/plain|I am an expense report.|"), "{}", response.text());
}

#[laravel::test(app = app)]
async fn a_stored_fake_upload_can_still_be_read_after_the_upload_object_is_gone(app: Application) {
    let response = app.post("/api/store").attach("file", report_attachment()).await;

    assert!(response.text().contains("|I am an expense report.|"));
}

#[laravel::test(app = app)]
async fn storing_an_uploaded_file_does_not_copy_it_to_another_temporary_path(app: Application) {
    let response = app.post("/api/store").attach("file", report_attachment()).await;

    assert!(response.text().ends_with("|true"), "{}", response.text());
}

#[laravel::test(app = app)]
async fn can_override_the_filename_when_storing_files_from_each_document_constructor(app: Application) {
    Files::fake(());

    Document::from_string("Hello, World!", Some("text/plain")).put().name("custom-name.txt").await.unwrap();
    Document::from_path(DOCUMENT).put().name("renamed-document.txt").await.unwrap();

    Files::assert_stored(|file| file.name().as_deref() == Some("custom-name.txt"));
    Files::assert_stored(|file| file.name().as_deref() == Some("renamed-document.txt"));

    let response = app.post("/api/store-named").attach("file", client::Attachment::from_path(REPORT)).await;
    assert_eq!(response.text(), "renamed-report.txt");
}

#[laravel::test(app = app)]
async fn can_override_the_filename_when_storing_an_existing_storable_file(_app: Application) {
    Files::fake(());

    Files::put(Document::from_path(DOCUMENT)).name("override.txt").await.unwrap();

    Files::assert_stored(|file| file.name().as_deref() == Some("override.txt"));
}

#[laravel::test(app = app)]
async fn can_override_the_filename_when_storing_files_from_a_local_path(_app: Application) {
    Files::fake(());

    Files::put_from_path(DOCUMENT).name("from-path.txt").await.unwrap();

    Files::assert_stored(|file| file.name().as_deref() == Some("from-path.txt"));
}

#[laravel::test(app = app)]
async fn can_override_the_filename_when_storing_files_from_a_storage_disk(_app: Application) {
    Files::fake(());
    laravel::storage::fake("docs").unwrap().put("original.txt", "contents").await.unwrap();

    Files::put_from_storage("original.txt", Some("docs")).name("from-storage.txt").await.unwrap();

    Files::assert_stored(|file| file.name().as_deref() == Some("from-storage.txt"));
}

#[laravel::test(app = app)]
async fn can_override_the_mime_type_when_storing_files_from_each_source(_app: Application) {
    Files::fake(());
    laravel::storage::fake("docs").unwrap().put("original.txt", "contents").await.unwrap();

    Files::put(Document::from_path(DOCUMENT)).mime_type("application/x-local").await.unwrap();
    Files::put_from_path(DOCUMENT).mime_type("application/x-path").await.unwrap();
    Files::put(Document::from_storage("original.txt", Some("docs"))).mime_type("application/x-storage").await.unwrap();

    Files::assert_stored(|file| file.mime_type().as_deref() == Some("application/x-local"));
    Files::assert_stored(|file| file.mime_type().as_deref() == Some("application/x-path"));
    Files::assert_stored(|file| file.mime_type().as_deref() == Some("application/x-storage"));
    Files::assert_not_stored(|file| file.mime_type().as_deref() == Some("text/plain"));
}

#[laravel::test(app = app)]
async fn can_override_the_name_and_mime_type_when_storing_an_existing_storable_file(_app: Application) {
    Files::fake(());

    Files::put(Document::from_path(DOCUMENT)).mime_type("application/json").name("renamed.txt").await.unwrap();

    Files::assert_stored(|file| file.name().as_deref() == Some("renamed.txt"));
    Files::assert_stored(|file| file.mime_type().as_deref() == Some("application/json"));
    Files::assert_not_stored(|file| file.mime_type().as_deref() == Some("text/plain"));
}

#[laravel::test(app = app)]
async fn can_assert_file_was_deleted(_app: Application) {
    Files::fake(());

    Files::delete("file_123").await.unwrap();

    Files::assert_deleted("file_123");
    Files::assert_deleted_where(|id| id == "file_123");
    Files::assert_not_deleted("file_456");
    Files::assert_not_deleted_where(|id| id == "file_456");
}

#[laravel::test(app = app)]
async fn can_assert_no_files_were_deleted(_app: Application) {
    Files::fake(());

    Files::assert_nothing_deleted();
}

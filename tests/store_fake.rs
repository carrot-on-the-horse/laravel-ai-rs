//! Ported from tests/Feature/StoreFakeTest.php.
//!
//! Uploaded files reach the tests through a route, as an application receives them. Not
//! ported: adding an upload that failed, which Laravel for Rust rejects before a handler runs,
//! and the two Mockery tests for gateways and providers that cannot list documents (the
//! `StoreGateway::list_files` default covers the first; Rust providers are not mockable).

mod common;

use std::time::Duration;

use laravel::http::UploadedFile;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel::validation::{Valid, Validate};
use laravel_ai_rs::files::{Document, FileSource, Files};
use laravel_ai_rs::stores::{AddedFile, FakeStoreResponse, StoreDocument, StoreDocumentStatus};
use laravel_ai_rs::{Error, Stores};
use serde_json::{Map, Value, json};

#[derive(serde::Deserialize, Validate)]
#[validate(anyone)]
struct Upload {
    #[validate(required)]
    file: UploadedFile,
}

async fn add_upload(Valid(form): Valid<Upload>) -> String {
    if !Stores::is_faked() {
        Stores::fake(());
    }
    Stores::create("My Store").await.unwrap().add(&form.file).await.unwrap();
    let stored = Files::stored().pop().unwrap();
    let local = matches!(stored.file.source, FileSource::Local { .. });
    format!("{}|{}|{}|{}", stored.name().unwrap_or_default(), stored.mime_type().unwrap_or_default(), stored.text().trim(), local)
}

fn app() -> Application {
    common::configure()
        .with_routing(|routing, _| {
            routing.api(|route| {
                route.post("/add", add_upload);
            });
        })
        .create()
}

fn ids(documents: Vec<StoreDocument>) -> Vec<String> {
    documents.into_iter().map(|d| d.id).collect()
}

// Store operations.

#[laravel::test(app = app)]
async fn stores_can_be_faked(_app: Application) {
    Stores::fake(vec![
        FakeStoreResponse::from("first-store"),
        FakeStoreResponse::using(|id| format!("store-{id}")),
        "Custom Store".into(),
    ]);

    let store = Stores::get("vs_1").await.unwrap();
    assert_eq!((store.id.as_str(), store.name.as_deref()), ("vs_1", Some("first-store")));

    let store = Stores::get("vs_2").await.unwrap();
    assert_eq!((store.id.as_str(), store.name.as_deref()), ("vs_2", Some("store-vs_2")));

    let store = Stores::get("vs_3").await.unwrap();
    assert_eq!((store.id.as_str(), store.name.as_deref()), ("vs_3", Some("Custom Store")));
}

#[laravel::test(app = app)]
async fn stores_can_be_faked_with_no_predefined_responses(_app: Application) {
    Stores::fake(());

    let store = Stores::get("vs_1").await.unwrap();

    assert_eq!((store.id.as_str(), store.name.as_deref()), ("vs_1", Some("fake-store")));
}

#[laravel::test(app = app)]
async fn stores_can_be_faked_with_a_closure(_app: Application) {
    Stores::fake(FakeStoreResponse::using(|id| format!("name-for-{id}")));

    let store = Stores::get("vs_1").await.unwrap();

    assert_eq!((store.id.as_str(), store.name.as_deref()), ("vs_1", Some("name-for-vs_1")));
}

#[laravel::test(app = app)]
async fn stores_can_prevent_stray_operations(_app: Application) {
    Stores::fake(()).prevent_stray_operations();

    let error = Stores::get("vs_1").await.unwrap_err();

    assert!(matches!(error, Error::Runtime(_)), "{error:?}");
}

// Store assertions.

#[laravel::test(app = app)]
async fn can_assert_store_was_created_by_name(_app: Application) {
    Stores::fake(());

    Stores::create("My Vector Store").await.unwrap();

    Stores::assert_created("My Vector Store");
    Stores::assert_not_created("Other Store");
}

#[laravel::test(app = app)]
async fn can_assert_store_was_created_with_closure(_app: Application) {
    Stores::fake(());

    Stores::create("My Vector Store")
        .description("A test store")
        .expires_when_idle_for(Duration::from_secs(7 * 24 * 60 * 60))
        .await
        .unwrap();

    Stores::assert_created_where(|store| store.name == "My Vector Store");
    Stores::assert_created_where(|store| store.description.as_deref() == Some("A test store"));
    Stores::assert_created_where(|store| store.file_ids.is_empty() && store.expires_when_idle_for.is_some());
    Stores::assert_not_created_where(|store| store.name == "Other Store");
}

#[laravel::test(app = app)]
async fn can_assert_no_stores_were_created(_app: Application) {
    Stores::fake(());

    Stores::assert_nothing_created();
}

#[laravel::test(app = app)]
async fn can_assert_store_was_deleted(_app: Application) {
    Stores::fake(());

    Stores::delete("vs_123").await.unwrap();

    Stores::assert_deleted("vs_123");
    Stores::assert_deleted_where(|id| id == "vs_123");
    Stores::assert_not_deleted("vs_456");
    Stores::assert_not_deleted_where(|id| id == "vs_456");
}

#[laravel::test(app = app)]
async fn can_assert_no_stores_were_deleted(_app: Application) {
    Stores::fake(());

    Stores::assert_nothing_deleted();
}

// File operations.

#[laravel::test(app = app)]
async fn can_add_file_to_store_with_provider_id(_app: Application) {
    Stores::fake(());

    let store = Stores::create("My Store").await.unwrap();
    let document = store.add(Document::from_id("file_123")).await.unwrap();

    assert_eq!(document.id, "file_123");
    assert_eq!(document.file_id.as_deref(), Some("file_123"));
}

#[laravel::test(app = app)]
async fn can_remove_file_from_store_with_provider_id(_app: Application) {
    Stores::fake(());

    let removed = Stores::create("My Store").await.unwrap().remove(Document::from_id("file_123")).await.unwrap();

    assert!(removed);
}

#[laravel::test(app = app)]
async fn can_remove_file_from_store_with_string_id(_app: Application) {
    Stores::fake(());

    let removed = Stores::create("My Store").await.unwrap().remove("file_123").await.unwrap();

    assert!(removed);
}

#[laravel::test(app = app)]
async fn can_add_storable_file_to_store(_app: Application) {
    Stores::fake(());

    let document = Stores::create("My Store").await.unwrap().add(Document::from_string("Hello, world!", Some("text/plain"))).await.unwrap();

    assert!(!document.id.is_empty());
    Files::assert_stored(|file| file.text() == "Hello, world!");
}

#[laravel::test(app = app)]
async fn can_add_an_uploaded_file_to_store_from_its_path(app: Application) {
    let attachment = client::Attachment::from_data("I am an expense report.", "report.txt").mime("text/plain");

    let response = app.post("/api/add").attach("file", attachment).await;

    response.assert_ok();
    assert_eq!(response.text(), "report.txt|text/plain|I am an expense report.|true");
}

#[laravel::test(app = app)]
async fn an_added_fake_upload_can_still_be_read_after_the_upload_object_is_gone(app: Application) {
    let attachment = client::Attachment::from_data("I am an expense report.", "report.txt");

    let response = app.post("/api/add").attach("file", attachment).await;

    assert!(response.text().contains("|I am an expense report.|"), "{}", response.text());
}

// File assertions.

#[laravel::test(app = app)]
async fn can_assert_file_added_to_store(_app: Application) {
    Stores::fake(());

    let store = Stores::create("My Store").await.unwrap();
    let file_id = Files::fake_id("test.txt");
    store.add(Document::from_id(&file_id)).await.unwrap();

    // Using a closure, which receives the file given.
    store.assert_added_where(|file| matches!(file, AddedFile::Id(id) if *id == file_id));
    // Using exact ids.
    store.assert_added(&file_id);
    // Using friendly names, converted to fake ids.
    store.assert_added("test.txt");
}

#[laravel::test(app = app)]
async fn can_assert_file_added_to_store_with_storable_file(_app: Application) {
    Stores::fake(());

    let store = Stores::create("My Store").await.unwrap();
    store.add(Document::from_string("Hello, world!", Some("text/plain")).named("hello.txt")).await.unwrap();

    store.assert_added_where(|file| file.upload().and_then(|u| u.name()).as_deref() == Some("hello.txt"));
    store.assert_added_where(|file| file.upload().is_some_and(|u| u.text() == "Hello, world!"));
}

#[laravel::test(app = app)]
async fn can_assert_file_not_added_to_store(_app: Application) {
    Stores::fake(());

    let store = Stores::create("My Store").await.unwrap();
    store.add(Document::from_id("file_123")).await.unwrap();

    store.assert_not_added_where(|file| file.id() == Some("file_456"));
}

#[laravel::test(app = app)]
async fn can_assert_file_removed_from_store(_app: Application) {
    Stores::fake(());

    let store = Stores::create("My Store").await.unwrap();
    let file_id = Files::fake_id("test.txt");
    store.remove(file_id.as_str()).await.unwrap();

    store.assert_removed_where(|id| id == file_id);
    store.assert_removed(&file_id);
    store.assert_removed("test.txt");
}

#[laravel::test(app = app)]
async fn can_assert_file_not_removed_from_store(_app: Application) {
    Stores::fake(());

    let store = Stores::create("My Store").await.unwrap();
    store.remove("file_123").await.unwrap();

    store.assert_not_removed_where(|id| id == "file_456");
}

// Listing documents.

#[laravel::test(app = app)]
async fn documents_added_to_a_fake_store_are_listed(_app: Application) {
    Stores::fake(());

    let store = Stores::create("My Store").await.unwrap();
    let metadata: Map<String, Value> = serde_json::from_value(json!({"company": "laravel"})).unwrap();
    store.add_with_metadata("file_1", metadata.clone()).await.unwrap();
    store.add("file_2").await.unwrap();

    let documents = store.documents().await.unwrap();

    assert_eq!(documents.len(), 2);
    assert_eq!(documents[0].id, "file_1");
    assert_eq!(documents[0].file_id.as_deref(), Some("file_1"));
    assert_eq!(documents[0].status, Some(StoreDocumentStatus::Completed));
    assert_eq!(documents[0].metadata, metadata);
    assert_eq!(documents[1].id, "file_2");
}

#[laravel::test(app = app)]
async fn documents_removed_from_a_fake_store_are_no_longer_listed(_app: Application) {
    Stores::fake(());

    let store = Stores::create("My Store").await.unwrap();
    store.add("file_1").await.unwrap();
    store.add("file_2").await.unwrap();
    store.remove("file_1").await.unwrap();

    assert_eq!(ids(store.documents().await.unwrap()), ["file_2"]);
}

#[laravel::test(app = app)]
async fn fake_store_documents_are_read_when_the_collection_is_iterated(_app: Application) {
    Stores::fake(());

    let store = Stores::create("My Store").await.unwrap();
    let documents = store.documents();
    store.add("file_1").await.unwrap();

    assert_eq!(ids(documents.await.unwrap()), ["file_1"]);
}

#[laravel::test(app = app)]
async fn documents_are_listed_per_store(_app: Application) {
    Stores::fake(());

    let first = Stores::create("First Store").await.unwrap();
    let second = Stores::create("Second Store").await.unwrap();
    first.add("file_1").await.unwrap();
    second.add("file_2").await.unwrap();

    assert_eq!(ids(first.documents().await.unwrap()), ["file_1"]);
    assert_eq!(ids(second.documents().await.unwrap()), ["file_2"]);
}

#[laravel::test(app = app)]
async fn a_fake_store_can_be_seeded_with_documents(_app: Application) {
    Stores::fake(()).with_documents("vs_1", [
        laravel_ai_rs::stores::SeedDocument::from("file_1"),
        StoreDocument::new("doc_2").with_status(StoreDocumentStatus::Pending).into(),
    ]);

    let documents = Stores::get("vs_1").await.unwrap().documents().await.unwrap();

    assert_eq!(documents.len(), 2);
    assert_eq!(documents[0].id, "file_1");
    assert!(documents[0].completed());
    assert_eq!(documents[1].id, "doc_2");
    assert_eq!(documents[1].file_id, None);
    assert!(!documents[1].completed());
}

#[laravel::test(app = app)]
async fn an_unknown_fake_store_has_no_documents(_app: Application) {
    Stores::fake(());

    assert!(Stores::get("vs_unknown").await.unwrap().documents().await.unwrap().is_empty());
}

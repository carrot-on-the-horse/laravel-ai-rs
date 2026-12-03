//! Ported from tests/Feature/FileAndStoreEventsTest.php.
//!
//! The dataset is a loop over its operations, each called through the public API where PHP calls
//! the provider directly: `Files::put()`, `Stores::create()`, and a store's `add()` and
//! `remove()`. Failure events carry a `Failure` describing the error where PHP carries the
//! exception, so "mirroring the starting event" compares every other field.

mod common;

use std::sync::Arc;

use laravel::event;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::events::{
    AddingFileToStore, AddingFileToStoreFailed, CreatingStore, CreatingStoreFailed, RemovingFileFromStore, RemovingFileFromStoreFailed,
    StoringFile, StoringFileFailed,
};
use laravel_ai_rs::files::{Document, Files};
use laravel_ai_rs::manager::AiManager;
use laravel_ai_rs::stores::{Store, StoreFileCounts};
use laravel_ai_rs::{Error, Stores};
use serde_json::json;

fn app() -> Application {
    common::configure()
        .with_config(|config, _| {
            config.section_mut::<laravel_ai_rs::config::AiConfig>().provider_mut("openai").insert("key".into(), "test-key".into());
        })
        .create()
}

#[laravel::test(app = app)]
async fn file_and_store_failures_dispatch_an_event_mirroring_the_starting_event_and_rethrow(_app: Application) {
    let events = event::fake();
    let _http = client::fake().with("api.openai.com/*", client::response().status(500).json(json!({"error": {"message": "Server error."}})));
    let provider = AiManager::current().text_provider("openai").unwrap();
    let store = Store::new(provider.clone(), "vs-123", None, StoreFileCounts::new(0, 0, 0), true);

    // Storing a file.
    let error: Error = Files::put(Document::from_string("Hello, World!", Some("text/plain")).named("hello.txt")).provider("openai").await.unwrap_err();
    events.assert_dispatched_times::<StoringFile>(1).assert_dispatched_times::<StoringFileFailed>(1);
    let (started, failed) = (events.dispatched::<StoringFile>().remove(0), events.dispatched::<StoringFileFailed>().remove(0));
    assert_eq!(failed.failure.message, error.to_string());
    assert_eq!(failed.invocation_id, started.invocation_id);
    assert!(Arc::ptr_eq(&failed.provider, &started.provider));
    assert_eq!(failed.file.name(), started.file.name());

    // Creating a store.
    let error = Stores::create("Knowledge Base").description("Product docs").provider("openai").await.unwrap_err();
    events.assert_dispatched_times::<CreatingStore>(1).assert_dispatched_times::<CreatingStoreFailed>(1);
    let (started, failed) = (events.dispatched::<CreatingStore>().remove(0), events.dispatched::<CreatingStoreFailed>().remove(0));
    assert_eq!(failed.failure.message, error.to_string());
    assert_eq!(failed.invocation_id, started.invocation_id);
    assert!(Arc::ptr_eq(&failed.provider, &started.provider));
    assert_eq!(
        (&failed.name, &failed.description, &failed.file_ids, failed.expires_when_idle_for),
        (&started.name, &started.description, &started.file_ids, started.expires_when_idle_for)
    );

    // Adding a file to a store.
    let error = store.add("file-abc123").await.unwrap_err();
    events.assert_dispatched_times::<AddingFileToStore>(1).assert_dispatched_times::<AddingFileToStoreFailed>(1);
    let (started, failed) = (events.dispatched::<AddingFileToStore>().remove(0), events.dispatched::<AddingFileToStoreFailed>().remove(0));
    assert_eq!(failed.failure.message, error.to_string());
    assert_eq!(failed.invocation_id, started.invocation_id);
    assert!(Arc::ptr_eq(&failed.provider, &started.provider));
    assert_eq!((&failed.store_id, &failed.file_id), (&started.store_id, &started.file_id));

    // Removing a file from a store.
    let error = store.remove("file-abc123").await.unwrap_err();
    events.assert_dispatched_times::<RemovingFileFromStore>(1).assert_dispatched_times::<RemovingFileFromStoreFailed>(1);
    let (started, failed) = (events.dispatched::<RemovingFileFromStore>().remove(0), events.dispatched::<RemovingFileFromStoreFailed>().remove(0));
    assert_eq!(failed.failure.message, error.to_string());
    assert_eq!(failed.invocation_id, started.invocation_id);
    assert!(Arc::ptr_eq(&failed.provider, &started.provider));
    assert_eq!((&failed.store_id, &failed.document_id), (&started.store_id, &started.document_id));
}

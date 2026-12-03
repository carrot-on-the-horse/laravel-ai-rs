//! Ported from tests/Feature/Providers/OpenAi/StoreGatewayTest.php.
//!
//! `$provider->storeGateway()` is `Provider::store_gateway()`. PHP's `days(7)` is a `Duration`.
//!
//! Skipped: "list files only fetches the pages that are iterated". PHP's `listFiles()` returns a
//! lazy collection; the Rust gateway returns every page at once, so there is no unread page to
//! leave unfetched.

use std::sync::Arc;
use std::time::Duration;

use laravel::http::Method;
use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::Stores;
use laravel_ai_rs::manager::AiManager;
use laravel_ai_rs::providers::Provider;
use laravel_ai_rs::stores::StoreDocumentStatus;
use serde_json::{Map, Value, json};

use crate::common::openai::{self, body};

const HOST: &str = "api.openai.com/*";

/// `openAiProvider()`.
fn provider() -> Arc<Provider> {
    AiManager::current().text_provider("openai").unwrap()
}

/// `fakeOpenAiStoreResponse()`.
fn fake_store_response() -> FakeResponse {
    client::response().json(json!({
        "id": "vs-123",
        "name": "Test Store",
        "status": "completed",
        "file_counts": {"completed": 5, "in_progress": 1, "failed": 0},
    }))
}

/// `fakeOpenAiStoreFile()`.
fn store_file(id: &str, status: &str, attributes: Value) -> Value {
    json!({"id": id, "object": "vector_store.file", "vector_store_id": "vs-123", "status": status, "attributes": attributes})
}

fn object(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}

#[laravel::test(app = openai::app)]
async fn get_store_sends_correct_request(_app: Application) {
    let http = client::fake().with(HOST, fake_store_response());

    let store = Stores::get("vs-123").provider("openai").await.unwrap();

    assert_eq!(store.id, "vs-123");
    assert_eq!(store.name.as_deref(), Some("Test Store"));
    assert_eq!(store.file_counts.completed, 5);
    assert_eq!(store.file_counts.pending, 1);
    assert_eq!(store.file_counts.failed, 0);
    assert!(store.ready);
    http.assert_sent(|request| {
        *request.method() == Method::GET
            && request.url() == "https://api.openai.com/v1/vector_stores/vs-123"
            && request.header("Authorization") == Some("Bearer test-key")
    });
}

#[laravel::test(app = openai::app)]
async fn create_store_sends_correct_request(_app: Application) {
    let http = client::fake().with(HOST, fake_store_response());

    let store = Stores::create("Test Store").provider("openai").await.unwrap();

    assert_eq!(store.id, "vs-123");
    assert_eq!(store.name.as_deref(), Some("Test Store"));
    http.assert_sent(|request| {
        *request.method() == Method::POST && request.url() == "https://api.openai.com/v1/vector_stores" && body(request)["name"] == "Test Store"
    });
}

#[laravel::test(app = openai::app)]
async fn create_store_maps_description_to_metadata(_app: Application) {
    let http = client::fake().with(HOST, fake_store_response());

    Stores::create("Test Store").description("A test store").provider("openai").await.unwrap();

    http.assert_sent(|request| {
        let data = body(request);
        *request.method() == Method::POST && data.get("description").is_none() && data["metadata"] == json!({"description": "A test store"})
    });
}

#[laravel::test(app = openai::app)]
async fn create_store_includes_file_ids_in_request(_app: Application) {
    let http = client::fake().with(HOST, fake_store_response());

    Stores::create("Test Store").file_ids(["file-1", "file-2"]).provider("openai").await.unwrap();

    http.assert_sent(|request| *request.method() == Method::POST && body(request)["file_ids"] == json!(["file-1", "file-2"]));
}

#[laravel::test(app = openai::app)]
async fn create_store_includes_expiration_when_provided(_app: Application) {
    let http = client::fake().with(HOST, fake_store_response());

    Stores::create("Expiring Store").expires_when_idle_for(Duration::from_secs(7 * 86_400)).provider("openai").await.unwrap();

    http.assert_sent(|request| {
        let expires = &body(request)["expires_after"];
        *request.method() == Method::POST && expires["anchor"] == "last_active_at" && expires["days"] == 7
    });
}

#[laravel::test(app = openai::app)]
async fn add_file_sends_correct_request(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"id": "doc-456"})));

    let provider = provider();
    let document_id = provider.store_gateway().unwrap().add_file(&provider, "vs-123", "file-789", &Map::new()).await.unwrap();

    assert_eq!(document_id, "doc-456");
    http.assert_sent(|request| {
        *request.method() == Method::POST
            && request.url() == "https://api.openai.com/v1/vector_stores/vs-123/files"
            && body(request)["file_id"] == "file-789"
    });
}

#[laravel::test(app = openai::app)]
async fn add_file_with_metadata_includes_attributes(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"id": "doc-456"})));

    let provider = provider();
    provider.store_gateway().unwrap().add_file(&provider, "vs-123", "file-789", &object(json!({"company": "laravel"}))).await.unwrap();

    http.assert_sent(|request| body(request)["attributes"] == json!({"company": "laravel"}));
}

#[laravel::test(app = openai::app)]
async fn remove_file_sends_correct_request(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"deleted": true})));

    let provider = provider();
    assert!(provider.store_gateway().unwrap().remove_file(&provider, "vs-123", "doc-456").await.unwrap());

    http.assert_sent(|request| {
        *request.method() == Method::DELETE && request.url() == "https://api.openai.com/v1/vector_stores/vs-123/files/doc-456"
    });
}

#[laravel::test(app = openai::app)]
async fn delete_store_sends_correct_request(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"deleted": true})));

    assert!(Stores::delete("vs-123").provider("openai").await.unwrap());

    http.assert_sent(|request| {
        *request.method() == Method::DELETE
            && request.url() == "https://api.openai.com/v1/vector_stores/vs-123"
            && request.header("Authorization") == Some("Bearer test-key")
    });
}

#[laravel::test(app = openai::app)]
async fn remove_file_encodes_the_store_and_document_ids_as_single_path_segments(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"deleted": true})));

    let provider = provider();
    provider.store_gateway().unwrap().remove_file(&provider, "vs-123#", "../../files/file-456").await.unwrap();

    http.assert_sent(|request| {
        *request.method() == Method::DELETE
            && request.url() == "https://api.openai.com/v1/vector_stores/vs-123%23/files/..%2F..%2Ffiles%2Ffile-456"
    });
}

#[laravel::test(app = openai::app)]
async fn delete_store_encodes_the_id_as_a_single_path_segment(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"deleted": true})));

    Stores::delete("../files/file-456").provider("openai").await.unwrap();

    http.assert_sent(|request| {
        *request.method() == Method::DELETE && request.url() == "https://api.openai.com/v1/vector_stores/..%2Ffiles%2Ffile-456"
    });
}

#[laravel::test(app = openai::app)]
async fn list_files_returns_the_documents_in_the_store(_app: Application) {
    let http = client::fake()
        .with(
            "api.openai.com/v1/vector_stores/vs-123/files*",
            client::response().json(json!({
                "object": "list",
                "data": [
                    store_file("file-1", "completed", json!({"company": "laravel"})),
                    store_file("file-2", "in_progress", Value::Null),
                    store_file("file-3", "failed", Value::Null),
                    store_file("file-4", "cancelled", Value::Null),
                ],
                "first_id": "file-1",
                "last_id": "file-4",
                "has_more": false,
            })),
        )
        .with(HOST, fake_store_response());

    let documents = Stores::get("vs-123").provider("openai").await.unwrap().documents().await.unwrap();

    assert_eq!(documents.len(), 4);
    assert_eq!(documents[0].id, "file-1");
    assert_eq!(documents[0].file_id.as_deref(), Some("file-1"));
    assert_eq!(documents[0].status, Some(StoreDocumentStatus::Completed));
    assert!(documents[0].completed());
    assert_eq!(documents[0].metadata, object(json!({"company": "laravel"})));
    assert_eq!(documents[1].status, Some(StoreDocumentStatus::Pending));
    assert!(documents[1].metadata.is_empty());
    assert_eq!(documents[2].status, Some(StoreDocumentStatus::Failed));
    assert_eq!(documents[3].status, Some(StoreDocumentStatus::Failed));
    http.assert_sent(|request| {
        *request.method() == Method::GET
            && request.url() == "https://api.openai.com/v1/vector_stores/vs-123/files?limit=100"
            && request.header("Authorization") == Some("Bearer test-key")
    });
}

#[laravel::test(app = openai::app)]
async fn list_files_follows_the_cursor_to_the_next_page(_app: Application) {
    let http = client::fake().with(
        "api.openai.com/v1/vector_stores/vs-123/files*",
        client::sequence()
            .push(client::response().json(json!({
                "object": "list",
                "data": [store_file("file-1", "completed", Value::Null), store_file("file-2", "completed", Value::Null)],
                "last_id": "file-2",
                "has_more": true,
            })))
            .push(client::response().json(json!({
                "object": "list",
                "data": [store_file("file-3", "completed", Value::Null)],
                "last_id": "file-3",
                "has_more": false,
            }))),
    );

    let provider = provider();
    let ids: Vec<String> = provider.store_gateway().unwrap().list_files(&provider, "vs-123").await.unwrap().into_iter().map(|d| d.id).collect();

    assert_eq!(ids, ["file-1", "file-2", "file-3"]);
    http.assert_sent_count(2);
    http.assert_sent(|request| request.url() == "https://api.openai.com/v1/vector_stores/vs-123/files?limit=100&after=file-2");
}

#[laravel::test(app = openai::app)]
async fn list_files_returns_an_empty_collection_for_an_empty_store(_app: Application) {
    let _http = client::fake().with(HOST, client::response().json(json!({"object": "list", "data": [], "has_more": false})));

    let provider = provider();

    assert!(provider.store_gateway().unwrap().list_files(&provider, "vs-123").await.unwrap().is_empty());
}

#[laravel::test(app = openai::app)]
async fn list_files_encodes_the_store_id_as_a_single_path_segment(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"object": "list", "data": [], "has_more": false})));

    let provider = provider();
    provider.store_gateway().unwrap().list_files(&provider, "../files").await.unwrap();

    http.assert_sent(|request| request.url() == "https://api.openai.com/v1/vector_stores/..%2Ffiles/files?limit=100");
}

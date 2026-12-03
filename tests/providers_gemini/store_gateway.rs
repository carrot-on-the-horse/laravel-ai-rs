//! Ported from tests/Feature/Providers/Gemini/StoreGatewayTest.php.
//!
//! PHP's `$provider->storeGateway()` is `Provider::store_gateway()`, and `Sleep::fake()` is
//! `laravel_ai_rs::testing::Sleep::fake()`, which only covers the SDK's own waits.

use std::sync::Arc;
use std::time::Duration;

use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::manager::AiManager;
use laravel_ai_rs::providers::Provider;
use laravel_ai_rs::stores::{StoreDocumentStatus, StoreGateway};
use laravel_ai_rs::testing::Sleep;
use laravel_ai_rs::{Error, Stores};
use serde_json::{Map, Value, json};

use crate::common::gemini;

const HOST: &str = "generativelanguage.googleapis.com/*";
const BASE: &str = "https://generativelanguage.googleapis.com/v1beta";

fn app() -> Application {
    app_with(|_| {})
}

fn app_with(configure: impl FnOnce(&mut Map<String, Value>) + 'static) -> Application {
    gemini::app_with(|settings| {
        settings.insert("key".into(), "test-gemini-key".into());
        configure(settings);
    })
}

fn gemini_provider() -> (Arc<Provider>, Arc<dyn StoreGateway>) {
    let provider = AiManager::current().text_provider("gemini").unwrap();
    let gateway = provider.store_gateway().unwrap();
    (provider, gateway)
}

fn fake_store_response() -> client::FakeResponse {
    client::response().json(json!({
        "name": "fileSearchStores/store123",
        "displayName": "Test Store",
        "activeDocumentsCount": 5,
        "pendingDocumentsCount": 1,
        "failedDocumentsCount": 0,
    }))
}

fn operation(done: bool, document: Option<&str>) -> client::FakeResponse {
    let mut body = json!({"name": "fileSearchStores/store123/operations/import456", "done": done});
    if let Some(document) = document {
        body["response"] = json!({"documentName": document});
    }
    client::response().json(body)
}

fn empty() -> client::FakeResponse {
    client::response().json(json!([]))
}

fn json_body(request: &Request) -> Value {
    serde_json::from_slice(request.body()).unwrap()
}

#[laravel::test(app = app)]
async fn get_store_sends_correct_request(_app: Application) {
    let http = client::fake().with(HOST, fake_store_response());

    let store = Stores::get("store123").provider("gemini").await.unwrap();

    assert_eq!(store.id, "fileSearchStores/store123");
    assert_eq!(store.name.as_deref(), Some("Test Store"));
    assert_eq!(store.file_counts.completed, 5);
    assert_eq!(store.file_counts.pending, 1);
    assert_eq!(store.file_counts.failed, 0);
    assert!(store.ready);
    let request = &http.sent()[0];
    assert_eq!(request.method().as_str(), "GET");
    assert!(request.url().contains("v1beta/fileSearchStores/store123"));
    assert_eq!(request.header("x-goog-api-key"), Some("test-gemini-key"));
}

#[laravel::test(app = app)]
async fn get_store_normalizes_id_with_prefix(_app: Application) {
    let http = client::fake().with(HOST, fake_store_response());

    Stores::get("fileSearchStores/store123").provider("gemini").await.unwrap();

    let url = http.sent()[0].url().to_string();
    assert!(url.contains("v1beta/fileSearchStores/store123"));
    assert!(!url.contains("fileSearchStores/fileSearchStores/"));
}

#[laravel::test(app = app)]
async fn create_store_sends_correct_request(_app: Application) {
    let http = client::fake().with(HOST, fake_store_response());

    let store = Stores::create("Test Store").provider("gemini").await.unwrap();

    assert_eq!(store.id, "fileSearchStores/store123");
    assert_eq!(store.name.as_deref(), Some("Test Store"));
    let request = &http.sent()[0];
    assert_eq!(request.method().as_str(), "POST");
    assert!(request.url().contains("v1beta/fileSearchStores"));
    assert_eq!(json_body(request)["displayName"], "Test Store");
}

#[laravel::test(app = app)]
async fn create_store_with_file_ids_adds_files(_app: Application) {
    let http = client::fake().with(
        HOST,
        client::sequence()
            .push(client::response().json(json!({"name": "fileSearchStores/store123"})))
            .push(fake_store_response())
            .push(client::response().json(json!({
                "name": "fileSearchStores/store123/operations/import1",
                "done": true,
                "response": {"documentName": "fileSearchStores/store123/documents/doc1"},
            })))
            .push(client::response().json(json!({
                "name": "fileSearchStores/store123/operations/import2",
                "done": true,
                "response": {"documentName": "fileSearchStores/store123/documents/doc2"},
            }))),
    );

    Stores::create("Test Store").file_ids(["files/file1", "files/file2"]).provider("gemini").await.unwrap();

    assert_eq!(http.sent().len(), 4);
}

#[laravel::test(app = app)]
async fn add_file_sends_correct_request(_app: Application) {
    let http = client::fake().with(HOST, operation(true, Some("fileSearchStores/store123/documents/doc456")));

    let (provider, gateway) = gemini_provider();
    let document_id = gateway.add_file(&provider, "store123", "file789", &Map::new()).await.unwrap();

    assert_eq!(document_id, "doc456");
    let request = &http.sent()[0];
    assert_eq!(request.method().as_str(), "POST");
    assert!(request.url().contains("fileSearchStores/store123:importFile"));
    assert_eq!(json_body(request)["fileName"], "files/file789");
}

#[laravel::test(app = app)]
async fn add_file_waits_for_the_import_operation_and_returns_the_document_id(_app: Application) {
    Sleep::fake();
    let http = client::fake().with(
        HOST,
        client::sequence().push(operation(false, None)).push(operation(true, Some("fileSearchStores/store123/documents/doc456"))),
    );

    let (provider, gateway) = gemini_provider();
    let document_id = gateway.add_file(&provider, "store123", "file789", &Map::new()).await.unwrap();

    assert_eq!(document_id, "doc456");
    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    assert!(sent.iter().any(|r| r.method().as_str() == "GET" && r.url().contains("fileSearchStores/store123/operations/import456")));
    Sleep::assert_sequence(&[Duration::from_secs(5)]);
}

#[laravel::test(app = app)]
async fn add_file_reports_an_import_operation_error(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::response().json(json!({
            "name": "fileSearchStores/store123/operations/import456",
            "done": true,
            "error": {"code": 13, "message": "Indexing failed."},
        })),
    );

    let (provider, gateway) = gemini_provider();
    let error = gateway.add_file(&provider, "store123", "file789", &Map::new()).await.unwrap_err();

    assert!(matches!(&error, Error::Ai(m) if m == "Gemini Error: [13] Indexing failed."), "{error:?}");
}

#[laravel::test(app = app)]
async fn add_file_rejects_a_completed_import_without_a_document_name(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::response().json(json!({"name": "fileSearchStores/store123/operations/import456", "done": true, "response": {}})),
    );

    let (provider, gateway) = gemini_provider();
    let error = gateway.add_file(&provider, "store123", "file789", &Map::new()).await.unwrap_err();

    assert!(
        matches!(&error, Error::Ai(m) if m == "Gemini Error: [invalid_response] File import completed without a document name."),
        "{error:?}"
    );
}

#[laravel::test(app = app)]
async fn add_file_times_out_when_the_import_operation_never_completes(_app: Application) {
    Sleep::fake();
    let http = client::fake().with(HOST, operation(false, None));

    let (provider, gateway) = gemini_provider();
    let error = gateway.add_file(&provider, "store123", "file789", &Map::new()).await.unwrap_err();

    assert!(matches!(&error, Error::Ai(m) if m == "Gemini Error: [timeout] File import operation did not complete."), "{error:?}");
    assert_eq!(http.sent().len(), 61);
}

#[laravel::test(app = app)]
async fn add_file_with_metadata_formats_correctly(_app: Application) {
    let http = client::fake().with(HOST, operation(true, Some("fileSearchStores/store123/documents/doc456")));

    let (provider, gateway) = gemini_provider();
    let metadata = json!({"company": "laravel", "priority": 5, "tags": ["php", "framework"]});
    gateway.add_file(&provider, "store123", "file789", metadata.as_object().unwrap()).await.unwrap();

    let body = json_body(&http.sent()[0]);
    let entries = body["customMetadata"].as_array().unwrap();
    let entry = |key: &str| entries.iter().find(|e| e["key"] == key).unwrap().clone();
    assert_eq!(entry("company")["stringValue"], "laravel");
    assert_eq!(entry("priority")["numericValue"], 5);
    assert_eq!(entry("tags")["stringListValue"]["values"], json!(["php", "framework"]));
}

#[laravel::test(app = app)]
async fn remove_file_sends_correct_request(_app: Application) {
    let http = client::fake().with(HOST, empty());

    let (provider, gateway) = gemini_provider();
    assert!(gateway.remove_file(&provider, "store123", "doc456").await.unwrap());

    let request = &http.sent()[0];
    assert_eq!(request.method().as_str(), "DELETE");
    assert!(request.url().contains("fileSearchStores/store123/documents/doc456"));
}

#[laravel::test(app = app)]
async fn remove_file_normalizes_document_id_with_files_prefix(_app: Application) {
    let http = client::fake().with(HOST, empty());

    let (provider, gateway) = gemini_provider();
    gateway.remove_file(&provider, "store123", "files/doc456").await.unwrap();

    assert!(http.sent()[0].url().contains("fileSearchStores/store123/documents/doc456"));
}

#[laravel::test(app = app)]
async fn remove_file_normalizes_document_id_with_documents_prefix(_app: Application) {
    let http = client::fake().with(HOST, empty());

    let (provider, gateway) = gemini_provider();
    gateway.remove_file(&provider, "store123", "documents/doc456").await.unwrap();

    assert!(http.sent()[0].url().contains("fileSearchStores/store123/documents/doc456"));
}

#[laravel::test(app = app)]
async fn remove_file_accepts_full_document_path(_app: Application) {
    let http = client::fake().with(HOST, empty());

    let (provider, gateway) = gemini_provider();
    gateway.remove_file(&provider, "store123", "fileSearchStores/store123/documents/doc456").await.unwrap();

    let url = http.sent()[0].url().to_string();
    assert!(url.contains("fileSearchStores/store123/documents/doc456"));
    assert!(!url.contains("fileSearchStores/store123/documents/fileSearchStores/"));
}

#[laravel::test(app = app)]
async fn delete_store_sends_correct_request(_app: Application) {
    let http = client::fake().with(HOST, empty());

    assert!(Stores::delete("store123").provider("gemini").await.unwrap());

    let request = &http.sent()[0];
    assert_eq!(request.method().as_str(), "DELETE");
    assert!(request.url().contains("v1beta/fileSearchStores/store123"));
    assert_eq!(request.header("x-goog-api-key"), Some("test-gemini-key"));
}

fn custom_url_app() -> Application {
    app_with(|settings| {
        settings.insert("url".into(), "https://custom.api.example.com/v1beta".into());
    })
}

#[laravel::test(app = custom_url_app)]
async fn store_gateway_uses_custom_base_url(_app: Application) {
    let http = client::fake().with("custom.api.example.com/*", fake_store_response());

    Stores::get("store123").provider("gemini").await.unwrap();

    assert!(http.sent()[0].url().contains("custom.api.example.com/v1beta/fileSearchStores/store123"));
}

#[laravel::test(app = app)]
async fn removing_a_document_deletes_the_file_it_was_imported_from_not_the_document(_app: Application) {
    let http = client::fake()
        .with("*:importFile", operation(true, Some("fileSearchStores/store123/documents/file789-abc123")))
        .with("*/fileSearchStores/store123", fake_store_response())
        .with(HOST, empty());

    let store = Stores::get("store123").provider("gemini").await.unwrap();
    let document = store.add("files/file789").await.unwrap();

    assert_eq!(document.id, "file789-abc123");
    assert_eq!(document.file_id.as_deref(), Some("files/file789"));
    assert!(store.remove_and_delete_file(&document).await.unwrap());

    let deletes: Vec<String> =
        http.sent().iter().filter(|r| r.method().as_str() == "DELETE").map(|r| r.url().to_string()).collect();
    // Gemini mints a document ID of its own, so deleting files/{document} would 403.
    assert_eq!(deletes.len(), 2);
    assert!(deletes[0].contains("fileSearchStores/store123/documents/file789-abc123"));
    assert!(deletes[1].ends_with("/files/file789"));
    assert!(!deletes[1].contains("file789-abc123"));
}

#[laravel::test(app = app)]
async fn deleting_a_store_forces_removal_so_a_non_empty_store_still_deletes(_app: Application) {
    let http = client::fake().with(HOST, empty());

    let (provider, gateway) = gemini_provider();
    assert!(gateway.delete_store(&provider, "store123").await.unwrap());

    // Gemini rejects deleting a non-empty store unless force is a query parameter.
    let request = &http.sent()[0];
    assert!(request.url().ends_with("/fileSearchStores/store123?force=true"));
    assert_eq!(request.method().as_str(), "DELETE");
}

#[laravel::test(app = app)]
async fn removing_a_document_sends_force_as_a_query_parameter(_app: Application) {
    let http = client::fake().with(HOST, empty());

    let (provider, gateway) = gemini_provider();
    gateway.remove_file(&provider, "store123", "doc456").await.unwrap();

    let request = &http.sent()[0];
    assert!(request.url().ends_with("/fileSearchStores/store123/documents/doc456?force=true"));
    assert!(request.body().is_empty());
}

#[laravel::test(app = app)]
async fn delete_store_encodes_the_id_as_a_single_path_segment(_app: Application) {
    let http = client::fake().with(HOST, empty());

    Stores::delete("fileSearchStores/../files/abc123#").provider("gemini").await.unwrap();

    let request = &http.sent()[0];
    assert_eq!(request.method().as_str(), "DELETE");
    assert_eq!(request.url(), format!("{BASE}/fileSearchStores/..%2Ffiles%2Fabc123%23?force=true"));
}

#[laravel::test(app = app)]
async fn remove_file_encodes_the_document_id_as_a_single_path_segment(_app: Application) {
    let http = client::fake().with(HOST, empty());

    let (provider, gateway) = gemini_provider();
    gateway.remove_file(&provider, "store123", "documents/../../store456").await.unwrap();

    let request = &http.sent()[0];
    assert_eq!(request.method().as_str(), "DELETE");
    assert!(request.url().starts_with(&format!("{BASE}/fileSearchStores/store123/documents/..%2F..%2Fstore456")));
}

#[laravel::test(app = app)]
async fn remove_file_rebuilds_a_full_document_path_from_encoded_segments(_app: Application) {
    let http = client::fake().with(HOST, empty());

    let (provider, gateway) = gemini_provider();
    gateway.remove_file(&provider, "store123", "fileSearchStores/store123/documents/doc456?force=false").await.unwrap();

    let request = &http.sent()[0];
    assert_eq!(request.method().as_str(), "DELETE");
    assert!(request.url().starts_with(&format!("{BASE}/fileSearchStores/store123/documents/doc456%3Fforce%3Dfalse")));
}

#[laravel::test(app = app)]
async fn a_rejected_api_key_hints_at_the_key(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::response()
            .json(json!({"error": {
                "code": 400,
                "message": "API key not valid. Please pass a valid API key.",
                "status": "INVALID_ARGUMENT",
                "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}],
            }}))
            .status(400),
    );

    let error = Stores::get("store123").provider("gemini").await.unwrap_err();

    assert!(matches!(error, Error::InvalidApiKey { .. }), "{error:?}");
    assert!(error.to_string().starts_with("Missing or invalid API key for AI provider [gemini]."));
}

#[laravel::test(app = app)]
async fn list_files_returns_the_documents_in_the_store(_app: Application) {
    let http = client::fake().with(
        HOST,
        client::response().json(json!({"documents": [
            {
                "name": "fileSearchStores/store123/documents/doc-1",
                "displayName": "laravel-roadmap.txt",
                "state": "STATE_ACTIVE",
                "customMetadata": [
                    {"key": "company", "stringValue": "laravel"},
                    {"key": "year", "numericValue": 2026},
                    {"key": "tags", "stringListValue": {"values": ["php", "framework"]}},
                ],
            },
            {"name": "fileSearchStores/store123/documents/doc-2", "state": "STATE_PENDING"},
            {"name": "fileSearchStores/store123/documents/doc-3", "state": "STATE_FAILED"},
            {"name": "fileSearchStores/store123/documents/doc-4", "state": "STATE_UNSPECIFIED"},
        ]})),
    );

    let (provider, gateway) = gemini_provider();
    let documents = gateway.list_files(&provider, "store123").await.unwrap();

    assert_eq!(documents.len(), 4);
    assert_eq!(documents[0].id, "doc-1");
    assert_eq!(documents[0].file_id, None);
    assert_eq!(documents[0].status, Some(StoreDocumentStatus::Completed));
    assert_eq!(Value::Object(documents[0].metadata.clone()), json!({"company": "laravel", "year": 2026, "tags": ["php", "framework"]}));
    assert_eq!(documents[1].status, Some(StoreDocumentStatus::Pending));
    assert!(documents[1].metadata.is_empty());
    assert_eq!(documents[2].status, Some(StoreDocumentStatus::Failed));
    assert_eq!(documents[3].status, None);
    let request = &http.sent()[0];
    assert_eq!(request.method().as_str(), "GET");
    assert_eq!(request.url(), format!("{BASE}/fileSearchStores/store123/documents?pageSize=20"));
    assert_eq!(request.header("x-goog-api-key"), Some("test-gemini-key"));
}

#[laravel::test(app = app)]
async fn list_files_follows_the_page_token_to_the_next_page(_app: Application) {
    let http = client::fake().with(
        HOST,
        client::sequence()
            .push(client::response().json(json!({
                "documents": [{"name": "fileSearchStores/store123/documents/doc-1", "state": "STATE_ACTIVE"}],
                "nextPageToken": "page-2",
            })))
            .push(client::response().json(json!({
                "documents": [{"name": "fileSearchStores/store123/documents/doc-2", "state": "STATE_ACTIVE"}],
            }))),
    );

    let (provider, gateway) = gemini_provider();
    let ids: Vec<String> = gateway.list_files(&provider, "store123").await.unwrap().into_iter().map(|d| d.id).collect();

    assert_eq!(ids, ["doc-1", "doc-2"]);
    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    assert!(sent.iter().any(|r| r.url() == format!("{BASE}/fileSearchStores/store123/documents?pageSize=20&pageToken=page-2")));
}

#[laravel::test(app = app)]
async fn list_files_normalizes_the_store_id_with_prefix(_app: Application) {
    let http = client::fake().with(HOST, empty());

    let (provider, gateway) = gemini_provider();
    assert!(gateway.list_files(&provider, "fileSearchStores/store123").await.unwrap().is_empty());

    assert!(http.sent()[0].url().contains("v1beta/fileSearchStores/store123/documents?"));
}

#[laravel::test(app = app)]
async fn listed_documents_can_be_removed_by_their_id(_app: Application) {
    let http = client::fake().with(
        HOST,
        client::sequence()
            .push(client::response().json(json!({"documents": [{"name": "fileSearchStores/store123/documents/doc-1", "state": "STATE_ACTIVE"}]})))
            .push(empty()),
    );

    let (provider, gateway) = gemini_provider();
    let document = gateway.list_files(&provider, "store123").await.unwrap().remove(0);
    gateway.remove_file(&provider, "store123", &document.id).await.unwrap();

    assert!(http.sent().iter().any(|r| r.method().as_str() == "DELETE"
        && r.url().contains("fileSearchStores/store123/documents/doc-1?force=true")));
}

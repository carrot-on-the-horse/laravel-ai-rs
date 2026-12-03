//! Ported from tests/Feature/Providers/Gemini/FileGatewayTest.php.
//!
//! PHP sends nested multipart fields as arrays; Laravel for Rust flattens them to
//! `file[display_name]`-style names, which these tests read.

use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::files::{Document, Files};
use laravel_ai_rs::Error;
use serde_json::{Map, Value, json};

use crate::common::gemini;

const HOST: &str = "generativelanguage.googleapis.com/*";

fn app() -> Application {
    app_with(|_| {})
}

fn app_with(configure: impl FnOnce(&mut Map<String, Value>) + 'static) -> Application {
    gemini::app_with(|settings| {
        settings.insert("key".into(), "test-gemini-key".into());
        configure(settings);
    })
}

fn uploaded() -> client::FakeResponse {
    client::response().json(json!({"file": {"name": "files/uploaded123"}}))
}

async fn sent_upload(document: laravel_ai_rs::files::File) -> Request {
    let http = client::fake().with(HOST, uploaded());
    document.put().provider("gemini").await.unwrap();
    http.sent().remove(0)
}

fn hello() -> laravel_ai_rs::files::File {
    Document::from_string("Hello, World!", Some("text/plain")).named("hello.txt")
}

#[laravel::test(app = app)]
async fn get_file_sends_correct_request(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"name": "files/abc123", "mimeType": "text/plain"})));

    let response = Files::get("abc123").provider("gemini").await.unwrap();

    assert_eq!(response.id, "files/abc123");
    assert!(response.raw.is_some());
    assert_eq!(response.mime.as_deref(), Some("text/plain"));
    let request = &http.sent()[0];
    assert_eq!(request.method().as_str(), "GET");
    assert!(request.url().contains("v1beta/files/abc123"));
    assert_eq!(request.header("x-goog-api-key"), Some("test-gemini-key"));
}

#[laravel::test(app = app)]
async fn get_file_normalizes_id_with_prefix(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"name": "files/abc123", "mimeType": "application/pdf"})));

    Files::get("files/abc123").provider("gemini").await.unwrap();

    let url = http.sent()[0].url().to_string();
    assert!(url.contains("v1beta/files/abc123"));
    assert!(!url.contains("files/files/"));
}

#[laravel::test(app = app)]
async fn put_file_sends_multipart_upload(_app: Application) {
    let http = client::fake().with(HOST, uploaded());

    let response = hello().put().provider("gemini").await.unwrap();

    assert_eq!(response.id, "files/uploaded123");
    assert!(response.raw.is_some());
    let request = &http.sent()[0];
    assert_eq!(request.method().as_str(), "POST");
    assert!(request.url().contains("/upload/v1beta/files"));
    assert_eq!(request.header("x-goog-api-key"), Some("test-gemini-key"));
    assert_eq!(request.files()[0].file_name(), "hello.txt");
    assert_eq!(request.files()[0].contents(), b"Hello, World!");
}

#[laravel::test(app = app)]
async fn put_file_merges_flat_provider_options_into_the_upload_body(_app: Application) {
    let data = sent_upload(hello().with_provider_options(json!({"mime_type": "image/png"}))).await.data();

    assert_eq!(data["mime_type"], "image/png");
    assert_eq!(data["file[display_name]"], "hello.txt");
}

#[laravel::test(app = app)]
async fn put_file_provider_options_override_only_the_file_metadata_keys_they_specify(_app: Application) {
    let data = sent_upload(hello().with_provider_options(json!({"file": {"display_name": "override.txt"}}))).await.data();

    assert_eq!(data["file[display_name]"], "override.txt");
}

#[laravel::test(app = app)]
async fn put_file_provider_options_deep_merge_into_the_file_metadata_without_wiping_the_display_name(_app: Application) {
    let data = sent_upload(hello().with_provider_options(json!({"file": {"mime_type": "image/png"}}))).await.data();

    assert_eq!(data["file[display_name]"], "hello.txt");
    assert_eq!(data["file[mime_type]"], "image/png");
}

#[laravel::test(app = app)]
async fn delete_file_sends_correct_request(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({})));

    Files::delete("abc123").provider("gemini").await.unwrap();

    let request = &http.sent()[0];
    assert_eq!(request.method().as_str(), "DELETE");
    assert!(request.url().contains("v1beta/files/abc123"));
    assert_eq!(request.header("x-goog-api-key"), Some("test-gemini-key"));
}

#[laravel::test(app = app)]
async fn delete_file_normalizes_id_with_prefix(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({})));

    Files::delete("files/abc123").provider("gemini").await.unwrap();

    let url = http.sent()[0].url().to_string();
    assert!(url.contains("v1beta/files/abc123"));
    assert!(!url.contains("files/files/"));
}

fn custom_url_app() -> Application {
    app_with(|settings| {
        settings.insert("url".into(), "https://custom.api.example.com/v1beta".into());
    })
}

#[laravel::test(app = custom_url_app)]
async fn file_gateway_uses_custom_base_url(_app: Application) {
    let http = client::fake().with("custom.api.example.com/*", client::response().json(json!({"name": "files/abc123", "mimeType": "text/plain"})));

    Files::get("abc123").provider("gemini").await.unwrap();

    assert!(http.sent()[0].url().contains("custom.api.example.com/v1beta/files/abc123"));
}

#[laravel::test(app = app)]
async fn delete_file_encodes_the_id_as_a_single_path_segment(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({})));

    Files::delete("files/../fileSearchStores/store123?force=true").provider("gemini").await.unwrap();

    let request = &http.sent()[0];
    assert_eq!(request.method().as_str(), "DELETE");
    assert_eq!(request.url(), "https://generativelanguage.googleapis.com/v1beta/files/..%2FfileSearchStores%2Fstore123%3Fforce%3Dtrue");
}

#[laravel::test(app = app)]
async fn delete_file_rejects_a_prefixed_dot_segment_id(_app: Application) {
    let http = client::fake();

    let error = Files::delete("files/..").provider("gemini").await.unwrap_err();

    assert!(matches!(error, Error::InvalidArgument(_)), "{error:?}");
    http.assert_nothing_sent();
}

#[laravel::test(app = app)]
async fn a_rejected_api_key_hints_at_the_key(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::response().status(400).json(json!({"error": {
            "code": 400,
            "message": "API key not valid. Please pass a valid API key.",
            "status": "INVALID_ARGUMENT",
            "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}],
        }})),
    );

    let error = Files::get("abc123").provider("gemini").await.unwrap_err();

    assert!(error.to_string().starts_with("Missing or invalid API key for AI provider [gemini]."), "{error}");
}

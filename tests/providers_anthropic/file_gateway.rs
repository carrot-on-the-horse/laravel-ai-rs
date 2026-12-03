//! Ported from tests/Feature/Providers/Anthropic/FileGatewayTest.php.

use laravel::http::Method;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::files::{Document, Files};
use serde_json::json;

use crate::common::anthropic;

const HOST: &str = "api.anthropic.com/*";

/// The app with an Anthropic key (the file's `beforeEach`).
fn app() -> Application {
    anthropic::app_with(|settings| {
        settings.insert("key".into(), "test-key".into());
    })
}

fn hello() -> laravel_ai_rs::files::File {
    Document::from_string("Hello, World!", Some("text/plain")).named("hello.txt")
}

#[laravel::test(app = app)]
async fn get_file_sends_correct_request(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"id": "file-abc123", "mime_type": "text/plain"})));

    let response = Files::get("file-abc123").provider("anthropic").await.unwrap();

    assert_eq!(response.id, "file-abc123");
    assert!(response.raw.is_some());
    http.assert_sent(|request| {
        *request.method() == Method::GET
            && request.url() == "https://api.anthropic.com/v1/files/file-abc123"
            && request.header("x-api-key") == Some("test-key")
    });
}

#[laravel::test(app = app)]
async fn put_file_sends_multipart_upload(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"id": "file-uploaded123"})));

    let response = hello().put().provider("anthropic").await.unwrap();

    assert_eq!(response.id, "file-uploaded123");
    assert!(response.raw.is_some());
    let request = &http.sent()[0];
    assert_eq!(*request.method(), Method::POST);
    assert_eq!(request.url(), "https://api.anthropic.com/v1/files");
    assert!(request.header("Content-Type").unwrap_or_default().contains("multipart/form-data"));
    assert_eq!(request.header("x-api-key"), Some("test-key"));
}

#[laravel::test(app = app)]
async fn put_file_forwards_provider_options_into_the_multipart_upload(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"id": "file-uploaded123"})));

    hello().with_provider_options(json!({"custom_field": "value"})).put().provider("anthropic").await.unwrap();

    assert_eq!(http.sent()[0].data()["custom_field"], "value");
}

#[laravel::test(app = app)]
async fn delete_file_sends_correct_request(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"id": "file-abc123"})));

    Files::delete("file-abc123").provider("anthropic").await.unwrap();

    http.assert_sent(|request| {
        *request.method() == Method::DELETE
            && request.url() == "https://api.anthropic.com/v1/files/file-abc123"
            && request.header("x-api-key") == Some("test-key")
    });
}

#[laravel::test(app = app)]
async fn delete_file_encodes_the_id_as_a_single_path_segment(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"id": "file-abc123"})));

    Files::delete("../skills/skill-123?beta=true").provider("anthropic").await.unwrap();

    http.assert_sent(|request| {
        *request.method() == Method::DELETE && request.url() == "https://api.anthropic.com/v1/files/..%2Fskills%2Fskill-123%3Fbeta%3Dtrue"
    });
}

//! Ported from tests/Feature/Providers/OpenRouter/FileGatewayTest.php.
//!
//! PHP's `withProviderOptions()` closure receives a `Lab`; the Rust one receives the provider's
//! driver name.

use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::files::{Document, Files};
use serde_json::json;

use crate::helpers::{self, HOST};

fn hello() -> laravel_ai_rs::files::File {
    Document::from_string("Hello, World!", Some("text/plain")).named("hello.txt")
}

fn authorized(request: &Request) -> bool {
    request.header("Authorization") == Some("Bearer test-key")
}

#[laravel::test(app = helpers::app)]
async fn get_file_sends_correct_request_and_exposes_the_mime_type(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"id": "or_file_abc123", "mime_type": "text/csv"})));

    let response = Files::get("or_file_abc123").provider("openrouter").await.unwrap();

    assert_eq!(response.id, "or_file_abc123");
    assert!(response.raw.is_some());
    assert_eq!(response.mime_type(), Some("text/csv"));
    http.assert_sent(|request| {
        request.method().as_str() == "GET" && request.url() == "https://openrouter.ai/api/v1/files/or_file_abc123" && authorized(request)
    });
}

#[laravel::test(app = helpers::app)]
async fn get_file_exposes_a_null_mime_type_when_the_provider_omits_it(_app: Application) {
    let _http = client::fake().with(HOST, client::response().json(json!({"id": "or_file_abc123"})));

    assert_eq!(Files::get("or_file_abc123").provider("openrouter").await.unwrap().mime_type(), None);
}

#[laravel::test(app = helpers::app)]
async fn put_file_sends_the_file_as_a_multipart_upload(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"id": "or_file_uploaded123"})));

    let response = hello().put().provider("openrouter").await.unwrap();

    assert_eq!(response.id, "or_file_uploaded123");
    assert!(response.raw.is_some());
    let request = &http.sent()[0];
    assert_eq!(request.method().as_str(), "POST");
    assert_eq!(request.url(), "https://openrouter.ai/api/v1/files");
    assert!(request.header("Content-Type").unwrap_or_default().contains("multipart/form-data"));
    let file = request.files().iter().find(|f| f.name() == "file").expect("the file part");
    assert_eq!(file.contents(), b"Hello, World!");
    assert_eq!(file.file_name(), "hello.txt");
    assert!(authorized(request));
}

#[laravel::test(app = helpers::app)]
async fn provider_options_are_resolved_with_the_openrouter_key(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"id": "or_file_uploaded123"})));

    hello()
        .with_provider_options_using(|provider| match provider {
            "openrouter" => json!({"workspace_id": "ws_123"}),
            _ => json!({}),
        })
        .put()
        .provider("openrouter")
        .await
        .unwrap();

    assert_eq!(http.sent()[0].data()["workspace_id"], "ws_123");
}

#[laravel::test(app = helpers::app)]
async fn delete_file_sends_correct_request(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"id": "or_file_abc123", "deleted": true})));

    Files::delete("or_file_abc123").provider("openrouter").await.unwrap();

    http.assert_sent(|request| {
        request.method().as_str() == "DELETE" && request.url() == "https://openrouter.ai/api/v1/files/or_file_abc123" && authorized(request)
    });
}

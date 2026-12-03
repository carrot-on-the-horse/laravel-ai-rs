//! Ported from tests/Feature/Providers/OpenAi/BaseUrlTest.php.
//!
//! PHP's fake answers by method and URL; here the answers come in the order the requests are
//! sent, and each request's method and URL is asserted.

use laravel::http::Method;
use laravel::http::client::{self, HttpFake};
use laravel::testing::prelude::*;
use laravel_ai_rs::files::{Document, Files};
use laravel_ai_rs::{Promptable, Stores, agent};
use serde_json::json;

use crate::common::openai::{self, fake_response};

const CUSTOM_URL: &str = "http://localhost:1234/v1";

fn custom_url_app() -> Application {
    openai::app_with(|settings| {
        settings.insert("url".into(), CUSTOM_URL.into());
    })
}

/// `openAiAssertRequestSent()`.
fn assert_request_sent(http: &HttpFake, method: Method, url: &str) {
    http.assert_sent(|request| *request.method() == method && request.url() == url);
}

#[laravel::test(app = custom_url_app)]
async fn openai_text_requests_use_the_configured_base_url(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello from local model"));

    let response = agent().prompt("Hello").provider("openai").await.unwrap();

    assert_eq!(response.text, "Hello from local model");
    http.assert_sent_count(1);
    assert_request_sent(&http, Method::POST, &format!("{CUSTOM_URL}/responses"));
}

#[laravel::test(app = custom_url_app)]
async fn openai_file_requests_use_the_configured_base_url(_app: Application) {
    let http = client::fake().with(
        "*",
        client::sequence()
            .push(client::response().json(json!({"id": "file_123"})))
            .push(client::response().json(json!({"id": "file_123"})))
            .push(client::response().json(json!({}))),
    );

    let stored = Files::put(Document::from_string("Hello, World!", Some("text/plain")).named("hello.txt")).provider("openai").await.unwrap();
    let retrieved = Files::get(stored.id.clone()).provider("openai").await.unwrap();
    Files::delete(stored.id.clone()).provider("openai").await.unwrap();

    assert_eq!(stored.id, "file_123");
    assert_eq!(retrieved.id, "file_123");
    http.assert_sent_count(3);
    assert_request_sent(&http, Method::POST, &format!("{CUSTOM_URL}/files"));
    assert_request_sent(&http, Method::GET, &format!("{CUSTOM_URL}/files/file_123"));
    assert_request_sent(&http, Method::DELETE, &format!("{CUSTOM_URL}/files/file_123"));
}

#[laravel::test(app = custom_url_app)]
async fn openai_store_requests_use_the_configured_base_url(_app: Application) {
    let http = client::fake().with(
        "*",
        client::sequence()
            .push(client::response().json(json!({"id": "vs_123"})))
            .push(client::response().json(json!({
                "id": "vs_123",
                "name": "Local Store",
                "status": "completed",
                "file_counts": {"completed": 0, "in_progress": 0, "failed": 0},
            })))
            .push(client::response().json(json!({"id": "vsfile_123"})))
            .push(client::response().json(json!({"deleted": true})))
            .push(client::response().json(json!({"deleted": true}))),
    );

    let store = Stores::create("Local Store").provider("openai").await.unwrap();
    let document = store.add("file_123").await.unwrap();
    let removed = store.remove(document.id.as_str()).await.unwrap();
    let deleted = store.delete().await.unwrap();

    assert_eq!(store.id, "vs_123");
    assert_eq!(store.name.as_deref(), Some("Local Store"));
    assert_eq!(document.id, "vsfile_123");
    assert!(removed);
    assert!(deleted);
    http.assert_sent_count(5);
    assert_request_sent(&http, Method::POST, &format!("{CUSTOM_URL}/vector_stores"));
    assert_request_sent(&http, Method::GET, &format!("{CUSTOM_URL}/vector_stores/vs_123"));
    assert_request_sent(&http, Method::POST, &format!("{CUSTOM_URL}/vector_stores/vs_123/files"));
    assert_request_sent(&http, Method::DELETE, &format!("{CUSTOM_URL}/vector_stores/vs_123/files/vsfile_123"));
    assert_request_sent(&http, Method::DELETE, &format!("{CUSTOM_URL}/vector_stores/vs_123"));
}

#[laravel::test(app = openai::app)]
async fn openai_requests_fall_back_to_the_default_base_url(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello from OpenAI"));

    let response = agent().prompt("Hello").provider("openai").await.unwrap();

    assert_eq!(response.text, "Hello from OpenAI");
    http.assert_sent_count(1);
    assert_request_sent(&http, Method::POST, "https://api.openai.com/v1/responses");
}

//! Ported from tests/Feature/Providers/OpenRouter/BaseUrlTest.php.

use laravel::http::client::{self, HttpFake};
use laravel::testing::prelude::*;
use laravel_ai_rs::files::Document;
use laravel_ai_rs::{Promptable, agent};
use serde_json::json;

use crate::helpers::{self, fake_response};

const CUSTOM_URL: &str = "http://localhost:1234/v1";

fn custom_url_app() -> Application {
    helpers::app_with(|settings| {
        settings.insert("url".into(), CUSTOM_URL.into());
    })
}

fn in_region_app() -> Application {
    helpers::app_with(|settings| {
        settings.insert("url".into(), "https://eu.openrouter.ai/api/v1".into());
    })
}

/// `openRouterAssertRequestSent()`.
fn assert_request_sent(http: &HttpFake, method: &str, url: &str) {
    http.assert_sent(|request| request.method().as_str() == method && request.url() == url);
}

#[laravel::test(app = custom_url_app)]
async fn openrouter_text_requests_use_the_configured_base_url(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello from local model"));

    let response = agent().prompt("Hello").provider("openrouter").await.unwrap();

    assert_eq!(response.text, "Hello from local model");
    assert_eq!(http.sent().len(), 1);
    assert_request_sent(&http, "POST", &format!("{CUSTOM_URL}/chat/completions"));
}

#[laravel::test(app = helpers::app)]
async fn openrouter_requests_fall_back_to_the_default_base_url(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello from OpenRouter"));

    let response = agent().prompt("Hello").provider("openrouter").await.unwrap();

    assert_eq!(response.text, "Hello from OpenRouter");
    assert_eq!(http.sent().len(), 1);
    assert_request_sent(&http, "POST", "https://openrouter.ai/api/v1/chat/completions");
}

#[laravel::test(app = in_region_app)]
async fn openrouter_file_requests_ignore_an_in_region_base_url(_app: Application) {
    let http = client::fake().with("*", client::response().json(json!({"id": "or_file_uploaded123"})));

    Document::from_string("Hello, World!", Some("text/plain")).named("hello.txt").put().provider("openrouter").await.unwrap();

    assert_eq!(http.sent().len(), 1);
    assert_request_sent(&http, "POST", "https://openrouter.ai/api/v1/files");
}

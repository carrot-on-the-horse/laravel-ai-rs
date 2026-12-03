//! Ported from tests/Feature/Providers/Xai/BaseUrlTest.php.

use laravel::http::Method;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Promptable, agent};
use serde_json::{Value, json};

use crate::helpers;

const CUSTOM_URL: &str = "http://localhost:1234/v1";

fn custom_url_app() -> Application {
    helpers::app_with(|settings| {
        settings.insert("url".into(), CUSTOM_URL.into());
    })
}

/// `fakeXaiBaseUrlResponseData()`.
fn response_data(text: &str) -> Value {
    json!({
        "id": "resp_123",
        "object": "response",
        "status": "completed",
        "model": helpers::MODEL,
        "output": [{"type": "message", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": text}]}],
        "usage": {"input_tokens": 1, "output_tokens": 1},
    })
}

#[laravel::test(app = custom_url_app)]
async fn xai_text_requests_use_the_configured_base_url(_app: Application) {
    let http = client::fake().with("*", client::response().json(response_data("Hello from local model")));

    let response = agent().prompt("Hello").provider("xai").await.unwrap();

    assert_eq!(response.text, "Hello from local model");
    http.assert_sent_count(1);
    http.assert_sent(|request| *request.method() == Method::POST && request.url() == format!("{CUSTOM_URL}/responses"));
}

#[laravel::test(app = helpers::app)]
async fn xai_requests_fall_back_to_the_default_base_url(_app: Application) {
    let http = client::fake().with("*", client::response().json(response_data("Hello from xAI")));

    let response = agent().prompt("Hello").provider("xai").await.unwrap();

    assert_eq!(response.text, "Hello from xAI");
    http.assert_sent_count(1);
    http.assert_sent(|request| *request.method() == Method::POST && request.url() == "https://api.x.ai/v1/responses");
}

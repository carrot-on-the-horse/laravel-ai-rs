//! Ported from tests/Feature/Providers/DeepSeek/BaseUrlTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Promptable, agent};

use crate::helpers::{self, fake_response};

const CUSTOM_URL: &str = "http://localhost:1234/v1";

fn custom_url_app() -> Application {
    helpers::app_with(|settings| {
        settings.insert("url".into(), CUSTOM_URL.into());
    })
}

#[laravel::test(app = custom_url_app)]
async fn deepseek_text_requests_use_the_configured_base_url(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello from local model"));

    let response = agent().prompt("Hello").provider("deepseek").await.unwrap();

    assert_eq!(response.text, "Hello from local model");
    let sent = http.sent();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].method().as_str(), "POST");
    assert_eq!(sent[0].url(), format!("{CUSTOM_URL}/chat/completions"));
}

#[laravel::test(app = helpers::app)]
async fn deepseek_requests_fall_back_to_the_default_base_url(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello from DeepSeek"));

    let response = agent().prompt("Hello").provider("deepseek").await.unwrap();

    assert_eq!(response.text, "Hello from DeepSeek");
    let sent = http.sent();
    assert_eq!(sent.len(), 1);
    assert_eq!(sent[0].method().as_str(), "POST");
    assert_eq!(sent[0].url(), "https://api.deepseek.com/v1/chat/completions");
}

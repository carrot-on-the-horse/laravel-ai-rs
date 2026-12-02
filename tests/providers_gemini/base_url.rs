//! Ported from tests/Feature/Providers/Gemini/BaseUrlTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;

use crate::common::agents::AssistantAgent;
use crate::common::gemini::{self, text_response};

fn proxy_app() -> Application {
    gemini::app_with(|settings| {
        settings.insert("url".into(), "https://custom-proxy.example.com/v1".into());
    })
}

#[laravel::test(app = proxy_app)]
async fn gemini_requests_use_the_configured_base_url(_app: Application) {
    let http = client::fake().with("custom-proxy.example.com/*", text_response("Hello"));

    AssistantAgent.prompt("Hi").provider("gemini").await.unwrap();

    http.assert_sent(|request| request.url().contains("https://custom-proxy.example.com/v1"));
}

#[laravel::test(app = gemini::app)]
async fn gemini_requests_fall_back_to_the_default_base_url(_app: Application) {
    let http = client::fake().with("generativelanguage.googleapis.com/*", text_response("Hello"));

    AssistantAgent.prompt("Hi").provider("gemini").await.unwrap();

    http.assert_sent(|request| request.url().contains("generativelanguage.googleapis.com"));
}

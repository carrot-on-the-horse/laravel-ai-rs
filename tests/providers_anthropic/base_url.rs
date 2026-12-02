//! Ported from tests/Feature/Providers/Anthropic/BaseUrlTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;

use crate::common::agents::AssistantAgent;
use crate::common::anthropic::{self, text_response};

fn proxy_app() -> Application {
    anthropic::app_with(|settings| {
        settings.insert("url".into(), "https://custom-proxy.example.com/v1".into());
    })
}

#[laravel::test(app = proxy_app)]
async fn anthropic_requests_use_the_configured_base_url(_app: Application) {
    let http = client::fake().with("custom-proxy.example.com/*", text_response("Hello"));

    AssistantAgent.prompt("Hi").provider("anthropic").await.unwrap();

    http.assert_sent(|request| request.url() == "https://custom-proxy.example.com/v1/messages");
}

#[laravel::test(app = anthropic::app)]
async fn anthropic_requests_fall_back_to_the_default_base_url(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    AssistantAgent.prompt("Hi").provider("anthropic").await.unwrap();

    http.assert_sent(|request| request.url() == "https://api.anthropic.com/v1/messages");
}

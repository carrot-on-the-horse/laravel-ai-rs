//! Ported from tests/Feature/Providers/OpenAi/BaseUrlTest.php.
//! File and store cases are ported with those gateways.

use laravel::http::Method;
use laravel::http::client::{self, HttpFake};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Promptable, agent};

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

#[laravel::test(app = openai::app)]
async fn openai_requests_fall_back_to_the_default_base_url(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello from OpenAI"));

    let response = agent().prompt("Hello").provider("openai").await.unwrap();

    assert_eq!(response.text, "Hello from OpenAI");
    http.assert_sent_count(1);
    assert_request_sent(&http, Method::POST, "https://api.openai.com/v1/responses");
}

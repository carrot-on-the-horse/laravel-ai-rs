//! Ported from tests/Feature/Providers/Mistral/BaseUrlTest.php.

use laravel::http::client::{self, HttpFake};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Audio, Promptable, agent};
use serde_json::json;

use crate::{app, app_with, text_response};

const CUSTOM_URL: &str = "http://localhost:1234/v1";

fn custom_app() -> Application {
    app_with(|settings| {
        settings.insert("url".into(), CUSTOM_URL.into());
    })
}

/// `mistralAssertRequestSent()`, after `Http::assertSentCount(1)`.
fn assert_request_sent(http: &HttpFake, method: &str, url: &str) {
    http.assert_sent_count(1);
    http.assert_sent(|request| request.method().as_str() == method && request.url() == url);
}

#[laravel::test(app = custom_app)]
async fn mistral_requests_use_the_configured_base_url(_app: Application) {
    let http = client::fake().with("*", text_response("Hello from custom"));

    let response = agent().prompt("Hello").provider("mistral").await.unwrap();

    assert_eq!(response.text, "Hello from custom");
    assert_request_sent(&http, "POST", &format!("{CUSTOM_URL}/chat/completions"));
}

#[laravel::test(app = app)]
async fn mistral_requests_fall_back_to_the_default_base_url(_app: Application) {
    let http = client::fake().with("*", text_response("Hello from Mistral"));

    let response = agent().prompt("Hello").provider("mistral").await.unwrap();

    assert_eq!(response.text, "Hello from Mistral");
    assert_request_sent(&http, "POST", "https://api.mistral.ai/v1/chat/completions");
}

#[laravel::test(app = custom_app)]
async fn mistral_audio_requests_use_the_configured_base_url(_app: Application) {
    let http = client::fake().with("*", client::response().json(json!({"audio_data": crate::base64("fake-audio-bytes")})));

    Audio::of("Hello").provider("mistral").generate().await.unwrap();

    assert_request_sent(&http, "POST", &format!("{CUSTOM_URL}/audio/speech"));
}

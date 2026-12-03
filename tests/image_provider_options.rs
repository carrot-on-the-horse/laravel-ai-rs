//! Ported from tests/Feature/ImageProviderOptionsTest.php.
//!
//! Skipped: "closure provider options survive queue serialization round-trip". A Rust closure
//! can't be serialized, so a queued generation keeps only flat provider options; closure
//! options are dropped when the job is queued.

mod common;

use std::sync::{Arc, Mutex};

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::Image;
use laravel_ai_rs::config::AiConfig;
use serde_json::{Value, json};

fn app() -> Application {
    common::configure()
        .with_config(|config, _| {
            config.section_mut::<AiConfig>().provider_mut("openai").insert("key".into(), "test-key".into());
        })
        .create()
}

fn image_response() -> FakeResponse {
    use base64::Engine;
    client::response().json(json!({"data": [{"b64_json": base64::engine::general_purpose::STANDARD.encode("fake-image")}]}))
}

fn bodies(http: &client::HttpFake) -> Vec<Value> {
    http.sent().iter().map(|r| r.json::<Value>().unwrap_or_default()).collect()
}

#[laravel::test(app = app)]
async fn flat_provider_options_are_sent_on_the_image_request(_app: Application) {
    let http = client::fake().with("*", image_response());

    Image::of("A red apple")
        .with_provider_options(json!({"background": "transparent"}))
        .provider("openai")
        .model("gpt-image-1")
        .generate()
        .await
        .unwrap();

    assert!(bodies(&http).iter().any(|body| body["background"] == "transparent"));
}

#[laravel::test(app = app)]
async fn provider_options_may_not_override_the_core_image_request_payload(_app: Application) {
    let http = client::fake().with("*", image_response());

    Image::of("A red apple")
        .with_provider_options(json!({"model": "hijacked", "prompt": "hijacked"}))
        .provider("openai")
        .model("gpt-image-1")
        .generate()
        .await
        .unwrap();

    assert!(bodies(&http).iter().any(|body| body["model"] == "gpt-image-1" && body["prompt"] == "A red apple"));
}

#[laravel::test(app = app)]
async fn closure_provider_options_receive_the_resolved_image_provider(_app: Application) {
    let http = client::fake().with("*", image_response());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let record = seen.clone();

    Image::of("A red apple")
        .with_provider_options_using(move |provider| {
            record.lock().unwrap().push(provider.driver().to_string());
            Some(json!({"background": "transparent"}))
        })
        .provider("openai")
        .model("gpt-image-1")
        .generate()
        .await
        .unwrap();

    assert_eq!(*seen.lock().unwrap(), ["openai"]);
    assert!(bodies(&http).iter().any(|body| body["background"] == "transparent"));
}

#[laravel::test(app = app)]
async fn flat_provider_options_are_recorded_on_the_queued_image_prompt_fake(_app: Application) {
    Image::fake(());

    Image::of("A red apple").with_provider_options(json!({"background": "transparent"})).provider("openai").queue().await.unwrap();

    Image::assert_queued(|prompt| Value::Object(prompt.provider_options.clone()) == json!({"background": "transparent"}));
}

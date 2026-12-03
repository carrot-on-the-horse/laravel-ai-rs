//! Ported from tests/Feature/AudioProviderOptionsTest.php.
//!
//! Skipped: "closure provider options survive queue serialization round-trip". A Rust closure
//! can't be serialized, so a queued generation keeps only flat provider options; closure
//! options are dropped when the job is queued.

mod common;

use std::sync::{Arc, Mutex};

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Audio;
use laravel_ai_rs::config::AiConfig;
use serde_json::{Value, json};

fn app() -> Application {
    common::configure()
        .with_config(|config, _| {
            config.section_mut::<AiConfig>().provider_mut("openai").insert("key".into(), "test-key".into());
        })
        .create()
}

fn bodies(http: &client::HttpFake) -> Vec<Value> {
    http.sent().iter().map(|r| r.json::<Value>().unwrap_or_default()).collect()
}

#[laravel::test(app = app)]
async fn provider_options_may_not_override_the_core_audio_request_payload(_app: Application) {
    let http = client::fake().with("*", client::response().body("fake-audio-bytes"));

    Audio::of("Hello world")
        .with_provider_options(json!({"model": "hijacked", "speed": 0.8}))
        .provider("openai")
        .model("gpt-4o-mini-tts")
        .generate()
        .await
        .unwrap();

    assert!(bodies(&http).iter().any(|body| body["model"] == "gpt-4o-mini-tts" && body["speed"] == 0.8));
}

#[laravel::test(app = app)]
async fn closure_provider_options_receive_the_resolved_audio_provider(_app: Application) {
    let http = client::fake().with("*", client::response().body("fake-audio-bytes"));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let record = seen.clone();

    Audio::of("Hello world")
        .with_provider_options_using(move |provider| {
            record.lock().unwrap().push(provider.driver().to_string());
            Some(json!({"speed": 0.8}))
        })
        .provider("openai")
        .model("gpt-4o-mini-tts")
        .generate()
        .await
        .unwrap();

    assert_eq!(*seen.lock().unwrap(), ["openai"]);
    assert!(bodies(&http).iter().any(|body| body["speed"] == 0.8));
}

#[laravel::test(app = app)]
async fn falsy_provider_options_are_not_dropped_from_the_audio_request(_app: Application) {
    let http = client::fake().with("*", client::response().body("fake-audio-bytes"));

    Audio::of("Hello world")
        .with_provider_options(json!({"stream": false}))
        .provider("openai")
        .model("gpt-4o-mini-tts")
        .generate()
        .await
        .unwrap();

    assert!(bodies(&http).iter().any(|body| body.get("stream") == Some(&json!(false))));
}

#[laravel::test(app = app)]
async fn flat_provider_options_are_recorded_on_the_queued_audio_prompt_fake(_app: Application) {
    Audio::fake(());

    Audio::of("Hello world").with_provider_options(json!({"speed": 0.8})).provider("openai").queue().await.unwrap();

    Audio::assert_queued(|prompt| Value::Object(prompt.provider_options.clone()) == json!({"speed": 0.8}));
}

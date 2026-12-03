//! Ported from tests/Feature/TranscriptionProviderOptionsTest.php.
//!
//! Skipped: "closure provider options survive queue serialization round-trip". A Rust closure
//! can't be serialized, so a queued generation keeps only flat provider options; closure
//! options are dropped when the job is queued.

mod common;

use std::sync::{Arc, Mutex};

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::Transcription;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::transcription::PendingTranscriptionGeneration;
use serde_json::json;

fn app() -> Application {
    common::configure()
        .with_config(|config, _| {
            let ai = config.section_mut::<AiConfig>();
            ai.provider_mut("openai").insert("key".into(), "test-key".into());
            ai.provider_mut("mistral").insert("key".into(), "test-key".into());
        })
        .create()
}

fn openai_response() -> FakeResponse {
    client::response().json(json!({"text": "Hello", "usage": {"input_tokens": 1, "total_tokens": 2}}))
}

fn audio() -> PendingTranscriptionGeneration {
    use base64::Engine;
    Transcription::from_base64(base64::engine::general_purpose::STANDARD.encode("fake-audio"), Some("audio/mp3"))
}

#[laravel::test(app = app)]
async fn flat_provider_options_are_sent_on_the_transcription_request(_app: Application) {
    let http = client::fake().with("*", openai_response());

    audio()
        .with_provider_options(json!({"prompt": "Laravel Forge and Vapor"}))
        .provider("openai")
        .model("gpt-4o-transcribe")
        .generate()
        .await
        .unwrap();

    assert!(http.sent().iter().any(|request| request.data()["prompt"] == "Laravel Forge and Vapor"));
}

#[laravel::test(app = app)]
async fn closure_resolver_receives_the_resolved_provider_and_applies_per_provider_options(_app: Application) {
    let http = client::fake()
        .with("api.openai.com/*", openai_response())
        .with("api.mistral.ai/*", client::response().json(json!({"text": "Hello", "usage": {"prompt_tokens": 1, "completion_tokens": 1}})));
    let seen = Arc::new(Mutex::new(Vec::new()));
    let record = seen.clone();

    audio()
        .with_provider_options_using(move |provider| {
            record.lock().unwrap().push(provider.driver().to_string());
            Some(if provider.driver() == "openai" { json!({"prompt": "OpenAI hint"}) } else { json!({"context_bias": "Mistral,hint"}) })
        })
        .provider("openai")
        .model("gpt-4o-transcribe")
        .generate()
        .await
        .unwrap();

    assert_eq!(*seen.lock().unwrap(), ["openai"]);
    assert!(http.sent().iter().any(|request| request.data()["prompt"] == "OpenAI hint"));
}

#[laravel::test(app = app)]
async fn closure_resolver_returning_null_is_treated_as_no_options(_app: Application) {
    let http = client::fake().with("api.openai.com/*", openai_response());

    audio().with_provider_options_using(|_| None).provider("openai").model("gpt-4o-transcribe").generate().await.unwrap();

    assert!(http.sent().iter().all(|request| request.data().get("prompt").is_none()));
}

#[laravel::test(app = app)]
async fn closure_provider_options_are_not_recorded_on_the_queued_prompt_fake(_app: Application) {
    Transcription::fake(());

    Transcription::from_path("/path/to/audio.mp3")
        .with_provider_options_using(|_| Some(json!({"prompt": "hint"})))
        .provider("openai")
        .queue()
        .await
        .unwrap();

    Transcription::assert_queued(|prompt| prompt.provider_options.is_empty());
}

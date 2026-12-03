//! Ported from tests/Feature/Providers/OpenRouter/AudioTest.php.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::audio::PendingAudioGeneration;
use laravel_ai_rs::{Audio, Error};
use serde_json::{Value, json};

use crate::helpers::{self, HOST, body};

const MODEL: &str = "openai/gpt-4o-mini-tts-2025-12-15";

/// `fakeOpenRouterAudioResponse()`.
fn audio_response() -> FakeResponse {
    client::response().header("Content-Type", "audio/mpeg").body("fake-audio-bytes")
}

async fn sent(pending: PendingAudioGeneration) -> Request {
    let http = client::fake().with("*", audio_response());
    pending.provider("openrouter").generate().await.unwrap();
    http.sent().remove(0)
}

async fn audio_error(response: Value, status: u16) -> Error {
    let _http = client::fake().with(HOST, client::response().status(status).json(response));
    Audio::of("Hello").provider("openrouter").model(MODEL).generate().await.unwrap_err()
}

fn attribution_app() -> Application {
    helpers::app_with(|settings| {
        settings.insert("http_referer".into(), "https://example.test".into());
        settings.insert("x_title".into(), "Example App".into());
    })
}

#[laravel::test(app = helpers::app)]
async fn audio_request_includes_model_input_voice_response_format_and_speed(_app: Application) {
    let request = sent(Audio::of("Hello world").model(MODEL)).await;

    let data = body(&request);
    assert_eq!(data["model"], MODEL);
    assert_eq!(data["input"], "Hello world");
    assert_eq!(data["voice"], "alloy");
    assert_eq!(data["response_format"], "mp3");
    assert_eq!(data["speed"], 1.0);
    assert_eq!(request.url(), "https://openrouter.ai/api/v1/audio/speech");
}

#[laravel::test(app = helpers::app)]
async fn audio_request_resolves_default_female_voice_to_alloy(_app: Application) {
    assert_eq!(body(&sent(Audio::of("Hello").female().model(MODEL)).await)["voice"], "alloy");
}

#[laravel::test(app = helpers::app)]
async fn audio_request_resolves_default_male_voice_to_ash(_app: Application) {
    assert_eq!(body(&sent(Audio::of("Hello").male().model(MODEL)).await)["voice"], "ash");
}

#[laravel::test(app = helpers::app)]
async fn audio_request_passes_custom_voice_id_through_unchanged(_app: Application) {
    assert_eq!(body(&sent(Audio::of("Hello").voice("shimmer").model(MODEL)).await)["voice"], "shimmer");
}

#[laravel::test(app = helpers::app)]
async fn audio_request_includes_instructions_when_provided(_app: Application) {
    assert_eq!(body(&sent(Audio::of("Hello").instructions("Speak slowly").model(MODEL)).await)["instructions"], "Speak slowly");
}

#[laravel::test(app = helpers::app)]
async fn audio_request_omits_instructions_when_not_provided(_app: Application) {
    assert!(body(&sent(Audio::of("Hello").model(MODEL)).await).get("instructions").is_none());
}

#[laravel::test(app = helpers::app)]
async fn audio_uses_default_model_when_none_specified(_app: Application) {
    assert_eq!(body(&sent(Audio::of("Hello")).await)["model"], "google/gemini-3.8-flash-lite-tts");
}

#[laravel::test(app = helpers::app)]
async fn audio_request_to_gemini_tts_model_uses_pcm_response_format_and_pcm_mime(_app: Application) {
    let http = client::fake().with("*", audio_response());

    let response = Audio::of("Hello").provider("openrouter").generate().await.unwrap();

    assert_eq!(body(&http.sent()[0])["response_format"], "pcm");
    assert_eq!(response.mime_type(), Some("audio/pcm"));
}

#[laravel::test(app = helpers::app)]
async fn audio_request_to_gemini_tts_model_resolves_default_female_voice_to_kore(_app: Application) {
    assert_eq!(body(&sent(Audio::of("Hello").female()).await)["voice"], "Kore");
}

#[laravel::test(app = helpers::app)]
async fn audio_request_to_gemini_tts_model_resolves_default_male_voice_to_puck(_app: Application) {
    assert_eq!(body(&sent(Audio::of("Hello").male()).await)["voice"], "Puck");
}

#[laravel::test(app = helpers::app)]
async fn audio_response_is_base64_encoded_with_audio_mpeg_mime_type(_app: Application) {
    let _http = client::fake().with("*", audio_response());

    let response = Audio::of("Hello").provider("openrouter").model(MODEL).generate().await.unwrap();

    assert_eq!(response.audio, STANDARD.encode("fake-audio-bytes"));
    assert_eq!(response.mime_type(), Some("audio/mpeg"));
    assert_eq!(response.meta.provider.as_deref(), Some("openrouter"));
    assert_eq!(response.meta.model.as_deref(), Some(MODEL));
}

#[laravel::test(app = helpers::app)]
async fn audio_request_sends_bearer_token(_app: Application) {
    let request = sent(Audio::of("Hello").model(MODEL)).await;

    assert_eq!(request.header("Authorization"), Some("Bearer test-key"));
}

#[laravel::test(app = attribution_app)]
async fn audio_request_sends_openrouter_attribution_headers_when_configured(_app: Application) {
    let request = sent(Audio::of("Hello").model(MODEL)).await;

    assert_eq!(request.header("HTTP-Referer"), Some("https://example.test"));
    assert_eq!(request.header("X-OpenRouter-Title"), Some("Example App"));
}

#[laravel::test(app = helpers::app)]
async fn audio_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = audio_error(json!({"error": {"message": "Rate limit exceeded", "code": 429}}), 429).await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn audio_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = audio_error(json!({"error": {"message": "Service overloaded", "code": 503}}), 503).await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn audio_http_error_response_throws_request_exception(_app: Application) {
    let error = audio_error(json!({"error": {"message": "Bad request", "code": 400}}), 400).await;

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

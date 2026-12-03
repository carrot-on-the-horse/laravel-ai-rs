//! Ported from tests/Feature/Providers/Mistral/AudioTest.php.
//!
//! Not ported: "audio gateway is shared with the other Mistral gateways" compares PHP gateway
//! instances; Rust gateways are stateless unit values built by the driver table.

use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::audio::PendingAudioGeneration;
use laravel_ai_rs::{Audio, Error};
use serde_json::json;

use crate::{app, base64, body};

const MODEL: &str = "voxtral-mini-tts-3-0";

fn audio_response(audio: Option<&str>) -> FakeResponse {
    client::response().json(json!({"audio_data": audio.map_or_else(|| base64("fake-audio-bytes"), str::to_string)}))
}

async fn sent(pending: PendingAudioGeneration) -> Request {
    let http = client::fake().with("*", audio_response(None));
    pending.provider("mistral").generate().await.unwrap();
    http.sent().remove(0)
}

async fn audio_error(pattern: &str, status: u16) -> Error {
    let _http = client::fake().with(pattern, client::response().json(json!({"message": "error"})).status(status));
    Audio::of("Hello").provider("mistral").model(MODEL).generate().await.unwrap_err()
}

#[laravel::test(app = app)]
async fn audio_request_includes_model_input_voice_id_and_resolves_default_female_voice(_app: Application) {
    let request = sent(Audio::of("Hello world").model(MODEL)).await;

    let data = body(&request);
    assert_eq!(request.url(), "https://api.mistral.ai/v1/audio/speech");
    assert_eq!(data["model"], MODEL);
    assert_eq!(data["input"], "Hello world");
    assert_eq!(data["voice_id"], "gb_jane_neutral");
    assert_eq!(data["response_format"], "mp3");
}

#[laravel::test(app = app)]
async fn audio_request_resolves_default_male_voice_alias(_app: Application) {
    let request = sent(Audio::of("Hello").male().model(MODEL)).await;

    assert_eq!(body(&request)["voice_id"], "en_paul_neutral");
}

#[laravel::test(app = app)]
async fn audio_request_passes_custom_voice_id_through_unchanged(_app: Application) {
    let request = sent(Audio::of("Hello").voice("my-custom-voice-id").model(MODEL)).await;

    assert_eq!(body(&request)["voice_id"], "my-custom-voice-id");
}

#[laravel::test(app = app)]
async fn audio_request_omits_instructions_since_the_mistral_api_does_not_accept_them(_app: Application) {
    let request = sent(Audio::of("Hello").instructions("Speak warmly").model(MODEL)).await;

    assert!(!String::from_utf8_lossy(request.body()).contains("Speak warmly"));
    assert!(body(&request).get("instructions").is_none());
}

#[laravel::test(app = app)]
async fn audio_request_sends_bearer_token(_app: Application) {
    let request = sent(Audio::of("Hello").model(MODEL)).await;

    assert!(request.has_header("Authorization", "Bearer test-key"));
}

#[laravel::test(app = app)]
async fn audio_response_passes_base64_audio_data_through_with_audio_mpeg_mime_type(_app: Application) {
    let _http = client::fake().with("*", audio_response(Some(&base64("raw-audio-bytes"))));

    let response = Audio::of("Hello").provider("mistral").model(MODEL).generate().await.unwrap();

    assert_eq!(response.audio, base64("raw-audio-bytes"));
    assert_eq!(response.mime_type(), Some("audio/mpeg"));
    assert_eq!(response.meta.provider.as_deref(), Some("mistral"));
    assert_eq!(response.meta.model.as_deref(), Some(MODEL));
}

#[laravel::test(app = app)]
async fn audio_uses_default_model_when_none_specified(_app: Application) {
    let request = sent(Audio::of("Hello")).await;

    assert_eq!(body(&request)["model"], MODEL);
}

#[laravel::test(app = app)]
async fn audio_throws_when_the_response_contains_no_audio_data(_app: Application) {
    let _http = client::fake().with("*", client::response().json(json!({"audio_data": null})));

    let error = Audio::of("Hello").provider("mistral").model(MODEL).generate().await.unwrap_err();

    assert!(matches!(&error, Error::Runtime(message) if message == "No audio data received from Mistral API."), "{error:?}");
}

#[laravel::test(app = app)]
async fn audio_throws_when_the_api_returns_an_error(_app: Application) {
    let error = audio_error("*", 401).await;

    // PHP's InvalidApiKeyException is a RequestException.
    assert!(matches!(error, Error::Request(_) | Error::InvalidApiKey { .. }), "{error:?}");
}

#[laravel::test(app = app)]
async fn audio_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = audio_error("api.mistral.ai/*", 429).await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn audio_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = audio_error("api.mistral.ai/*", 503).await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

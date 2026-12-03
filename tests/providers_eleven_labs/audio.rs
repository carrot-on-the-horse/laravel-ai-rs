//! Ported from tests/Feature/Providers/ElevenLabs/AudioTest.php.

use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::audio::PendingAudioGeneration;
use laravel_ai_rs::{Audio, Error};
use serde_json::{Value, json};

use crate::{app, base64};

const MODEL: &str = "eleven_multilingual_v2";

fn audio_response() -> FakeResponse {
    client::response().body("fake-audio-bytes")
}

async fn sent(pending: PendingAudioGeneration) -> Request {
    let http = client::fake().with("*", audio_response());
    pending.provider("eleven").generate().await.unwrap();
    http.sent().remove(0)
}

fn body(request: &Request) -> Value {
    request.json().unwrap_or_default()
}

/// The query string's pairs, decoded.
fn query(request: &Request) -> Vec<(String, String)> {
    url::Url::parse(request.url()).unwrap().query_pairs().map(|(k, v)| (k.into_owned(), v.into_owned())).collect()
}

async fn audio_error(pattern: &str, status: u16, detail: &str) -> Error {
    let _http = client::fake().with(pattern, client::response().json(json!({"detail": detail})).status(status));
    Audio::of("Hello").provider("eleven").model(MODEL).generate().await.unwrap_err()
}

#[laravel::test(app = app)]
async fn audio_request_includes_model_id_text_and_resolves_default_female_voice(_app: Application) {
    let request = sent(Audio::of("Hello world").model(MODEL)).await;

    let data = body(&request);
    assert_eq!(data["model_id"], MODEL);
    assert_eq!(data["text"], "Hello world");
    assert_eq!(request.url(), "https://api.elevenlabs.io/v1/text-to-speech/XrExE9yKIg1WjnnlVkGX");
}

#[laravel::test(app = app)]
async fn audio_request_resolves_default_male_voice_alias(_app: Application) {
    let request = sent(Audio::of("Hello").male().model(MODEL)).await;

    assert_eq!(request.url(), "https://api.elevenlabs.io/v1/text-to-speech/onwK4e9ZLuTAKqWW03F9");
}

#[laravel::test(app = app)]
async fn audio_request_passes_custom_voice_id_through_unchanged(_app: Application) {
    let request = sent(Audio::of("Hello").voice("my-custom-voice-id").model(MODEL)).await;

    assert_eq!(request.url(), "https://api.elevenlabs.io/v1/text-to-speech/my-custom-voice-id");
}

#[laravel::test(app = app)]
async fn audio_request_sends_xi_api_key_header(_app: Application) {
    let request = sent(Audio::of("Hello").model(MODEL)).await;

    assert!(request.has_header("xi-api-key", "test-key"));
}

#[laravel::test(app = app)]
async fn audio_response_is_base64_encoded_with_audio_mpeg_mime_type(_app: Application) {
    let _http = client::fake().with("*", client::response().body("raw-audio-bytes"));

    let response = Audio::of("Hello").provider("eleven").model(MODEL).generate().await.unwrap();

    assert_eq!(response.audio, base64("raw-audio-bytes"));
    assert_eq!(response.mime_type(), Some("audio/mpeg"));
    assert_eq!(response.meta.provider.as_deref(), Some("eleven"));
    assert_eq!(response.meta.model.as_deref(), Some(MODEL));
}

#[laravel::test(app = app)]
async fn audio_uses_default_model_when_none_specified(_app: Application) {
    let request = sent(Audio::of("Hello")).await;

    assert_eq!(body(&request)["model_id"], MODEL);
}

#[laravel::test(app = app)]
async fn audio_sends_query_string_provider_options_as_query_parameters_instead_of_in_the_body(_app: Application) {
    for (enable_logging, expected) in [(false, "false"), (true, "true")] {
        let request = sent(
            Audio::of("Hello")
                .with_provider_options(json!({"output_format": "wav_44100", "enable_logging": enable_logging, "optimize_streaming_latency": 0}))
                .model(MODEL),
        )
        .await;

        assert!(request.url().starts_with("https://api.elevenlabs.io/v1/text-to-speech/XrExE9yKIg1WjnnlVkGX?"), "{}", request.url());
        let pairs: Vec<(String, String)> = [("output_format", "wav_44100"), ("enable_logging", expected), ("optimize_streaming_latency", "0")]
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        assert_eq!(query(&request), pairs);
        let data = body(&request);
        for key in ["output_format", "enable_logging", "optimize_streaming_latency"] {
            assert!(data.get(key).is_none(), "{key} was sent in the body");
        }
    }
}

#[laravel::test(app = app)]
async fn audio_keeps_body_provider_options_in_the_request_body(_app: Application) {
    let request = sent(
        Audio::of("Hello")
            .with_provider_options(json!({
                "output_format": "mp3_44100_192",
                "seed": 42,
                "voice_settings": {"stability": 0.5},
                "model_id": "hijacked",
            }))
            .model(MODEL),
    )
    .await;

    let data = body(&request);
    assert_eq!(data["seed"], 42);
    assert_eq!(data["voice_settings"], json!({"stability": 0.5}));
    assert_eq!(data["model_id"], MODEL);
    assert_eq!(data["text"], "Hello");
}

#[laravel::test(app = app)]
async fn audio_response_mime_type_follows_the_returned_content_type(_app: Application) {
    let _http = client::fake().with("*", client::response().body("fake-audio-bytes").header("Content-Type", "audio/wav"));

    let response =
        Audio::of("Hello").with_provider_options(json!({"output_format": "wav_44100"})).provider("eleven").model(MODEL).generate().await.unwrap();

    assert_eq!(response.mime_type(), Some("audio/wav"));
}

#[laravel::test(app = app)]
async fn audio_throws_when_the_api_returns_an_error(_app: Application) {
    let error = audio_error("*", 401, "unauthorized").await;

    // PHP's InvalidApiKeyException is a RequestException.
    assert!(matches!(error, Error::Request(_) | Error::InvalidApiKey { .. }), "{error:?}");
}

#[laravel::test(app = app)]
async fn audio_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = audio_error("api.elevenlabs.io/*", 429, "rate limit exceeded").await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn audio_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = audio_error("api.elevenlabs.io/*", 503, "service unavailable").await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

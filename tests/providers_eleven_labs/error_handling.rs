//! Ported from tests/Feature/Providers/ElevenLabs/ErrorHandlingTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::transcription::Transcription;
use laravel_ai_rs::{Audio, Error};
use serde_json::json;

use crate::{app, base64};

fn fake(status: u16, detail: &str) -> client::HttpFake {
    client::fake().with("api.elevenlabs.io/*", client::response().json(json!({"detail": detail})).status(status))
}

async fn audio_error(status: u16, detail: &str) -> Error {
    let _http = fake(status, detail);
    Audio::of("Hello world").provider("eleven").model("eleven_multilingual_v2").generate().await.unwrap_err()
}

async fn transcription_error(status: u16, detail: &str) -> Error {
    let _http = fake(status, detail);
    Transcription::from_base64(base64("fake-audio"), Some("audio/mp3")).provider("eleven").generate().await.unwrap_err()
}

#[laravel::test(app = app)]
async fn audio_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = audio_error(429, "Rate limit exceeded").await;
    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn audio_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = audio_error(503, "Service overloaded").await;
    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn audio_http_error_response_throws_request_exception(_app: Application) {
    let error = audio_error(401, "Unauthorized").await;
    // PHP's InvalidApiKeyException is a RequestException.
    assert!(matches!(error, Error::Request(_) | Error::InvalidApiKey { .. }), "{error:?}");
}

#[laravel::test(app = app)]
async fn transcription_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = transcription_error(429, "Rate limit exceeded").await;
    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn transcription_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = transcription_error(503, "Service overloaded").await;
    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn transcription_http_error_response_throws_request_exception(_app: Application) {
    let error = transcription_error(401, "Unauthorized").await;
    assert!(matches!(error, Error::Request(_) | Error::InvalidApiKey { .. }), "{error:?}");
}

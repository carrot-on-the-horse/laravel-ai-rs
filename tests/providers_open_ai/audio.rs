//! Ported from tests/Feature/Providers/OpenAi/AudioTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::audio::{Audio, AudioResponse, PendingAudioGeneration};
use laravel_ai_rs::Error;
use serde_json::{Value, json};

use crate::common::openai::{self, body};

fn audio_response() -> FakeResponse {
    client::response().body("fake-audio-bytes")
}

async fn generate(pending: PendingAudioGeneration) -> Result<AudioResponse, Error> {
    pending.provider("openai").model("gpt-4o-mini-tts").generate().await
}

async fn sent_body(pending: PendingAudioGeneration) -> Value {
    let http = client::fake().with("*", audio_response());
    generate(pending).await.unwrap();
    body(&http.sent()[0])
}

#[laravel::test(app = openai::app)]
async fn audio_request_includes_model_input_voice_response_format_and_speed(_app: Application) {
    let http = client::fake().with("*", audio_response());

    generate(Audio::of("Hello world")).await.unwrap();

    let sent = http.sent();
    let data = body(&sent[0]);
    assert_eq!(data["model"], "gpt-4o-mini-tts");
    assert_eq!(data["input"], "Hello world");
    assert_eq!(data["voice"], "alloy");
    assert_eq!(data["response_format"], "mp3");
    assert_eq!(data["speed"], 1.0);
    assert_eq!(sent[0].url(), "https://api.openai.com/v1/audio/speech");
}

#[laravel::test(app = openai::app)]
async fn audio_request_resolves_default_female_voice_to_alloy(_app: Application) {
    assert_eq!(sent_body(Audio::of("Hello").female()).await["voice"], "alloy");
}

#[laravel::test(app = openai::app)]
async fn audio_request_resolves_default_male_voice_to_ash(_app: Application) {
    assert_eq!(sent_body(Audio::of("Hello").male()).await["voice"], "ash");
}

#[laravel::test(app = openai::app)]
async fn audio_request_passes_built_in_voices_through_unchanged(_app: Application) {
    assert_eq!(sent_body(Audio::of("Hello").voice("nova")).await["voice"], "nova");
}

#[laravel::test(app = openai::app)]
async fn audio_request_sends_voice_ids_as_an_object(_app: Application) {
    assert_eq!(sent_body(Audio::of("Hello").voice("voice_1234")).await["voice"], json!({"id": "voice_1234"}));
}

#[laravel::test(app = openai::app)]
async fn audio_request_includes_instructions_when_provided(_app: Application) {
    assert_eq!(sent_body(Audio::of("Hello").instructions("Speak slowly")).await["instructions"], "Speak slowly");
}

#[laravel::test(app = openai::app)]
async fn audio_response_is_base64_encoded_with_audio_mpeg_mime_type(_app: Application) {
    let _http = client::fake().with("*", audio_response());

    let response = generate(Audio::of("Hello")).await.unwrap();

    use base64::Engine;
    assert_eq!(response.audio, base64::engine::general_purpose::STANDARD.encode("fake-audio-bytes"));
    assert_eq!(response.mime_type(), Some("audio/mpeg"));
    assert_eq!(response.meta.provider.as_deref(), Some("openai"));
    assert_eq!(response.meta.model.as_deref(), Some("gpt-4o-mini-tts"));
}

#[laravel::test(app = openai::app)]
async fn audio_uses_default_model_when_none_specified(_app: Application) {
    let http = client::fake().with("*", audio_response());

    Audio::of("Hello").provider("openai").generate().await.unwrap();

    assert_eq!(body(&http.sent()[0])["model"], "gpt-4o-mini-tts");
}

async fn generate_with_error(kind: &str, message: &str, status: u16) -> Error {
    let _http = client::fake().with("api.openai.com/*", client::response().status(status).json(json!({"error": {"type": kind, "message": message}})));
    generate(Audio::of("Hello")).await.unwrap_err()
}

#[laravel::test(app = openai::app)]
async fn audio_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = generate_with_error("rate_limit_error", "Rate limit exceeded", 429).await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = openai::app)]
async fn audio_http_error_response_throws_request_exception(_app: Application) {
    let error = generate_with_error("invalid_request_error", "Bad request", 400).await;

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

#[laravel::test(app = openai::app)]
async fn audio_request_sends_bearer_token(_app: Application) {
    let http = client::fake().with("*", audio_response());

    generate(Audio::of("Hello")).await.unwrap();

    assert_eq!(http.sent()[0].header("Authorization"), Some("Bearer test-key"));
}

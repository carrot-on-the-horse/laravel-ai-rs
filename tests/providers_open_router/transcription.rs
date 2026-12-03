//! Ported from tests/Feature/Providers/OpenRouter/TranscriptionTest.php.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::transcription::PendingTranscriptionGeneration;
use laravel_ai_rs::{Error, Transcription};
use serde_json::{Value, json};

use crate::helpers::{self, HOST, body};

/// `fakeOpenRouterTranscriptionResponse()`.
fn transcription_response(text: &str) -> FakeResponse {
    client::response().json(json!({
        "text": text,
        "usage": {"seconds": 1.5, "total_tokens": 30, "input_tokens": 20, "output_tokens": 10, "cost": 0.000100},
    }))
}

fn audio(mime: &str) -> PendingTranscriptionGeneration {
    Transcription::from_base64(STANDARD.encode("fake-audio"), Some(mime))
}

async fn sent(pending: PendingTranscriptionGeneration) -> Request {
    let http = client::fake().with("*", transcription_response("Hello, world!"));
    pending.provider("openrouter").generate().await.unwrap();
    http.sent().remove(0)
}

async fn transcription_error(response: Value, status: u16) -> Error {
    let _http = client::fake().with(HOST, client::response().status(status).json(response));
    audio("audio/mp3").provider("openrouter").model("openai/whisper-1").generate().await.unwrap_err()
}

#[laravel::test(app = helpers::app)]
async fn transcription_request_posts_to_correct_endpoint_as_json(_app: Application) {
    let request = sent(audio("audio/mp3")).await;

    assert_eq!(request.url(), "https://openrouter.ai/api/v1/audio/transcriptions");
    assert!(request.header("Content-Type").unwrap_or_default().contains("application/json"));
}

#[laravel::test(app = helpers::app)]
async fn transcription_request_sends_audio_as_base64_with_format_from_mime_type(_app: Application) {
    let body = body(&sent(audio("audio/mp3")).await);

    assert_eq!(body["input_audio"]["data"], STANDARD.encode("fake-audio"));
    assert_eq!(body["input_audio"]["format"], "mp3");
}

#[laravel::test(app = helpers::app)]
async fn transcription_diarize_throws_logic_exception_without_sending_request(_app: Application) {
    let http = client::fake().with("*", transcription_response("Hello, world!"));

    let error = audio("audio/mp3").diarize().provider("openrouter").generate().await.unwrap_err();

    assert!(
        matches!(&error, Error::Logic(message) if message == "OpenRouter does not support diarized transcription. Use the ElevenLabs, Mistral, or Gemini provider for diarization."),
        "{error:?}"
    );
    assert!(http.sent().is_empty());
}

#[laravel::test(app = helpers::app)]
async fn transcription_maps_audio_mime_types_to_openrouter_format_values(_app: Application) {
    for (mime, expected) in [
        ("audio/mpeg", "mp3"),
        ("audio/mp3", "mp3"),
        ("audio/wav", "wav"),
        ("audio/x-wav", "wav"),
        ("audio/m4a", "m4a"),
        ("audio/mp4", "m4a"),
        ("audio/x-m4a", "m4a"),
        ("audio/ogg", "ogg"),
        ("audio/ogg; codecs=opus", "ogg"),
        ("audio/flac", "flac"),
        ("audio/aiff", "aiff"),
        ("audio/x-flac", "flac"),
        ("audio/webm", "webm"),
        ("audio/aac", "aac"),
    ] {
        assert_eq!(body(&sent(audio(mime)).await)["input_audio"]["format"], expected, "{mime}");
    }
}

#[laravel::test(app = helpers::app)]
async fn transcription_wraps_raw_pcm_audio_in_a_wav_header_and_sends_as_wav_format(_app: Application) {
    let pcm = [1u8, 0].repeat(1000);

    let body = body(&sent(Transcription::from_base64(STANDARD.encode(&pcm), Some("audio/pcm"))).await);

    let sent = STANDARD.decode(body["input_audio"]["data"].as_str().unwrap()).unwrap();
    assert_eq!(body["input_audio"]["format"], "wav");
    assert!(sent.starts_with(b"RIFF"));
    assert_eq!(&sent[8..12], b"WAVE");
    assert!(sent.ends_with(&pcm));
}

#[laravel::test(app = helpers::app)]
async fn transcription_throws_invalid_argument_exception_for_unsupported_mime_type(_app: Application) {
    let http = client::fake();

    let error = audio("audio/midi").provider("openrouter").generate().await.unwrap_err();

    assert!(matches!(&error, Error::InvalidArgument(message) if message.contains("Unsupported audio MIME type [audio/midi]")), "{error:?}");
    assert!(http.sent().is_empty());
}

#[laravel::test(app = helpers::app)]
async fn transcription_request_includes_language_when_specified(_app: Application) {
    assert_eq!(body(&sent(audio("audio/mp3").language("fr")).await)["language"], "fr");
}

#[laravel::test(app = helpers::app)]
async fn transcription_request_omits_language_when_not_specified(_app: Application) {
    assert!(body(&sent(audio("audio/mp3")).await).get("language").is_none());
}

#[laravel::test(app = helpers::app)]
async fn transcription_uses_default_model_when_none_specified(_app: Application) {
    assert_eq!(body(&sent(audio("audio/mp3")).await)["model"], "openai/gpt-transcribe");
}

#[laravel::test(app = helpers::app)]
async fn transcription_response_text_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", transcription_response("Hello, world!"));

    let response = audio("audio/mp3").provider("openrouter").generate().await.unwrap();

    assert_eq!(response.text, "Hello, world!");
    assert!(response.segments.is_empty());
    assert_eq!(response.meta.provider.as_deref(), Some("openrouter"));
    assert_eq!(response.meta.model.as_deref(), Some("openai/gpt-transcribe"));
}

#[laravel::test(app = helpers::app)]
async fn the_raw_transcription_response_exposes_provider_specific_usage(_app: Application) {
    let _http = client::fake().with("*", transcription_response("Hello, world!"));

    let response = audio("audio/mp3").provider("openrouter").generate().await.unwrap();

    assert_eq!(response.raw.as_ref().unwrap().json()["usage"]["cost"], 0.0001);
}

#[laravel::test(app = helpers::app)]
async fn transcription_usage_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "text": "Hello",
            "usage": {"seconds": 2.0, "total_tokens": 150, "input_tokens": 100, "output_tokens": 50, "cost": 0.0005},
        })),
    );

    let response = audio("audio/mp3").provider("openrouter").generate().await.unwrap();

    assert_eq!(response.usage.input_tokens, 100);
    assert_eq!(response.usage.output_tokens, 50);
}

#[laravel::test(app = helpers::app)]
async fn transcription_request_sends_bearer_token(_app: Application) {
    assert_eq!(sent(audio("audio/mp3")).await.header("Authorization"), Some("Bearer test-key"));
}

#[laravel::test(app = helpers::app)]
async fn transcription_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = transcription_error(json!({"error": {"message": "Rate limit exceeded", "code": 429}}), 429).await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn transcription_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = transcription_error(json!({"error": {"message": "Service overloaded", "code": 503}}), 503).await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn transcription_http_error_response_throws_request_exception(_app: Application) {
    let error = transcription_error(json!({"error": {"message": "Invalid audio format", "code": 400}}), 400).await;

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn transcription_reports_the_audio_duration_returned_in_usage(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({"text": "Hello, world!", "usage": {"seconds": 9.2, "input_tokens": 83, "output_tokens": 30}})),
    );

    let response = audio("audio/mp3").provider("openrouter").model("openai/whisper-1").generate().await.unwrap();

    assert_eq!(response.usage.audio_seconds, Some(9.2));
    assert_eq!(response.usage.input_tokens, 83);
}

#[laravel::test(app = helpers::app)]
async fn transcription_leaves_the_audio_duration_null_when_not_returned(_app: Application) {
    let _http = client::fake().with("*", client::response().json(json!({"text": "Hello, world!"})));

    let response = audio("audio/mp3").provider("openrouter").model("openai/whisper-1").generate().await.unwrap();

    assert_eq!(response.usage.audio_seconds, None);
}

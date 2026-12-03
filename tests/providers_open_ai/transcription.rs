//! Ported from tests/Feature/Providers/OpenAi/TranscriptionTest.php.
//!
//! PHP inspects the raw multipart body. The Rust fake exposes a multipart form's fields as a
//! map, so a field sent twice (`languages[]`) shows its last value there.

use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::transcription::{PendingTranscriptionGeneration, Transcription, TranscriptionResponse};
use laravel_ai_rs::Error;
use serde_json::{Value, json};

use crate::common::openai;

fn base64(bytes: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// `fakeOpenAiTranscriptionResponse()`.
fn transcription_response(text: &str) -> FakeResponse {
    client::response().json(json!({"text": text, "usage": {"input_tokens": 10, "total_tokens": 15}}))
}

fn audio() -> PendingTranscriptionGeneration {
    Transcription::from_base64(base64("fake-audio"), Some("audio/mp3"))
}

async fn transcribe(pending: PendingTranscriptionGeneration) -> Result<TranscriptionResponse, Error> {
    pending.provider("openai").generate().await
}

async fn sent(pending: PendingTranscriptionGeneration) -> Request {
    let http = client::fake().with("*", transcription_response("Hello, world!"));
    transcribe(pending).await.unwrap();
    http.sent().remove(0)
}

async fn with_response(data: Value, pending: PendingTranscriptionGeneration) -> TranscriptionResponse {
    let _http = client::fake().with("*", client::response().json(data));
    transcribe(pending).await.unwrap()
}

#[laravel::test(app = openai::app)]
async fn transcription_sends_prompt_from_provider_options(_app: Application) {
    let request = sent(audio().with_provider_options(json!({"prompt": "Laravel Forge and Vapor"})).model("gpt-4o-transcribe")).await;

    assert_eq!(request.url(), "https://api.openai.com/v1/audio/transcriptions");
    assert_eq!(request.data()["prompt"], "Laravel Forge and Vapor");
}

#[laravel::test(app = openai::app)]
async fn transcription_throws_when_prompt_provider_option_is_used_with_diarized_models(_app: Application) {
    let _http = client::fake().with("*", transcription_response("Hello, world!"));

    let error = transcribe(audio().with_provider_options(json!({"prompt": "Laravel Forge and Vapor"})).diarize().model("gpt-4o-transcribe-diarize"))
        .await
        .unwrap_err();

    assert!(matches!(&error, Error::Logic(message) if message == "OpenAI does not support the `prompt` option for diarized transcriptions."), "{error:?}");
}

#[laravel::test(app = openai::app)]
async fn transcription_request_posts_to_correct_endpoint(_app: Application) {
    let request = sent(audio()).await;

    assert_eq!(request.url(), "https://api.openai.com/v1/audio/transcriptions");
    assert!(request.header("Content-Type").unwrap_or_default().contains("multipart/form-data"));
    assert_eq!(request.files()[0].name(), "file");
    assert_eq!(request.files()[0].contents(), b"fake-audio");
}

#[laravel::test(app = openai::app)]
async fn transcription_uses_gpt_transcribe_by_default(_app: Application) {
    assert_eq!(sent(audio()).await.data()["model"], "gpt-transcribe");
}

#[laravel::test(app = openai::app)]
async fn transcription_strips_diarize_suffix_from_model_when_diarize_is_off(_app: Application) {
    assert_eq!(sent(audio().model("gpt-4o-transcribe-diarize")).await.data()["model"], "gpt-4o-transcribe");
}

#[laravel::test(app = openai::app)]
async fn transcription_response_text_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", transcription_response("Hello, world!"));

    let response = transcribe(audio()).await.unwrap();

    assert_eq!(response.text, "Hello, world!");
    assert_eq!(response.meta.provider.as_deref(), Some("openai"));
}

#[laravel::test(app = openai::app)]
async fn transcription_usage_is_correctly_parsed(_app: Application) {
    let response = with_response(json!({"text": "Hello", "usage": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}}), audio()).await;

    assert_eq!(response.usage.input_tokens, 100);
    assert_eq!(response.usage.output_tokens, 50);
}

#[laravel::test(app = openai::app)]
async fn the_raw_http_response_is_exposed_on_the_transcription_response(_app: Application) {
    let _http = client::fake().with("*", transcription_response("Hello, world!"));

    let response = transcribe(audio()).await.unwrap();

    assert_eq!(response.raw.unwrap().json()["text"], "Hello, world!");
}

#[laravel::test(app = openai::app)]
async fn transcription_sends_languages_instead_of_language_for_the_current_model(_app: Application) {
    let data = sent(audio().language("en").with_provider_options(json!({"language": "de", "languages": ["fr"]}))).await.data();

    assert_eq!(data["languages[]"], "en");
    assert!(data.get("language").is_none());
}

#[laravel::test(app = openai::app)]
async fn transcription_sends_languages_as_a_multipart_array(_app: Application) {
    let data = sent(audio().with_provider_options(json!({"languages": ["en", "fr"], "language": "de"}))).await.data();

    assert_eq!(data["languages[]"], "fr");
    assert!(data.get("language").is_none());
}

#[laravel::test(app = openai::app)]
async fn transcription_wraps_a_single_languages_provider_option(_app: Application) {
    let data = sent(audio().with_provider_options(json!({"languages": "en"}))).await.data();

    assert_eq!(data["languages[]"], "en");
}

#[laravel::test(app = openai::app)]
async fn transcription_sends_no_language_fields_when_none_are_given(_app: Application) {
    let data = sent(audio()).await.data();

    assert!(data.get("languages[]").is_none());
    assert!(data.get("language").is_none());
}

#[laravel::test(app = openai::app)]
async fn transcription_retains_singular_language_for_explicitly_selected_legacy_models(_app: Application) {
    let data = sent(audio().language("fr").model("gpt-4o-transcribe")).await.data();

    assert_eq!(data["language"], "fr");
    assert!(data.get("languages[]").is_none());
}

#[laravel::test(app = openai::app)]
async fn default_transcription_rejects_diarization_before_sending_audio(_app: Application) {
    let http = client::fake();

    let error = transcribe(audio().diarize()).await.unwrap_err();

    assert!(matches!(&error, Error::Logic(message) if message == "OpenAI model [gpt-transcribe] does not support diarization."), "{error:?}");
    http.assert_nothing_sent();
}

#[laravel::test(app = openai::app)]
async fn transcription_request_sends_bearer_token(_app: Application) {
    assert_eq!(sent(audio()).await.header("Authorization"), Some("Bearer test-key"));
}

async fn error_for(kind: &str, message: &str, status: u16) -> Error {
    let _http = client::fake().with("api.openai.com/*", client::response().status(status).json(json!({"error": {"type": kind, "message": message}})));
    transcribe(audio().model("gpt-4o-transcribe")).await.unwrap_err()
}

#[laravel::test(app = openai::app)]
async fn transcription_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = error_for("rate_limit_error", "Rate limit exceeded", 429).await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = openai::app)]
async fn transcription_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = error_for("server_error", "The server is currently overloaded.", 503).await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = openai::app)]
async fn transcription_http_error_response_throws_request_exception(_app: Application) {
    let error = error_for("invalid_request_error", "Invalid file format", 400).await;

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

#[laravel::test(app = openai::app)]
async fn transcription_reports_the_billed_audio_seconds_for_duration_based_models(_app: Application) {
    let response = with_response(json!({"text": "Hello, world!", "usage": {"type": "duration", "seconds": 12.5}}), audio().model("whisper-1")).await;

    assert_eq!(response.usage.audio_seconds, Some(12.5));
    assert_eq!(response.usage.input_tokens, 0);
}

#[laravel::test(app = openai::app)]
async fn transcription_leaves_the_audio_seconds_null_for_token_based_models(_app: Application) {
    let response = with_response(
        json!({
            "text": "Hello, world!",
            "usage": {"type": "tokens", "input_tokens": 14, "output_tokens": 4, "input_token_details": {"text_tokens": 0, "audio_tokens": 14}},
        }),
        audio().model("gpt-4o-transcribe"),
    )
    .await;

    assert_eq!(response.usage.audio_seconds, None);
    assert_eq!(response.usage.input_tokens, 14);
}

#[laravel::test(app = openai::app)]
async fn diarized_transcription_reports_the_audio_duration_when_usage_is_token_based(_app: Application) {
    let response = with_response(
        json!({
            "task": "transcribe",
            "duration": 42.7,
            "text": "Hello, world!",
            "segments": [],
            "usage": {"type": "tokens", "input_tokens": 14, "output_tokens": 4, "total_tokens": 18},
        }),
        audio().diarize().model("gpt-4o-transcribe-diarize"),
    )
    .await;

    assert_eq!(response.usage.audio_seconds, Some(42.7));
    assert_eq!(response.usage.input_tokens, 14);
}

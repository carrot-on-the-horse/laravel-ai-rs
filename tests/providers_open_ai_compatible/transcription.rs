//! Ported from tests/Feature/Providers/OpenAiCompatible/TranscriptionTest.php.
//!
//! PHP searches the raw multipart body. The Rust fake exposes a multipart form's fields as a
//! map, so these tests read the fields (and the attachment's filename) from it.

use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::files::Audio;
use laravel_ai_rs::transcription::{FakeTranscriptionResponse, PendingTranscriptionGeneration, Transcription, TranscriptionResponse};
use laravel_ai_rs::Error;
use serde_json::{Value, json};

use crate::helpers::{self, URL};

const PROVIDER: &str = "openai-compatible";

fn base64(bytes: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn app() -> Application {
    helpers::app_with(json!({
        "driver": "openai-compatible",
        "url": URL,
        "key": "test-key",
        "models": {"text": {"default": "local-model"}, "transcription": {"default": "local-whisper"}},
    }))
}

fn no_transcription_model_app() -> Application {
    helpers::app_with(json!({"driver": "openai-compatible", "url": URL, "key": "test-key", "models": {"text": {"default": "local-model"}}}))
}

fn audio() -> PendingTranscriptionGeneration {
    Transcription::from_base64(base64("fake-audio"), Some("audio/mp3"))
}

async fn transcribe(pending: PendingTranscriptionGeneration) -> Result<TranscriptionResponse, Error> {
    pending.provider(PROVIDER).generate().await
}

/// Transcribe against the given response, returning the request sent and the response.
async fn exchange(response: FakeResponse, pending: PendingTranscriptionGeneration) -> (Request, TranscriptionResponse) {
    let http = client::fake().with("*", response);
    let response = transcribe(pending).await.unwrap();
    (http.sent().remove(0), response)
}

async fn sent(pending: PendingTranscriptionGeneration) -> Request {
    exchange(client::response().json(json!({"text": "Hi"})), pending).await.0
}

async fn respond(data: Value) -> TranscriptionResponse {
    exchange(client::response().json(data), audio()).await.1
}

async fn fails_with(status: u16, message: &str) -> Error {
    let _http = client::fake().with("*", client::response().status(status).json(json!({"error": {"message": message}})));
    transcribe(audio()).await.expect_err("the transcription should fail")
}

fn attachment_filename(request: &Request) -> Option<String> {
    request.files().iter().find(|file| file.name() == "file").map(|file| file.file_name().to_string())
}

#[laravel::test(app = app)]
async fn transcription_posts_audio_to_the_transcriptions_endpoint_as_multipart(_app: Application) {
    let request = sent(audio()).await;

    assert_eq!(request.url(), "http://localhost:1234/v1/audio/transcriptions");
    assert!(request.header("Content-Type").unwrap_or_default().contains("multipart/form-data"));
}

#[laravel::test(app = app)]
async fn transcription_uses_the_configured_default_model(_app: Application) {
    assert_eq!(sent(audio()).await.data()["model"], "local-whisper");
}

#[laravel::test(app = no_transcription_model_app)]
async fn transcription_throws_when_no_default_model_is_configured_and_none_is_passed(_app: Application) {
    let http = client::fake();

    let error = transcribe(audio()).await.unwrap_err();

    assert!(matches!(&error, Error::InvalidArgument(message) if message.contains("requires a default transcription model")), "{error:?}");
    http.assert_nothing_sent();
}

#[laravel::test(app = app)]
async fn transcription_sends_language_when_provided(_app: Application) {
    assert_eq!(sent(audio().language("fr")).await.data()["language"], "fr");
}

#[laravel::test(app = app)]
async fn transcription_omits_language_when_not_provided(_app: Application) {
    assert!(sent(audio()).await.data().get("language").is_none());
}

#[laravel::test(app = app)]
async fn transcription_requests_the_diarized_response_format_when_diarizing(_app: Application) {
    let (request, response) = exchange(
        client::response().json(json!({
            "text": "Hi there",
            "segments": [{"text": "Hi there", "speaker": "speaker_1", "start": 0.5, "end": 1.5}],
        })),
        audio().diarize(),
    )
    .await;

    assert_eq!(request.data()["response_format"], "diarized_json");
    assert_eq!(response.segments.len(), 1);
    assert_eq!(response.segments[0].speaker, "speaker_1");
    assert_eq!(response.segments[0].start_seconds, 0.5);
}

#[laravel::test(app = app)]
async fn transcription_provider_options_override_the_default_response_format(_app: Application) {
    let request = sent(audio().with_provider_options(json!({"response_format": "verbose_json", "timestamp_granularities": ["segment"]}))).await;

    assert_eq!(request.data()["response_format"], "verbose_json");
}

#[laravel::test(app = app)]
async fn transcription_reads_chat_completion_style_usage_keys(_app: Application) {
    let response = respond(json!({"text": "Hi", "usage": {"prompt_tokens": 12, "completion_tokens": 3}})).await;

    assert_eq!(response.usage.input_tokens, 12);
    assert_eq!(response.usage.output_tokens, 3);
}

#[laravel::test(app = app)]
async fn transcription_reads_openai_style_usage_keys(_app: Application) {
    let response = respond(json!({"text": "Hi", "usage": {"input_tokens": 7, "output_tokens": 2}})).await;

    assert_eq!(response.usage.input_tokens, 7);
    assert_eq!(response.usage.output_tokens, 2);
}

#[laravel::test(app = app)]
async fn transcription_uses_the_audio_name_for_the_upload_filename(_app: Application) {
    let request = sent(Transcription::of(Audio::from_base64(base64("fake-audio"), Some("audio/wav")).named("meeting.wav"))).await;

    assert_eq!(attachment_filename(&request).as_deref(), Some("meeting.wav"));
}

#[laravel::test(app = app)]
async fn transcription_derives_the_upload_filename_from_the_mime_type(_app: Application) {
    let request = sent(Transcription::from_base64(base64("fake-audio"), Some("audio/flac"))).await;

    assert_eq!(attachment_filename(&request).as_deref(), Some("audio.flac"));
}

#[laravel::test(app = app)]
async fn transcription_response_text_is_correctly_parsed(_app: Application) {
    let response = respond(json!({"text": "Hello, world!"})).await;

    assert_eq!(response.text, "Hello, world!");
    assert!(response.segments.is_empty());
    assert_eq!(response.meta.provider.as_deref(), Some(PROVIDER));
    assert_eq!(response.meta.model.as_deref(), Some("local-whisper"));
}

#[laravel::test(app = app)]
async fn transcription_sends_the_bearer_token(_app: Application) {
    assert_eq!(sent(audio()).await.header("Authorization"), Some("Bearer test-key"));
}

#[laravel::test(app = app)]
async fn transcription_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = fails_with(429, "Rate limit exceeded").await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn transcription_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = fails_with(503, "Service overloaded").await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn transcription_http_error_response_throws_request_exception(_app: Application) {
    let error = fails_with(400, "Invalid audio").await;

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn transcription_can_be_faked_for_the_openai_compatible_provider(_app: Application) {
    Transcription::fake(vec![FakeTranscriptionResponse::from("Faked transcript")]);

    assert_eq!(transcribe(audio()).await.unwrap().text, "Faked transcript");
}

#[laravel::test(app = app)]
async fn transcription_reports_the_whisper_audio_duration(_app: Application) {
    let response = respond(json!({"text": "Hello, world!", "duration": 9.25})).await;

    assert_eq!(response.usage.audio_seconds, Some(9.25));
}

#[laravel::test(app = app)]
async fn transcription_prefers_the_usage_seconds_over_the_whisper_duration(_app: Application) {
    let response = respond(json!({"text": "Hello, world!", "duration": 9.25, "usage": {"seconds": 3.5}})).await;

    assert_eq!(response.usage.audio_seconds, Some(3.5));
}

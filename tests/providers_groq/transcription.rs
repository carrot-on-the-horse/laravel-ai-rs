//! Ported from tests/Feature/Providers/Groq/TranscriptionTest.php.
//!
//! PHP searches the raw multipart body. The Rust fake exposes a multipart form's fields as a
//! map, so these tests read the fields from it.

use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::transcription::{FakeTranscriptionResponse, PendingTranscriptionGeneration, Transcription, TranscriptionResponse};
use laravel_ai_rs::Error;
use serde_json::{Value, json};

use crate::helpers;

fn base64(bytes: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn audio() -> PendingTranscriptionGeneration {
    Transcription::from_base64(base64("fake-audio"), Some("audio/mp3"))
}

async fn transcribe(pending: PendingTranscriptionGeneration) -> Result<TranscriptionResponse, Error> {
    pending.provider("groq").generate().await
}

/// Transcribe against the given response, returning the request sent and the response.
async fn exchange(data: Value, pending: PendingTranscriptionGeneration) -> (Request, TranscriptionResponse) {
    let http = client::fake().with("*", client::response().json(data));
    let response = transcribe(pending).await.unwrap();
    (http.sent().remove(0), response)
}

async fn sent(pending: PendingTranscriptionGeneration) -> Request {
    exchange(json!({"text": "Hi"}), pending).await.0
}

async fn fails_with(status: u16, message: &str) -> Error {
    let _http = client::fake().with("*", client::response().status(status).json(json!({"error": {"message": message}})));
    transcribe(audio()).await.expect_err("the transcription should fail")
}

fn configured_model_app() -> Application {
    helpers::app_with(|settings| {
        settings.insert("models".into(), json!({"transcription": {"default": "custom-whisper-model"}}));
    })
}

#[laravel::test(app = helpers::app)]
async fn transcription_posts_audio_to_the_transcriptions_endpoint_as_multipart(_app: Application) {
    let request = sent(audio()).await;

    assert_eq!(request.url(), "https://api.groq.com/openai/v1/audio/transcriptions");
    assert!(request.header("Content-Type").unwrap_or_default().contains("multipart/form-data"));
}

#[laravel::test(app = helpers::app)]
async fn transcription_uses_the_default_whisper_model_when_none_is_configured(_app: Application) {
    assert_eq!(sent(audio()).await.data()["model"], "whisper-large-v3-turbo");
}

#[laravel::test(app = configured_model_app)]
async fn transcription_uses_the_configured_default_model_when_set(_app: Application) {
    assert_eq!(sent(audio()).await.data()["model"], "custom-whisper-model");
}

#[laravel::test(app = helpers::app)]
async fn transcription_sends_language_when_provided(_app: Application) {
    assert_eq!(sent(audio().language("fr")).await.data()["language"], "fr");
}

#[laravel::test(app = helpers::app)]
async fn transcription_omits_language_when_not_provided(_app: Application) {
    assert!(sent(audio()).await.data().get("language").is_none());
}

#[laravel::test(app = helpers::app)]
async fn transcription_diarize_throws_a_logic_exception_without_sending_a_request(_app: Application) {
    let http = client::fake().with("*", client::response().json(json!({"text": "Hi"})));

    let error = transcribe(audio().diarize()).await.unwrap_err();

    assert!(
        matches!(&error, Error::Logic(message) if message == "Groq does not support diarized transcription. Use the ElevenLabs, Mistral, or Gemini provider for diarization."),
        "{error:?}"
    );
    http.assert_nothing_sent();
}

#[laravel::test(app = helpers::app)]
async fn transcription_response_text_is_correctly_parsed(_app: Application) {
    let (_, response) = exchange(json!({"text": "Hello, world!"}), audio()).await;

    assert_eq!(response.text, "Hello, world!");
    assert!(response.segments.is_empty());
    assert_eq!(response.meta.provider.as_deref(), Some("groq"));
    assert_eq!(response.meta.model.as_deref(), Some("whisper-large-v3-turbo"));
}

#[laravel::test(app = helpers::app)]
async fn transcription_segments_are_parsed_when_a_verbose_response_format_is_requested(_app: Application) {
    let (request, response) = exchange(
        json!({
            "text": "Hello, world!",
            "segments": [{"text": "Hello,", "start": 0.0, "end": 1.5}, {"text": "world!", "start": 1.5, "end": 2.75}],
        }),
        audio().with_provider_options(json!({"response_format": "verbose_json"})),
    )
    .await;

    assert_eq!(request.data()["response_format"], "verbose_json");
    assert_eq!(response.segments.len(), 2);
    assert_eq!(response.segments[0].text, "Hello,");
    assert_eq!(response.segments[0].start_seconds, 0.0);
    assert_eq!(response.segments[1].end_seconds, 2.75);
}

#[laravel::test(app = helpers::app)]
async fn transcription_sends_the_bearer_token(_app: Application) {
    assert_eq!(sent(audio()).await.header("Authorization"), Some("Bearer test-key"));
}

#[laravel::test(app = helpers::app)]
async fn transcription_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = fails_with(429, "Rate limit exceeded").await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn transcription_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = fails_with(503, "Service overloaded").await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn transcription_http_error_response_throws_request_exception(_app: Application) {
    let error = fails_with(400, "Invalid audio").await;

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn transcription_can_be_faked_for_the_groq_provider(_app: Application) {
    Transcription::fake(vec![FakeTranscriptionResponse::from("Faked transcript")]);

    assert_eq!(transcribe(audio()).await.unwrap().text, "Faked transcript");
}

#[laravel::test(app = helpers::app)]
async fn transcription_requests_verbose_json_so_the_audio_duration_is_returned(_app: Application) {
    let (request, response) = exchange(json!({"text": "Hello, world!", "duration": 8.47}), audio()).await;

    assert_eq!(request.data()["response_format"], "verbose_json");
    assert_eq!(response.usage.audio_seconds, Some(8.47));
}

#[laravel::test(app = helpers::app)]
async fn transcription_response_format_can_be_overridden_with_a_provider_option(_app: Application) {
    let request = sent(audio().with_provider_options(json!({"response_format": "json"}))).await;

    assert_eq!(request.data()["response_format"], "json");
}

#[laravel::test(app = helpers::app)]
async fn transcription_leaves_the_audio_duration_null_when_not_returned(_app: Application) {
    let (_, response) = exchange(json!({"text": "Hello, world!"}), audio()).await;

    assert_eq!(response.usage.audio_seconds, None);
}

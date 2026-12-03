//! Ported from tests/Feature/Providers/Mistral/TranscriptionTest.php.
//!
//! PHP searches the raw multipart body. The Rust fake exposes a multipart form's text fields
//! as a map through `data()`, so a field sent several times (`context_bias` from an array)
//! shows its last value there, and the count of repeated parts is not observable.

use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::Error;
use laravel_ai_rs::transcription::{PendingTranscriptionGeneration, Transcription, TranscriptionResponse};
use serde_json::{Value, json};

use crate::{app, base64};

fn transcription_response(text: &str) -> FakeResponse {
    client::response().json(json!({"text": text, "usage": {"prompt_tokens": 10, "completion_tokens": 5}}))
}

fn audio() -> PendingTranscriptionGeneration {
    Transcription::from_base64(base64("fake-audio"), Some("audio/mp3")).provider("mistral")
}

async fn sent(pending: PendingTranscriptionGeneration) -> Request {
    let http = client::fake().with("*", transcription_response("Hello, world!"));
    pending.generate().await.unwrap();
    http.sent().remove(0)
}

async fn with_response(data: Value, pending: PendingTranscriptionGeneration) -> TranscriptionResponse {
    let _http = client::fake().with("*", client::response().json(data));
    pending.generate().await.unwrap()
}

#[laravel::test(app = app)]
async fn transcription_request_posts_to_correct_endpoint(_app: Application) {
    let request = sent(audio()).await;

    assert_eq!(request.url(), "https://api.mistral.ai/v1/audio/transcriptions");
    assert!(request.header("Content-Type").unwrap_or_default().contains("multipart/form-data"));
    assert_eq!(request.files()[0].name(), "file");
    assert_eq!(request.files()[0].contents(), b"fake-audio");
}

#[laravel::test(app = app)]
async fn transcription_response_text_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", transcription_response("Hello, world!"));

    let response = audio().generate().await.unwrap();

    assert_eq!(response.text, "Hello, world!");
    assert_eq!(response.meta.provider.as_deref(), Some("mistral"));
}

#[laravel::test(app = app)]
async fn transcription_includes_model_in_request(_app: Application) {
    assert_eq!(sent(audio()).await.data()["model"], "voxtral-mini-transcribe-3-0");
}

#[laravel::test(app = app)]
async fn transcription_sends_language_when_provided(_app: Application) {
    assert_eq!(sent(audio().language("en")).await.data()["language"], "en");
}

#[laravel::test(app = app)]
async fn transcription_sends_context_bias_from_provider_options(_app: Application) {
    let request = sent(audio().with_provider_options(json!({"context_bias": "Laravel,Forge,Vapor"}))).await;

    assert_eq!(request.data()["context_bias"], "Laravel,Forge,Vapor");
}

#[laravel::test(app = app)]
async fn transcription_sends_context_bias_array_as_repeated_parts(_app: Application) {
    let request = sent(audio().with_provider_options(json!({"context_bias": ["Laravel", "Forge", "Vapor"]}))).await;

    // Each value is its own part, so the last one is the field's value, not a JSON array.
    assert_eq!(request.data()["context_bias"], "Vapor");
}

#[laravel::test(app = app)]
async fn transcription_sends_bearer_token(_app: Application) {
    assert!(sent(audio()).await.has_header("Authorization", "Bearer test-key"));
}

#[laravel::test(app = app)]
async fn transcription_usage_is_correctly_parsed(_app: Application) {
    let response = with_response(json!({"text": "Hello", "usage": {"prompt_tokens": 100, "completion_tokens": 50}}), audio()).await;

    assert_eq!(response.usage.input_tokens, 100);
    assert_eq!(response.usage.output_tokens, 50);
}

#[laravel::test(app = app)]
async fn transcription_omits_language_and_sends_diarize_flag_when_diarizing(_app: Application) {
    let request = sent(audio().language("en").diarize()).await;

    let data = request.data();
    assert_eq!(data["diarize"], "1");
    assert_eq!(data["timestamp_granularities"], "segment");
    assert!(data.get("timestamp_granularities[]").is_none());
    assert!(data.get("language").is_none());
}

#[laravel::test(app = app)]
async fn transcription_response_segments_are_parsed_when_diarizing(_app: Application) {
    let response = with_response(
        json!({
            "text": "Hello world",
            "segments": [
                {"text": "Hello", "speaker_id": "speaker_0", "start": 0.0, "end": 0.5},
                {"text": "world", "speaker_id": "speaker_1", "start": 0.6, "end": 1.0},
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }),
        audio().diarize(),
    )
    .await;

    assert_eq!(response.segments.len(), 2);
    assert_eq!(response.segments[0].text, "Hello");
    assert_eq!(response.segments[0].speaker, "speaker_0");
    assert_eq!(response.segments[0].start_seconds, 0.0);
    assert_eq!(response.segments[1].text, "world");
    assert_eq!(response.segments[1].speaker, "speaker_1");
}

#[laravel::test(app = app)]
async fn transcription_throws_when_the_api_returns_an_error(_app: Application) {
    let _http = client::fake().with("*", client::response().json(json!({"message": "Unauthorized"})).status(401));

    let error = audio().generate().await.unwrap_err();

    // PHP's InvalidApiKeyException is a RequestException.
    assert!(matches!(error, Error::Request(_) | Error::InvalidApiKey { .. }), "{error:?}");
}

#[laravel::test(app = app)]
async fn transcription_reports_the_prompt_audio_seconds(_app: Application) {
    let response =
        with_response(json!({"text": "Hello, world!", "usage": {"prompt_audio_seconds": 203, "prompt_tokens": 12, "completion_tokens": 8}}), audio())
            .await;

    assert_eq!(response.usage.audio_seconds, Some(203.0));
    assert_eq!(response.usage.input_tokens, 12);
}

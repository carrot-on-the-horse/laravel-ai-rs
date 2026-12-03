//! Ported from tests/Feature/Providers/ElevenLabs/TranscriptionTest.php.
//!
//! PHP inspects the raw multipart parts; the Rust fake exposes a multipart form's text fields
//! through `data()` and its files through `files()`.

use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::transcription::{PendingTranscriptionGeneration, Transcription, TranscriptionResponse};
use laravel_ai_rs::Error;
use serde_json::{Value, json};

use crate::{app, base64};

fn transcription_response(diarized: bool) -> FakeResponse {
    let mut body = json!({"text": "Hello world"});
    if diarized {
        body["words"] = json!([
            {"type": "word", "text": "Hello", "speaker_id": "speaker_0", "start": 0.0, "end": 0.5},
            {"type": "word", "text": "world", "speaker_id": "speaker_1", "start": 0.6, "end": 1.0},
        ]);
    }
    client::response().json(body)
}

fn audio() -> PendingTranscriptionGeneration {
    Transcription::of(base64("fake-audio")).provider("eleven")
}

async fn sent(pending: PendingTranscriptionGeneration, diarized: bool) -> Request {
    let http = client::fake().with("*", transcription_response(diarized));
    pending.generate().await.unwrap();
    http.sent().remove(0)
}

async fn with_response(data: Value, pending: PendingTranscriptionGeneration) -> TranscriptionResponse {
    let _http = client::fake().with("*", client::response().json(data));
    pending.generate().await.unwrap()
}

#[laravel::test(app = app)]
async fn transcription_request_posts_to_speech_to_text_with_model_language_code_and_diarize_flag(_app: Application) {
    let request = sent(audio().language("en").model("scribe_v2"), false).await;

    assert_eq!(request.url(), "https://api.elevenlabs.io/v1/speech-to-text");
    assert!(request.header("Content-Type").unwrap_or_default().contains("multipart/form-data"));
    assert_eq!(request.files()[0].name(), "file");
    assert_eq!(request.files()[0].contents(), b"fake-audio");
    let data = request.data();
    assert_eq!(data["model_id"], "scribe_v2");
    assert_eq!(data["language_code"], "en");
    assert_eq!(data["diarize"], "false");
}

#[laravel::test(app = app)]
async fn transcription_request_sends_diarize_true_when_enabled(_app: Application) {
    let request = sent(audio().diarize().model("scribe_v2"), true).await;

    assert_eq!(request.data()["diarize"], "true");
}

#[laravel::test(app = app)]
async fn transcription_sends_enable_logging_as_a_query_parameter_instead_of_in_the_body(_app: Application) {
    let request =
        sent(audio().with_provider_options(json!({"enable_logging": false, "tag_audio_events": "true"})).model("scribe_v2"), false).await;

    assert_eq!(request.url(), "https://api.elevenlabs.io/v1/speech-to-text?enable_logging=false");
    let data = request.data();
    assert!(data.get("enable_logging").is_none());
    assert_eq!(data["tag_audio_events"], "true");
}

#[laravel::test(app = app)]
async fn transcription_request_sends_xi_api_key_header(_app: Application) {
    let request = sent(audio().model("scribe_v2"), false).await;

    assert!(request.has_header("xi-api-key", "test-key"));
}

#[laravel::test(app = app)]
async fn transcription_response_returns_plain_text_with_no_segments_when_diarize_is_off(_app: Application) {
    let _http = client::fake().with("*", transcription_response(false));

    let response = audio().model("scribe_v2").generate().await.unwrap();

    assert_eq!(response.text, "Hello world");
    assert!(response.segments.is_empty());
    assert_eq!(response.meta.provider.as_deref(), Some("eleven"));
    assert_eq!(response.meta.model.as_deref(), Some("scribe_v2"));
}

#[laravel::test(app = app)]
async fn transcription_response_builds_segments_from_words_when_diarize_is_on(_app: Application) {
    let _http = client::fake().with("*", transcription_response(true));

    let response = audio().diarize().model("scribe_v2").generate().await.unwrap();

    assert_eq!(response.segments.len(), 2);
    assert_eq!(response.segments[0].text, "Hello");
    assert_eq!(response.segments[0].speaker, "speaker_0");
    assert_eq!(response.segments[0].start_seconds, 0.0);
    assert_eq!(response.segments[0].end_seconds, 0.5);
    assert_eq!(response.segments[1].text, "world");
    assert_eq!(response.segments[1].speaker, "speaker_1");
}

#[laravel::test(app = app)]
async fn transcription_filters_out_non_word_segments_e_g_spacing(_app: Application) {
    let response = with_response(
        json!({
            "text": "Hello world",
            "words": [
                {"type": "word", "text": "Hello", "speaker_id": "speaker_0", "start": 0.0, "end": 0.5},
                {"type": "spacing", "text": " ", "start": 0.5, "end": 0.6},
                {"type": "word", "text": "world", "speaker_id": "speaker_0", "start": 0.6, "end": 1.0},
            ],
        }),
        audio().diarize().model("scribe_v2"),
    )
    .await;

    let texts: Vec<_> = response.segments.iter().map(|s| s.text.as_str()).collect();
    assert_eq!(texts, ["Hello", "world"]);
}

#[laravel::test(app = app)]
async fn transcription_uses_default_model_when_none_specified(_app: Application) {
    let request = sent(audio(), false).await;

    assert_eq!(request.data()["model_id"], "scribe_v2");
}

#[laravel::test(app = app)]
async fn transcription_throws_when_the_api_returns_an_error(_app: Application) {
    let _http = client::fake().with("*", client::response().json(json!({"detail": "unauthorized"})).status(401));

    let error = audio().model("scribe_v2").generate().await.unwrap_err();

    // PHP's InvalidApiKeyException is a RequestException.
    assert!(matches!(error, Error::Request(_) | Error::InvalidApiKey { .. }), "{error:?}");
}

#[laravel::test(app = app)]
async fn transcription_reports_the_transcribed_audio_duration(_app: Application) {
    let response = with_response(json!({"text": "Hello, world!", "audio_duration_secs": 41.2}), audio()).await;

    assert_eq!(response.usage.audio_seconds, Some(41.2));
}

#[laravel::test(app = app)]
async fn transcription_leaves_the_audio_duration_null_when_not_returned(_app: Application) {
    let response = with_response(json!({"text": "Hello, world!"}), audio()).await;

    assert_eq!(response.usage.audio_seconds, None);
}

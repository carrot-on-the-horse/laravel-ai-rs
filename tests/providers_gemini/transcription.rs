//! Ported from tests/Feature/Providers/Gemini/TranscriptionTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::transcription::{PendingTranscriptionGeneration, Transcription, TranscriptionResponse};
use serde_json::{Value, json};

use crate::common::gemini::{self, body};

const HOST: &str = "generativelanguage.googleapis.com/*";

fn app() -> Application {
    gemini::app_with(|settings| {
        settings.insert("key".into(), "test-key".into());
    })
}

fn base64(bytes: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// `fakeGeminiTranscriptionInteraction()`.
fn interaction(text: &str, usage: Value) -> FakeResponse {
    client::response().json(json!({
        "id": "int_transcription",
        "status": "completed",
        "steps": [{"type": "model_output", "content": [{"type": "text", "text": text}]}],
        "usage": usage,
    }))
}

/// `fakeGeminiTranscriptionResponse()`.
fn transcription_response() -> FakeResponse {
    interaction("Hello world", json!({"total_input_tokens": 10, "total_output_tokens": 5, "total_tokens": 15}))
}

/// `fakeGeminiWordTranscriptionResponse()`.
fn word_transcription_response() -> FakeResponse {
    client::response().json(json!({
        "id": "int_transcription",
        "status": "completed",
        "steps": [{
            "type": "model_output",
            "content": [{
                "type": "text",
                "text": "Hello there. How are you?",
                "annotations": [
                    {"type": "word_info", "text": "Hello", "speaker": "spk:0", "start_offset": "0.100s", "end_offset": "0.400s"},
                    {"type": "word_info", "text": "there.", "speaker": "spk:0", "start_offset": "0.400s", "end_offset": "1s"},
                    {"type": "word_info", "text": "How", "speaker": "spk:1", "start_offset": "1.200s", "end_offset": "1.400s"},
                    {"type": "word_info", "text": "you?", "speaker": "spk:1", "start_offset": "1.400s", "end_offset": "2s"},
                ],
            }],
        }],
        "usage": {"total_input_tokens": 55, "total_output_tokens": 8, "total_tokens": 63},
    }))
}

/// `fakeGeminiDiarizedTranscriptionResponse()`.
fn diarized_response(segments: Option<Value>) -> FakeResponse {
    let segments = segments.unwrap_or_else(|| {
        json!([
            {"text": "Hello", "start_time": "0:00", "end_time": "0:02"},
            {"text": "world", "start_time": "0:02", "end_time": "0:04"},
        ])
    });
    interaction(
        &json!({"transcript": "Hello world", "segments": segments}).to_string(),
        json!({"total_input_tokens": 42, "total_output_tokens": 20, "total_tokens": 62}),
    )
}

fn audio() -> PendingTranscriptionGeneration {
    Transcription::of(base64("fake-audio"))
}

async fn transcribe(pending: PendingTranscriptionGeneration, model: &str) -> TranscriptionResponse {
    pending.provider("gemini").model(model).generate().await.unwrap()
}

async fn sent(pending: PendingTranscriptionGeneration, model: &str, response: FakeResponse) -> (String, Value) {
    let http = client::fake().with(HOST, response);
    transcribe(pending, model).await;
    let request = &http.sent()[0];
    (request.url().to_string(), body(request))
}

#[laravel::test(app = app)]
async fn transcription_request_sends_audio_as_an_audio_block_with_correct_mime_type(_app: Application) {
    let (url, data) = sent(audio(), "gemini-3.7-flash", transcription_response()).await;

    assert!(url.ends_with("/interactions"));
    assert_eq!(data["model"], "gemini-3.7-flash");
    assert_eq!(data["input"][1]["type"], "audio");
    assert_eq!(data["input"][1]["mime_type"], "audio/mp3");
    assert_eq!(data["input"][1]["data"], base64("fake-audio"));
}

#[laravel::test(app = app)]
async fn transcription_request_includes_language_in_prompt_when_specified(_app: Application) {
    let (_, data) = sent(audio().language("fr"), "gemini-3.7-flash", transcription_response()).await;

    assert!(data["input"][0]["text"].as_str().unwrap().contains("fr"));
}

#[laravel::test(app = app)]
async fn transcription_response_returns_text_with_correct_meta(_app: Application) {
    let _http = client::fake().with(HOST, transcription_response());

    let response = transcribe(audio(), "gemini-3.7-flash").await;

    assert_eq!(response.text, "Hello world");
    assert!(response.segments.is_empty());
    assert_eq!(response.meta.provider.as_deref(), Some("gemini"));
    assert_eq!(response.meta.model.as_deref(), Some("gemini-3.7-flash"));
    assert_eq!(response.usage.input_tokens, 10);
    assert_eq!(response.usage.output_tokens, 5);
}

#[laravel::test(app = app)]
async fn transcription_uses_default_model_when_none_specified(_app: Application) {
    let http = client::fake().with(HOST, transcription_response());

    audio().provider("gemini").generate().await.unwrap();

    assert_eq!(body(&http.sent()[0])["model"], "gemini-3.5-transcribe");
}

#[laravel::test(app = app)]
async fn a_transcribe_model_is_configured_instead_of_prompted(_app: Application) {
    let (_, data) = sent(audio().language("en-US"), "gemini-3.5-transcribe", transcription_response()).await;

    assert_eq!(data["input"].as_array().unwrap().len(), 1);
    assert_eq!(data["input"][0]["type"], "audio");
    assert_eq!(data["generation_config"]["transcription_config"], json!({"language_codes": ["en-US"]}));
    assert_eq!(data["store"], false);
    assert!(data.get("response_format").is_none());
}

#[laravel::test(app = app)]
async fn a_transcribe_request_without_a_language_omits_the_generation_config(_app: Application) {
    let (_, data) = sent(audio(), "gemini-3.5-transcribe", transcription_response()).await;

    assert!(data.get("generation_config").is_none());
}

#[laravel::test(app = app)]
async fn a_diarized_transcribe_request_asks_for_speaker_labels_and_word_timestamps(_app: Application) {
    let (_, data) = sent(audio().diarize(), "gemini-3.5-transcribe", word_transcription_response()).await;

    assert_eq!(
        data["generation_config"]["transcription_config"]["mode"],
        json!({"type": "verbatim", "diarization_mode": "speaker", "timestamp_granularities": ["word"]})
    );
}

#[laravel::test(app = app)]
async fn a_diarized_transcribe_response_groups_consecutive_words_into_speaker_segments(_app: Application) {
    let _http = client::fake().with(HOST, word_transcription_response());

    let response = transcribe(audio().diarize(), "gemini-3.5-transcribe").await;

    assert_eq!(response.text, "Hello there. How are you?");
    assert_eq!(response.segments.len(), 2);
    assert_eq!(response.segments[0].text, "Hello there.");
    assert_eq!(response.segments[0].speaker, "spk:0");
    assert_eq!(response.segments[0].start_seconds, 0.1);
    assert_eq!(response.segments[0].end_seconds, 1.0);
    assert_eq!(response.segments[1].text, "How you?");
    assert_eq!(response.segments[1].speaker, "spk:1");
    assert_eq!(response.segments[1].start_seconds, 1.2);
    assert_eq!(response.segments[1].end_seconds, 2.0);
    assert_eq!(response.usage.input_tokens, 55);
}

#[laravel::test(app = app)]
async fn a_general_purpose_model_still_transcribes_through_a_prompt(_app: Application) {
    let (_, data) = sent(audio(), "gemini-3.7-flash", transcription_response()).await;

    assert!(data["input"][0]["text"].as_str().unwrap().contains("Transcribe this audio"));
    assert!(data.get("generation_config").is_none());
}

#[laravel::test(app = app)]
async fn diarized_transcription_request_sends_a_json_response_format(_app: Application) {
    let (_, data) = sent(audio().diarize(), "gemini-3.7-flash", diarized_response(None)).await;

    assert_eq!(data["response_format"]["type"], "text");
    assert_eq!(data["response_format"]["mime_type"], "application/json");
    assert!(data["response_format"]["schema"]["properties"].get("segments").is_some());
    assert!(data["input"][0]["text"].as_str().unwrap().contains("MM:SS or HH:MM:SS"));
}

#[laravel::test(app = app)]
async fn diarized_transcription_response_returns_text_and_segments(_app: Application) {
    let _http = client::fake().with(HOST, diarized_response(None));

    let response = transcribe(audio().diarize(), "gemini-3.7-flash").await;

    assert_eq!(response.text, "Hello world");
    assert_eq!(response.segments.len(), 2);
    assert_eq!(response.segments[0].text, "Hello");
    assert_eq!(response.segments[0].start_seconds, 0.0);
    assert_eq!(response.segments[0].end_seconds, 2.0);
    assert_eq!(response.segments[1].text, "world");
    assert_eq!(response.segments[1].start_seconds, 2.0);
    assert_eq!(response.segments[1].end_seconds, 4.0);
    assert_eq!(response.usage.input_tokens, 42);
    assert_eq!(response.usage.output_tokens, 20);
}

#[laravel::test(app = app)]
async fn diarized_transcription_parses_srt_and_hour_timestamp_formats(_app: Application) {
    let _http = client::fake().with(
        HOST,
        diarized_response(Some(json!([
            {"text": "Hello", "start_time": "00:00:01,500", "end_time": "00:01:02,250"},
            {"text": "world", "start_time": "01:02:03.750", "end_time": "3724.25"},
        ]))),
    );

    let response = transcribe(audio().diarize(), "gemini-3.7-flash").await;

    assert_eq!(response.segments[0].start_seconds, 1.5);
    assert_eq!(response.segments[0].end_seconds, 62.25);
    assert_eq!(response.segments[1].start_seconds, 3723.75);
    assert_eq!(response.segments[1].end_seconds, 3724.25);
}

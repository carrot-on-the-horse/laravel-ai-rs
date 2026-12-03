//! Ported from tests/Feature/TranscriptionFakeTest.php.
//!
//! PHP's `Queue::fake()` is `laravel::queue::fake()`, and a queued generation is dispatched when
//! the value `queue()` returns is awaited. PHP's `$prompt->audio->path` is the path in the
//! audio's `to_value()`.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use laravel::testing::prelude::*;
use laravel_ai_rs::responses::data::Meta;
use laravel_ai_rs::agent::ProviderSelection;
use laravel_ai_rs::transcription::{
    FakeTranscriptionResponse, GenerateTranscription, QueuedTranscriptionPrompt, TranscriptionResponse, TranscriptionSegment, TranscriptionUsage,
};
use laravel_ai_rs::{Error, Lab, Transcription};
use serde_json::json;

fn base64(bytes: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

async fn invalid(pending: laravel_ai_rs::transcription::PendingTranscriptionGeneration) -> String {
    Transcription::fake(());
    match pending.generate().await {
        Err(Error::InvalidArgument(message)) => message,
        other => panic!("expected an invalid argument error, got {other:?}"),
    }
}

#[laravel::test(app = common::create)]
async fn transcription_rejects_empty_audio_string(_app: Application) {
    assert_eq!(invalid(Transcription::of("")).await, "Base64 audio content cannot be empty.");
}

#[laravel::test(app = common::create)]
async fn transcription_rejects_empty_base64_audio(_app: Application) {
    assert_eq!(invalid(Transcription::from_base64("", None)).await, "Base64 audio content cannot be empty.");
}

#[laravel::test(app = common::create)]
async fn transcriptions_can_be_faked(_app: Application) {
    Transcription::fake(vec![
        FakeTranscriptionResponse::from("First transcription"),
        FakeTranscriptionResponse::using(|_| "Second transcription"),
        TranscriptionResponse::new(
            "Third transcription",
            vec![TranscriptionSegment::new("Third transcription", "Speaker 1", 0.0, 1.0)],
            TranscriptionUsage::default(),
            Meta::default(),
        )
        .into(),
    ]);

    assert_eq!(Transcription::of(base64("audio-1")).generate().await.unwrap().text, "First transcription");
    assert_eq!(Transcription::of(base64("audio-2")).generate().await.unwrap().text, "Second transcription");
    assert_eq!(Transcription::of(base64("audio-3")).generate().await.unwrap().text, "Third transcription");

    Transcription::assert_generated(|_| true);
    Transcription::assert_not_generated(|prompt| prompt.language.as_deref() == Some("fr"));
}

#[laravel::test(app = common::create)]
async fn can_assert_no_transcriptions_were_generated(_app: Application) {
    Transcription::fake(());

    Transcription::assert_nothing_generated();
}

#[laravel::test(app = common::create)]
async fn transcriptions_can_be_faked_with_no_predefined_responses(_app: Application) {
    Transcription::fake(());

    assert_eq!(Transcription::of(base64("audio-1")).generate().await.unwrap().text, "Fake transcription text.");
    assert_eq!(Transcription::of(base64("audio-2")).generate().await.unwrap().text, "Fake transcription text.");
}

#[laravel::test(app = common::create)]
async fn transcriptions_can_be_faked_with_a_single_closure_that_is_invoked_for_every_generation(_app: Application) {
    let counter = AtomicUsize::new(0);
    Transcription::fake(FakeTranscriptionResponse::using(move |_| format!("Transcription {}", counter.fetch_add(1, Ordering::SeqCst) + 1)));

    assert_eq!(Transcription::of(base64("audio-1")).generate().await.unwrap().text, "Transcription 1");
    assert_eq!(Transcription::of(base64("audio-2")).generate().await.unwrap().text, "Transcription 2");
}

#[laravel::test(app = common::create)]
async fn transcriptions_can_prevent_stray_generations(_app: Application) {
    Transcription::fake(()).prevent_stray_transcriptions();

    assert!(matches!(Transcription::of(base64("audio")).generate().await, Err(Error::Runtime(_))));
}

#[laravel::test(app = common::create)]
async fn fake_closures_can_throw_exceptions(_app: Application) {
    Transcription::fake(FakeTranscriptionResponse::try_using(|_| Err::<String, _>(Error::Runtime("Something went wrong".into()))));

    let error = Transcription::of(base64("audio")).generate().await.unwrap_err();
    assert_eq!(error.to_string(), "Something went wrong");
}

#[laravel::test(app = common::create)]
async fn transcription_language_and_diarize_are_recorded(_app: Application) {
    Transcription::fake(());

    Transcription::of(base64("audio")).language("en").diarize().generate().await.unwrap();

    Transcription::assert_generated(|prompt| prompt.language.as_deref() == Some("en") && prompt.is_diarized());
}

#[laravel::test(app = common::create)]
async fn transcription_provider_options_are_recorded(_app: Application) {
    Transcription::fake(());

    Transcription::of(base64("audio")).with_provider_options(json!({"prompt": "Laravel Forge and Vapor"})).generate().await.unwrap();

    Transcription::assert_generated(|prompt| prompt.provider_options.get("prompt") == Some(&json!("Laravel Forge and Vapor")));
}

#[laravel::test(app = common::create)]
async fn fake_transcriptions_include_segments(_app: Application) {
    Transcription::fake(vec!["Hello world"]);

    let response = Transcription::of(base64("audio")).generate().await.unwrap();

    assert_eq!(response.segments.len(), 1);
    assert_eq!(response.segments[0].text, "Hello world");
    assert_eq!(response.segments[0].speaker, "Speaker 1");
}

#[laravel::test(app = common::create)]
async fn generate_accepts_ai_provider_enum(_app: Application) {
    Transcription::fake(());

    Transcription::of(base64("audio")).provider(Lab::OpenAI).generate().await.unwrap();

    Transcription::assert_generated(|_| true);
}

#[laravel::test(app = common::create)]
async fn transcription_can_have_timeouts(_app: Application) {
    Transcription::fake(());

    Transcription::of(base64("audio")).timeout(60).generate().await.unwrap();

    Transcription::assert_generated(|prompt| prompt.timeout == 60);
}

fn audio_path(prompt: &QueuedTranscriptionPrompt) -> String {
    prompt.audio.to_value()["path"].as_str().unwrap_or_default().to_string()
}

#[laravel::test(app = common::create)]
async fn queued_transcriptions_can_be_faked(_app: Application) {
    Transcription::fake(());

    Transcription::from_path("/path/to/audio.mp3").queue().await.unwrap();

    Transcription::assert_queued(|prompt| audio_path(prompt) == "/path/to/audio.mp3");
    Transcription::assert_not_queued(|prompt| audio_path(prompt) == "/path/to/other.mp3");

    Transcription::assert_queued(|prompt| audio_path(prompt) == "/path/to/audio.mp3");

    Transcription::assert_not_queued(|prompt| audio_path(prompt) == "/path/to/other.mp3");
}

#[laravel::test(app = common::create)]
async fn queued_transcriptions_can_be_faked_and_then_callback_is_executed(_app: Application) {
    Transcription::fake(vec!["Some transcription text"]);
    let received: Arc<Mutex<Option<TranscriptionResponse>>> = Arc::default();
    let slot = received.clone();

    Transcription::from_path("/path/to/audio.mp3")
        .queue()
        .then(move |response| *slot.lock().unwrap() = Some(response.clone()))
        .await
        .unwrap();

    Transcription::assert_queued(|prompt| audio_path(prompt) == "/path/to/audio.mp3");

    let response = received.lock().unwrap().take().expect("then() callback was never invoked");
    assert_eq!(response.text, "Some transcription text");
}

#[laravel::test(app = common::create)]
async fn queued_transcriptions_can_be_faked_and_then_callback_is_not_executed_if_queue_is_faked(_app: Application) {
    Transcription::fake(vec!["Some transcription text"]);
    let queue = laravel::queue::fake();
    let received: Arc<Mutex<Option<TranscriptionResponse>>> = Arc::default();
    let slot = received.clone();

    Transcription::from_path("/path/to/audio.mp3")
        .queue()
        .then(move |response| *slot.lock().unwrap() = Some(response.clone()))
        .await
        .unwrap();

    Transcription::assert_queued(|prompt| audio_path(prompt) == "/path/to/audio.mp3");

    assert!(received.lock().unwrap().is_none());

    queue.assert_pushed::<GenerateTranscription>();
}

#[laravel::test(app = common::create)]
async fn can_assert_no_transcriptions_were_queued(_app: Application) {
    Transcription::fake(());

    Transcription::assert_nothing_queued();
}

#[laravel::test(app = common::create)]
async fn queued_transcription_accepts_ai_provider_enum(_app: Application) {
    Transcription::fake(());

    Transcription::from_path("/path/to/audio.mp3").provider(Lab::ElevenLabs).queue().await.unwrap();

    Transcription::assert_queued(|prompt| prompt.provider == Some(ProviderSelection::from(Lab::ElevenLabs)));
}

#[laravel::test(app = common::create)]
async fn queued_transcription_language_and_diarize_are_recorded(_app: Application) {
    Transcription::fake(());

    Transcription::from_path("/path/to/audio.mp3").language("es").diarize().queue().await.unwrap();

    Transcription::assert_queued(|prompt| prompt.language.as_deref() == Some("es") && prompt.is_diarized());
}

#[laravel::test(app = common::create)]
async fn queued_transcription_provider_options_are_recorded(_app: Application) {
    Transcription::fake(());

    Transcription::from_path("/path/to/audio.mp3").with_provider_options(json!({"prompt": "Laravel Forge and Vapor"})).queue().await.unwrap();

    Transcription::assert_queued(|prompt| prompt.provider_options.get("prompt") == Some(&json!("Laravel Forge and Vapor")));
}

#[laravel::test(app = common::create)]
async fn queued_transcription_timeout_is_recorded(_app: Application) {
    Transcription::fake(());

    Transcription::from_path("/path/to/audio.mp3").timeout(90).queue().await.unwrap();

    Transcription::assert_queued(|prompt| prompt.timeout == 90);
}

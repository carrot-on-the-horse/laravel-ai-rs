//! Ported from tests/Feature/TranscriptionFakeTest.php.
//!
//! Not ported: the queued transcription cases, which come with the queue port.

mod common;

use std::sync::atomic::{AtomicUsize, Ordering};

use laravel::testing::prelude::*;
use laravel_ai_rs::responses::data::Meta;
use laravel_ai_rs::transcription::{FakeTranscriptionResponse, TranscriptionResponse, TranscriptionSegment, TranscriptionUsage};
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

//! Ported from tests/Feature/AudioFakeTest.php.
//!
//! Skipped: "storing audio publicly passes public visibility to the disk", since the Rust
//! storage disks have no per-file visibility; and "audio can be generated from stringable macro"
//! and "stringable audio macro passes through options", since Rust has no `Str::toAudio()`
//! macro.
//!
//! PHP's `Queue::fake()` is `laravel::queue::fake()`, and a queued generation is dispatched when
//! the value `queue()` returns is awaited.

mod common;

use laravel::config::filesystems::{Filesystems, LocalDisk};
use laravel::testing::prelude::*;
use std::sync::{Arc, Mutex};

use laravel_ai_rs::agent::ProviderSelection;
use laravel_ai_rs::audio::{Audio, AudioResponse, FakeAudioResponse, GenerateAudio};
use laravel_ai_rs::responses::data::{Meta, Usage};
use laravel_ai_rs::{Error, Lab};

fn base64(bytes: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn audio_app() -> Application {
    common::configure()
        .with_config(|config, _| {
            config.section_mut::<Filesystems>().add_disk("audio", LocalDisk::new(std::env::temp_dir().join("ai-audio-fake")));
        })
        .create()
}

async fn invalid(text: &str) -> String {
    Audio::fake(());
    match Audio::of(text).generate().await {
        Err(Error::InvalidArgument(message)) => message,
        other => panic!("expected an invalid argument error, got {other:?}"),
    }
}

#[laravel::test(app = common::create)]
async fn audio_rejects_empty_text(_app: Application) {
    assert_eq!(invalid("").await, "Text content is required to generate audio.");
}

#[laravel::test(app = common::create)]
async fn audio_rejects_whitespace_only_text(_app: Application) {
    assert_eq!(invalid(" \t\n").await, "Text content is required to generate audio.");
}

#[laravel::test(app = common::create)]
async fn audio_can_be_faked(_app: Application) {
    Audio::fake(vec![
        FakeAudioResponse::from(base64("first-audio")),
        FakeAudioResponse::using(|prompt| base64(&format!("second-audio-{}", prompt.text))),
        AudioResponse::new(base64("third-audio"), Usage::default(), Meta::default(), None).into(),
    ]);

    assert_eq!(Audio::of("First text").generate().await.unwrap().audio, base64("first-audio"));
    assert_eq!(Audio::of("Second text").generate().await.unwrap().audio, base64("second-audio-Second text"));
    assert_eq!(Audio::of("Third text").generate().await.unwrap().audio, base64("third-audio"));

    Audio::assert_generated(|prompt| prompt.text == "First text");
    Audio::assert_not_generated(|prompt| prompt.text == "Missing text");

    Audio::assert_generated(|prompt| prompt.text == "First text");
}

#[laravel::test(app = common::create)]
async fn can_assert_no_audio_was_generated(_app: Application) {
    Audio::fake(());

    Audio::assert_nothing_generated();
}

#[laravel::test(app = common::create)]
async fn audio_can_be_faked_with_no_predefined_responses(_app: Application) {
    Audio::fake(());

    assert_eq!(Audio::of("First text").generate().await.unwrap().audio, base64("fake-audio-content"));
    assert_eq!(Audio::of("Second text").generate().await.unwrap().audio, base64("fake-audio-content"));
}

#[laravel::test(app = common::create)]
async fn audio_can_be_faked_with_a_single_closure_that_is_invoked_for_every_generation(_app: Application) {
    Audio::fake(FakeAudioResponse::using(|prompt| base64(&format!("audio-for-{}", prompt.text))));

    assert_eq!(Audio::of("First text").generate().await.unwrap().audio, base64("audio-for-First text"));
    assert_eq!(Audio::of("Second text").generate().await.unwrap().audio, base64("audio-for-Second text"));
}

#[laravel::test(app = common::create)]
async fn audio_timeout_defaults_to_sdk_fallback(_app: Application) {
    Audio::fake(());

    Audio::of("Hello world").generate().await.unwrap();

    Audio::assert_generated(|prompt| prompt.timeout == 30);
}

#[laravel::test(app = common::create)]
async fn fake_audio_closure_receives_timeout(_app: Application) {
    Audio::fake(FakeAudioResponse::using(|prompt| {
        assert_eq!(prompt.timeout, 45);
        base64(&format!("audio-for-{}", prompt.text))
    }));

    Audio::of("Hello world").timeout(45).generate().await.unwrap();
}

#[laravel::test(app = common::create)]
async fn audio_can_prevent_stray_generations(_app: Application) {
    Audio::fake(()).prevent_stray_audio();

    assert!(matches!(Audio::of("First text").generate().await, Err(Error::Runtime(_))));
}

#[laravel::test(app = common::create)]
async fn fake_closures_can_throw_exceptions(_app: Application) {
    Audio::fake(FakeAudioResponse::try_using(|_| Err::<String, _>(Error::Runtime("Something went wrong".into()))));

    let error = Audio::of("Test text").generate().await.unwrap_err();
    assert_eq!(error.to_string(), "Something went wrong");
}

#[laravel::test(app = common::create)]
async fn audio_voice_and_instructions_are_recorded(_app: Application) {
    Audio::fake(());

    Audio::of("Hello world").voice("alloy").instructions("Speak slowly").generate().await.unwrap();

    Audio::assert_generated(|prompt| {
        prompt.text == "Hello world" && prompt.voice == "alloy" && prompt.instructions.as_deref() == Some("Speak slowly")
    });
}

#[laravel::test(app = audio_app)]
async fn audio_is_stored_under_a_random_name_derived_from_its_mime_type(_app: Application) {
    let disk = laravel::storage::fake("audio").unwrap();

    let response = |bytes: &str, mime: Option<&str>| AudioResponse::new(base64(bytes), Usage::default(), Meta::default(), mime);
    Audio::fake(vec![
        response("wav-bytes", Some("audio/wav")),
        response("alias-bytes", Some("audio/x-wav")),
        response("mp3-bytes", None),
        response("pcm-bytes", Some("audio/pcm")),
    ]);

    let wav = Audio::of("First text").generate().await.unwrap().store("generated", Some("audio")).await.unwrap();
    let alias = Audio::of("Second text").generate().await.unwrap().store("generated", Some("audio")).await.unwrap();
    let default = Audio::of("Third text").generate().await.unwrap().store("generated", Some("audio")).await.unwrap();
    let pcm = Audio::of("Fourth text").generate().await.unwrap().store("generated", Some("audio")).await.unwrap();

    assert!(wav.starts_with("generated/"));
    assert!(wav.ends_with(".wav"));
    assert!(alias.ends_with(".wav"));
    assert!(default.ends_with(".mp3"));
    assert!(pcm.ends_with(".pcm"));
    assert_eq!(disk.get(&wav).await.unwrap().as_ref(), b"wav-bytes");
    assert_eq!(disk.get(&default).await.unwrap().as_ref(), b"mp3-bytes");
}

#[laravel::test(app = audio_app)]
async fn audio_can_be_stored_under_an_explicit_path_and_name(_app: Application) {
    let disk = laravel::storage::fake("audio").unwrap();

    Audio::fake(vec![base64("raw-bytes")]);

    let response = Audio::of("Hello world").generate().await.unwrap();

    assert_eq!(response.store_as("generated", Some("hello.mp3"), Some("audio")).await.unwrap(), "generated/hello.mp3");
    assert_eq!(response.store_as("hello.mp3", None, Some("audio")).await.unwrap(), "hello.mp3");
    assert_eq!(disk.get("generated/hello.mp3").await.unwrap().as_ref(), b"raw-bytes");
    assert_eq!(disk.get("hello.mp3").await.unwrap().as_ref(), b"raw-bytes");
}

#[laravel::test(app = common::create)]
async fn generate_accepts_ai_provider_enum(_app: Application) {
    Audio::fake(());

    Audio::of("Enum audio").provider(Lab::OpenAI).generate().await.unwrap();

    Audio::assert_generated(|prompt| prompt.text == "Enum audio");
}

#[laravel::test(app = common::create)]
async fn queued_audio_can_be_faked(_app: Application) {
    Audio::fake(());

    Audio::of("First text").queue().await.unwrap();

    Audio::assert_queued(|prompt| prompt.text == "First text");
    Audio::assert_not_queued(|prompt| prompt.contains("Second text"));

    Audio::assert_queued(|prompt| prompt.text == "First text");

    Audio::assert_not_queued(|prompt| prompt.text == "Second text");
}

#[laravel::test(app = common::create)]
async fn queued_audio_can_be_faked_and_then_callback_is_executed(_app: Application) {
    Audio::fake(vec![FakeAudioResponse::from(base64("audio"))]);
    let received: Arc<Mutex<Option<AudioResponse>>> = Arc::default();
    let slot = received.clone();

    Audio::of("First text").queue().then(move |response| *slot.lock().unwrap() = Some(response.clone())).await.unwrap();

    Audio::assert_queued(|prompt| prompt.text == "First text");

    let response = received.lock().unwrap().take().expect("then() callback was never invoked");
    assert_eq!(response.audio, base64("audio"));
}

#[laravel::test(app = common::create)]
async fn queued_audio_can_be_faked_and_then_callback_is_not_executed_if_queue_is_faked(_app: Application) {
    Audio::fake(vec![FakeAudioResponse::from(base64("audio"))]);
    let queue = laravel::queue::fake();
    let received: Arc<Mutex<Option<AudioResponse>>> = Arc::default();
    let slot = received.clone();

    Audio::of("First text").queue().then(move |response| *slot.lock().unwrap() = Some(response.clone())).await.unwrap();

    Audio::assert_queued(|prompt| prompt.text == "First text");

    assert!(received.lock().unwrap().is_none());

    queue.assert_pushed::<GenerateAudio>();
}

#[laravel::test(app = common::create)]
async fn can_assert_no_audio_was_queued(_app: Application) {
    Audio::fake(());

    Audio::assert_nothing_queued();
}

#[laravel::test(app = common::create)]
async fn queued_audio_accepts_ai_provider_enum(_app: Application) {
    Audio::fake(());

    Audio::of("Queued enum audio").provider(Lab::ElevenLabs).queue().await.unwrap();

    Audio::assert_queued(|prompt| prompt.text == "Queued enum audio" && prompt.provider == Some(ProviderSelection::from(Lab::ElevenLabs)));
}

#[laravel::test(app = common::create)]
async fn queued_audio_voice_and_instructions_are_recorded(_app: Application) {
    Audio::fake(());

    Audio::of("Hello world").male().instructions("Speak quickly").queue().await.unwrap();

    Audio::assert_queued(|prompt| {
        prompt.text == "Hello world" && prompt.voice == "default-male" && prompt.instructions.as_deref() == Some("Speak quickly")
    });
}

#[laravel::test(app = common::create)]
async fn queued_audio_timeout_is_recorded(_app: Application) {
    Audio::fake(());

    Audio::of("Hello world").timeout(90).queue().await.unwrap();

    Audio::assert_queued(|prompt| prompt.timeout == 90 && prompt.contains("Hello world"));
}

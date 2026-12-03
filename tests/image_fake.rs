//! Ported from tests/Feature/ImageFakeTest.php.
//!
//! Skipped: "storing an image publicly passes public visibility to the disk", since the Rust
//! storage disks have no per-file visibility.
//!
//! PHP's `Queue::fake()` is `laravel::queue::fake()`, and a queued generation is dispatched when
//! the value `queue()` returns is awaited.

mod common;

use laravel::config::filesystems::{Filesystems, LocalDisk};
use laravel::testing::prelude::*;
use std::sync::{Arc, Mutex};

use laravel_ai_rs::agent::ProviderSelection;
use laravel_ai_rs::image::{FakeImageResponse, GenerateImage, GeneratedImage, Image, ImageResponse, ImageUsage};
use laravel_ai_rs::responses::data::Meta;
use laravel_ai_rs::{Error, Lab};

fn base64(bytes: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

fn images_app() -> Application {
    common::configure()
        .with_config(|config, _| {
            config.section_mut::<Filesystems>().add_disk("images", LocalDisk::new(std::env::temp_dir().join("ai-image-fake")));
        })
        .create()
}

async fn invalid(prompt: &str) -> String {
    Image::fake(());
    match Image::of(prompt).generate().await {
        Err(Error::InvalidArgument(message)) => message,
        other => panic!("expected an invalid argument error, got {:?}", other.map(|r| r.len())),
    }
}

#[laravel::test(app = common::create)]
async fn image_rejects_empty_prompt(_app: Application) {
    assert_eq!(invalid("").await, "A prompt is required to generate an image.");
}

#[laravel::test(app = common::create)]
async fn image_rejects_whitespace_only_prompt(_app: Application) {
    assert_eq!(invalid("   ").await, "A prompt is required to generate an image.");
}

#[laravel::test(app = common::create)]
async fn images_can_be_faked(_app: Application) {
    Image::fake(vec![
        FakeImageResponse::from(base64("first-image")),
        FakeImageResponse::using(|prompt| base64(&format!("second-image-{}", prompt.prompt))),
        ImageResponse::new(vec![GeneratedImage::new(base64("third-image"), None)], ImageUsage::default(), Meta::default()).into(),
    ]);

    let response = Image::of("First prompt").generate().await.unwrap();
    assert_eq!(response.first_image().unwrap().image, base64("first-image"));

    let response = Image::of("Second prompt").generate().await.unwrap();
    assert_eq!(response.first_image().unwrap().image, base64("second-image-Second prompt"));

    let response = Image::of("Third prompt").generate().await.unwrap();
    assert_eq!(response.first_image().unwrap().image, base64("third-image"));

    Image::assert_generated(|prompt| prompt.prompt == "First prompt");
    Image::assert_not_generated(|prompt| prompt.prompt == "Missing prompt");

    Image::assert_generated(|prompt| prompt.prompt == "First prompt");
}

#[laravel::test(app = common::create)]
async fn can_assert_no_images_were_generated(_app: Application) {
    Image::fake(());

    Image::assert_nothing_generated();
}

#[laravel::test(app = common::create)]
async fn images_can_be_faked_with_no_predefined_responses(_app: Application) {
    Image::fake(());

    let response = Image::of("First prompt").generate().await.unwrap();
    assert_eq!(response.first_image().unwrap().image, base64("fake-image-content"));

    let response = Image::of("Second prompt").generate().await.unwrap();
    assert_eq!(response.first_image().unwrap().image, base64("fake-image-content"));
}

#[laravel::test(app = common::create)]
async fn images_can_be_faked_with_a_single_closure_that_is_invoked_for_every_generation(_app: Application) {
    Image::fake(FakeImageResponse::using(|prompt| base64(&format!("image-for-{}", prompt.prompt))));

    let response = Image::of("First prompt").generate().await.unwrap();
    assert_eq!(response.first_image().unwrap().image, base64("image-for-First prompt"));

    let response = Image::of("Second prompt").generate().await.unwrap();
    assert_eq!(response.first_image().unwrap().image, base64("image-for-Second prompt"));
}

#[laravel::test(app = common::create)]
async fn images_can_prevent_stray_generations(_app: Application) {
    Image::fake(()).prevent_stray_images();

    assert!(matches!(Image::of("First prompt").generate().await, Err(Error::Runtime(_))));
}

#[laravel::test(app = common::create)]
async fn fake_closures_can_throw_exceptions(_app: Application) {
    Image::fake(FakeImageResponse::try_using(|_| Err::<String, _>(Error::Runtime("Something went wrong".into()))));

    match Image::of("Test prompt").generate().await {
        Err(error) => assert_eq!(error.to_string(), "Something went wrong"),
        Ok(_) => panic!("expected the fake closure's error"),
    }
}

#[laravel::test(app = common::create)]
async fn image_size_and_quality_are_recorded(_app: Application) {
    Image::fake(());

    Image::of("A sunset").square().quality("high").generate().await.unwrap();

    Image::assert_generated(|prompt| {
        prompt.prompt == "A sunset" && prompt.size.as_deref() == Some("1:1") && prompt.quality.as_deref() == Some("high")
    });
}

#[laravel::test(app = common::create)]
async fn image_portrait_aspect_ratio_is_recorded(_app: Application) {
    Image::fake(());

    Image::of("A sunset").portrait().generate().await.unwrap();

    Image::assert_generated(|prompt| prompt.prompt == "A sunset" && prompt.size.as_deref() == Some("2:3"));
}

#[laravel::test(app = common::create)]
async fn image_custom_size_is_recorded(_app: Application) {
    Image::fake(());

    Image::of("A sunset").size("16:9").generate().await.unwrap();

    Image::assert_generated(|prompt| prompt.prompt == "A sunset" && prompt.size.as_deref() == Some("16:9"));
}

#[laravel::test(app = images_app)]
async fn image_is_stored_under_a_random_name_derived_from_its_mime_type(_app: Application) {
    let disk = laravel::storage::fake("images").unwrap();

    Image::fake(vec![ImageResponse::new(
        vec![GeneratedImage::new(base64("raw-bytes"), Some("image/jpeg"))],
        ImageUsage::default(),
        Meta::default(),
    )]);

    let path = Image::of("A sunset").generate().await.unwrap().store("generated", Some("images")).await.unwrap();

    assert!(path.starts_with("generated/"));
    assert!(path.ends_with(".jpg"));
    assert_eq!(disk.get(&path).await.unwrap().as_ref(), b"raw-bytes");
}

#[laravel::test(app = images_app)]
async fn image_can_be_stored_under_an_explicit_path_and_name(_app: Application) {
    let disk = laravel::storage::fake("images").unwrap();

    Image::fake(vec![base64("raw-bytes")]);

    let response = Image::of("A sunset").generate().await.unwrap();

    assert_eq!(response.store_as("generated", Some("sunset.png"), Some("images")).await.unwrap(), "generated/sunset.png");
    assert_eq!(response.store_as("sunset.png", None, Some("images")).await.unwrap(), "sunset.png");
    assert_eq!(disk.get("generated/sunset.png").await.unwrap().as_ref(), b"raw-bytes");
    assert_eq!(disk.get("sunset.png").await.unwrap().as_ref(), b"raw-bytes");
}

#[laravel::test(app = common::create)]
async fn generate_accepts_ai_provider_enum(_app: Application) {
    Image::fake(());

    Image::of("Enum image").provider(Lab::Gemini).generate().await.unwrap();

    Image::assert_generated(|prompt| prompt.prompt == "Enum image");
}

#[laravel::test(app = common::create)]
async fn image_timeout_is_recorded_for_generated_and_queued_prompts(_app: Application) {
    Image::fake(());

    Image::of("First prompt").timeout(45).generate().await.unwrap();
    Image::of("Second prompt").timeout(90).queue().await.unwrap();

    Image::assert_generated(|prompt| prompt.timeout == Some(45));
    Image::assert_queued(|prompt| prompt.timeout == Some(90));
}

#[laravel::test(app = common::create)]
async fn queued_images_can_be_faked(_app: Application) {
    Image::fake(());

    Image::of("First prompt").queue().await.unwrap();

    Image::assert_queued(|prompt| prompt.prompt == "First prompt");
    Image::assert_not_queued(|prompt| prompt.contains("Second prompt"));

    Image::assert_queued(|prompt| prompt.prompt == "First prompt");

    Image::assert_not_queued(|prompt| prompt.prompt == "Second prompt");
}

#[laravel::test(app = common::create)]
async fn queued_images_can_be_faked_and_then_callback_is_executed(_app: Application) {
    Image::fake(vec![FakeImageResponse::from(base64("image"))]);
    let received: Arc<Mutex<Option<ImageResponse>>> = Arc::default();
    let slot = received.clone();

    Image::of("First prompt").queue().then(move |response| *slot.lock().unwrap() = Some(response.clone())).await.unwrap();

    Image::assert_queued(|prompt| prompt.prompt == "First prompt");

    let response = received.lock().unwrap().take().expect("then() callback was never invoked");
    assert_eq!(response.first_image().unwrap().image, base64("image"));
}

#[laravel::test(app = common::create)]
async fn queued_images_can_be_faked_and_then_callback_is_not_executed_if_queue_is_faked(_app: Application) {
    Image::fake(vec![FakeImageResponse::from(base64("image"))]);
    let queue = laravel::queue::fake();
    let received: Arc<Mutex<Option<ImageResponse>>> = Arc::default();
    let slot = received.clone();

    Image::of("First prompt").queue().then(move |response| *slot.lock().unwrap() = Some(response.clone())).await.unwrap();

    Image::assert_queued(|prompt| prompt.prompt == "First prompt");

    assert!(received.lock().unwrap().is_none());

    queue.assert_pushed::<GenerateImage>();
}

#[laravel::test(app = common::create)]
async fn can_assert_no_images_were_queued(_app: Application) {
    Image::fake(());

    Image::assert_nothing_queued();
}

#[laravel::test(app = common::create)]
async fn queued_image_accepts_ai_provider_enum(_app: Application) {
    Image::fake(());

    Image::of("Queued enum image").provider(Lab::OpenAI).queue().await.unwrap();

    Image::assert_queued(|prompt| prompt.prompt == "Queued enum image" && prompt.provider == Some(ProviderSelection::from(Lab::OpenAI)));
}

#[laravel::test(app = common::create)]
async fn queued_image_size_and_quality_are_recorded(_app: Application) {
    Image::fake(());

    Image::of("A sunset").landscape().quality("low").queue().await.unwrap();

    Image::assert_queued(|prompt| prompt.prompt == "A sunset" && prompt.size.as_deref() == Some("3:2") && prompt.quality.as_deref() == Some("low"));
}

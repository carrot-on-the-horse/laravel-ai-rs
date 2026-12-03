//! Ported from tests/Feature/EmbeddingsFakeTest.php.
//!
//! Skipped: "embeddings reject associative input array", "embeddings reject non-string inputs"
//! and "cached embeddings reject unsupported input types with an invalid argument exception".
//! Inputs are a list of `EmbeddingInput`, a string or a file, so the Rust types rule out the
//! inputs these tests pass.
//!
//! PHP's `Queue::fake()` is `laravel::queue::fake()`, and a queued generation is dispatched when
//! the value `queue()` returns is awaited.

mod common;

use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicUsize, Ordering};

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::agent::ProviderSelection;
use laravel_ai_rs::embeddings::{EmbeddingInput, EmbeddingsPrompt, EmbeddingsResponse, FakeEmbeddingResponses, GenerateEmbeddings};
use laravel_ai_rs::files::{Audio, Document, Image, Video};
use laravel_ai_rs::{Embeddings, Error, Lab};

fn base64(bytes: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

async fn invalid(inputs: Vec<EmbeddingInput>) -> String {
    Embeddings::fake(());
    match Embeddings::of(inputs).generate().await {
        Err(Error::InvalidArgument(message)) => message,
        other => panic!("expected an invalid argument error, got {other:?}"),
    }
}

#[laravel::test(app = common::create)]
async fn embeddings_reject_empty_input_list(_app: Application) {
    assert_eq!(invalid(vec![]).await, "At least one input is required to generate embeddings.");
}

#[laravel::test(app = common::create)]
async fn embeddings_reject_blank_string_inputs(_app: Application) {
    assert_eq!(invalid(vec!["".into()]).await, "The input at index 0 must be a non-blank string.");
}

#[laravel::test(app = common::create)]
async fn embeddings_reject_whitespace_only_string_inputs(_app: Application) {
    assert_eq!(invalid(vec![" \t\n".into()]).await, "The input at index 0 must be a non-blank string.");
}

#[laravel::test(app = common::create)]
async fn embeddings_report_the_offending_index_for_blank_inputs(_app: Application) {
    assert_eq!(invalid(vec!["valid".into(), "also valid".into(), "".into()]).await, "The input at index 2 must be a non-blank string.");
}

// generating embeddings

#[laravel::test(app = common::create)]
async fn can_fake_embeddings(_app: Application) {
    Embeddings::fake(());

    let response = Embeddings::of(["Hello world"]).generate().await.unwrap();

    assert_eq!(response.len(), 1);
    assert_eq!(response.first().len(), 1536);
}

#[laravel::test(app = common::create)]
async fn can_fake_embeddings_with_custom_dimensions(_app: Application) {
    Embeddings::fake(());

    let response = Embeddings::of(["Hello world"]).dimensions(512).generate().await.unwrap();

    assert_eq!(response.len(), 1);
    assert_eq!(response.first().len(), 512);
}

#[laravel::test(app = common::create)]
async fn can_fake_embeddings_with_multiple_inputs(_app: Application) {
    Embeddings::fake(());

    let response = Embeddings::of(["Hello", "World", "Test"]).generate().await.unwrap();

    assert_eq!(response.len(), 3);
}

#[laravel::test(app = common::create)]
async fn can_iterate_over_response(_app: Application) {
    Embeddings::fake(vec![vec![vec![0.1; 3], vec![0.2; 3]]]);

    let response = Embeddings::of(["Hello", "World"]).dimensions(3).generate().await.unwrap();

    let embeddings: Vec<Vec<f64>> = response.into_iter().collect();
    assert_eq!(embeddings, [vec![0.1; 3], vec![0.2; 3]]);
}

async fn fake_file(file: laravel_ai_rs::files::File) {
    Embeddings::fake(());

    let response = Embeddings::of([file]).generate().await.unwrap();

    assert_eq!(response.len(), 1);
}

#[laravel::test(app = common::create)]
async fn can_fake_embeddings_with_image_input(_app: Application) {
    fake_file(Image::from_base64(base64("image-bytes"), Some("image/png"))).await;
}

#[laravel::test(app = common::create)]
async fn can_fake_embeddings_with_audio_input(_app: Application) {
    fake_file(Audio::from_base64(base64("audio-bytes"), Some("audio/mpeg"))).await;
}

#[laravel::test(app = common::create)]
async fn can_fake_embeddings_with_document_input(_app: Application) {
    fake_file(Document::from_base64(base64("%PDF-1.4 fake"), Some("application/pdf"))).await;
}

#[laravel::test(app = common::create)]
async fn can_fake_embeddings_with_video_input(_app: Application) {
    fake_file(Video::from_base64(base64("video-bytes"), Some("video/mp4"))).await;
}

#[laravel::test(app = common::create)]
async fn non_text_embeddings_inputs_are_rejected_by_text_only_providers(_app: Application) {
    let error = Embeddings::of([Image::from_base64(base64("image-bytes"), Some("image/png"))]).provider("openai").generate().await.unwrap_err();

    assert!(matches!(&error, Error::InvalidArgument(m) if m == "Provider [openai] only supports text embeddings inputs."), "{error:?}");
}

#[laravel::test(app = common::create)]
async fn can_fake_embeddings_with_custom_response(_app: Application) {
    let custom = vec![0.5; 100];
    Embeddings::fake(vec![vec![custom.clone()]]);

    let response = Embeddings::of(["Hello world"]).dimensions(100).generate().await.unwrap();

    assert_eq!(response.first(), custom.as_slice());
}

#[laravel::test(app = common::create)]
async fn can_fake_embeddings_with_closure(_app: Application) {
    Embeddings::fake(FakeEmbeddingResponses::using(|prompt: &EmbeddingsPrompt| {
        prompt.inputs.iter().map(|_| vec![0.1; prompt.dimensions as usize]).collect::<Vec<_>>()
    }));

    let response = Embeddings::of(["Hello", "World"]).dimensions(256).generate().await.unwrap();

    assert_eq!(response.len(), 2);
    assert_eq!(response.first().len(), 256);
}

#[laravel::test(app = common::create)]
async fn embeddings_timeout_defaults_to_sdk_fallback(_app: Application) {
    Embeddings::fake(());

    Embeddings::of(["Hello world"]).generate().await.unwrap();

    Embeddings::assert_generated(|prompt| prompt.timeout == 30);
}

#[laravel::test(app = common::create)]
async fn fake_embeddings_closure_receives_timeout(_app: Application) {
    let seen = Arc::new(AtomicUsize::new(0));
    let recorded = seen.clone();
    Embeddings::fake(FakeEmbeddingResponses::using(move |prompt: &EmbeddingsPrompt| {
        recorded.store(prompt.timeout as usize, Ordering::SeqCst);
        prompt.inputs.iter().map(|_| vec![0.1; prompt.dimensions as usize]).collect::<Vec<_>>()
    }));

    Embeddings::of(["Hello world"]).timeout(45).generate().await.unwrap();

    assert_eq!(seen.load(Ordering::SeqCst), 45);
}

#[laravel::test(app = common::create)]
async fn fake_embeddings_prompt_carries_provider_options(_app: Application) {
    Embeddings::fake(());

    Embeddings::of(["Hello"]).with_provider_options(serde_json::json!({"input_type": "search_query"})).generate().await.unwrap();

    Embeddings::assert_generated(|prompt| serde_json::Value::Object(prompt.provider_options.clone()) == serde_json::json!({"input_type": "search_query"}));
}

#[laravel::test]
async fn fake_embeddings_are_normalized() {
    let embedding = Embeddings::fake_embedding(100);

    assert_eq!(embedding.len(), 100);
    let magnitude = embedding.iter().map(|v| v * v).sum::<f64>().sqrt();
    assert!((magnitude - 1.0).abs() < 0.0001, "{magnitude}");
}

#[laravel::test(app = common::create)]
async fn can_prevent_stray_embeddings_generations(_app: Application) {
    Embeddings::fake(()).prevent_stray_embeddings();

    let error = Embeddings::of(["Hello world"]).generate().await.unwrap_err();

    assert!(matches!(error, Error::Runtime(_)), "{error:?}");
}

// assertions

#[laravel::test(app = common::create)]
async fn can_assert_embeddings_generated(_app: Application) {
    Embeddings::fake(());

    Embeddings::of(["Hello world"]).generate().await.unwrap();

    Embeddings::assert_generated(|prompt| prompt.has_input("Hello world"));
}

#[laravel::test(app = common::create)]
async fn can_assert_embeddings_not_generated(_app: Application) {
    Embeddings::fake(());

    Embeddings::of(["Hello world"]).generate().await.unwrap();

    Embeddings::assert_not_generated(|prompt| prompt.has_input("Goodbye"));
}

#[laravel::test(app = common::create)]
async fn can_assert_nothing_generated(_app: Application) {
    Embeddings::fake(());

    Embeddings::assert_nothing_generated();
}

#[laravel::test(app = common::create)]
async fn contains_ignores_non_text_inputs(_app: Application) {
    Embeddings::fake(());

    Embeddings::of([Image::from_base64(base64("image-bytes"), Some("image/png"))]).generate().await.unwrap();

    Embeddings::assert_generated(|prompt| !prompt.contains("Hello"));
}

#[laravel::test(app = common::create)]
async fn cached_embeddings_with_media_inputs_use_content_hashes(_app: Application) {
    let path = std::env::temp_dir().join(format!("ai-embedding-{}", laravel_ai_rs::support::uuid()));
    std::fs::write(&path, "first-version").unwrap();

    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    Embeddings::fake(FakeEmbeddingResponses::using(move |prompt: &EmbeddingsPrompt| {
        counter.fetch_add(1, Ordering::SeqCst);
        prompt.inputs.iter().map(|_| vec![0.1; prompt.dimensions as usize]).collect::<Vec<_>>()
    }));

    let request = async || Embeddings::of([Document::from_path(&path)]).cache(Some(60), None).generate().await.unwrap();
    request().await;
    request().await;
    std::fs::write(&path, "second-version").unwrap();
    request().await;
    let _ = std::fs::remove_file(&path);

    assert_eq!(calls.load(Ordering::SeqCst), 2);
}

#[laravel::test(app = common::create)]
async fn cached_remote_embeddings_do_not_fetch_remote_metadata(_app: Application) {
    let http = client::fake().prevent_stray_requests();
    let calls = Arc::new(AtomicUsize::new(0));
    let counter = calls.clone();
    Embeddings::fake(FakeEmbeddingResponses::using(move |_: &EmbeddingsPrompt| {
        counter.fetch_add(1, Ordering::SeqCst);
        vec![vec![0.1; 100]]
    }));

    let request = async || Embeddings::of([Document::from_url("https://example.com/manual.pdf")]).cache(Some(60), None).generate().await.unwrap();
    request().await;
    request().await;

    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(http.sent().is_empty());
}

// provider enum support

#[laravel::test(app = common::create)]
async fn generate_accepts_ai_provider_enum(_app: Application) {
    Embeddings::fake(());

    Embeddings::of(["Enum test"]).provider(Lab::OpenAI).generate().await.unwrap();

    Embeddings::assert_generated(|prompt| prompt.has_input("Enum test"));
}

#[laravel::test(app = common::create)]
async fn fake_queued_embeddings_prompt_carries_provider_options(_app: Application) {
    Embeddings::fake(());

    Embeddings::of(["Hello"]).with_provider_options(serde_json::json!({"input_type": "search_query"})).queue().await.unwrap();

    Embeddings::assert_queued(|prompt| serde_json::Value::Object(prompt.provider_options.clone()) == serde_json::json!({"input_type": "search_query"}));
}

#[laravel::test(app = common::create)]
async fn queued_embeddings_can_be_faked(_app: Application) {
    Embeddings::fake(());

    Embeddings::of(["Hello world"]).queue().await.unwrap();

    Embeddings::assert_queued(|prompt| prompt.contains("Hello"));
    Embeddings::assert_not_queued(|prompt| prompt.contains("Goodbye"));

    Embeddings::assert_queued(|prompt| prompt.has_input("Hello world"));

    Embeddings::assert_not_queued(|prompt| prompt.has_input("Goodbye"));
}

#[laravel::test(app = common::create)]
async fn queued_contains_ignores_non_text_inputs(_app: Application) {
    Embeddings::fake(());

    Embeddings::of([Video::from_base64(base64("video-bytes"), Some("video/mp4"))]).queue().await.unwrap();

    Embeddings::assert_queued(|prompt| !prompt.contains("Hello"));
}

#[laravel::test(app = common::create)]
async fn queued_embeddings_can_be_faked_and_then_callback_is_executed(_app: Application) {
    Embeddings::fake(vec![vec![vec![0.1; 3], vec![0.2; 3]]]);
    let received: Arc<Mutex<Option<EmbeddingsResponse>>> = Arc::default();
    let slot = received.clone();

    Embeddings::of(["Hello world"]).queue().then(move |response| *slot.lock().unwrap() = Some(response.clone())).await.unwrap();

    Embeddings::assert_queued(|prompt| prompt.contains("Hello"));

    let response = received.lock().unwrap().take().expect("then() callback was never invoked");
    assert_eq!(response.embeddings, vec![vec![0.1; 3], vec![0.2; 3]]);
}

#[laravel::test(app = common::create)]
async fn queued_embeddings_can_be_faked_and_then_callback_is_not_executed_if_queue_is_faked(_app: Application) {
    Embeddings::fake(vec![vec![vec![0.1; 3], vec![0.2; 3]]]);
    let queue = laravel::queue::fake();
    let received: Arc<Mutex<Option<EmbeddingsResponse>>> = Arc::default();
    let slot = received.clone();

    Embeddings::of(["Hello world"]).queue().then(move |response| *slot.lock().unwrap() = Some(response.clone())).await.unwrap();

    Embeddings::assert_queued(|prompt| prompt.contains("Hello"));

    assert!(received.lock().unwrap().is_none());

    queue.assert_pushed::<GenerateEmbeddings>();
}

#[laravel::test(app = common::create)]
async fn can_assert_no_embeddings_were_queued(_app: Application) {
    Embeddings::fake(());

    Embeddings::assert_nothing_queued();
}

#[laravel::test(app = common::create)]
async fn queued_embeddings_dimensions_are_recorded(_app: Application) {
    Embeddings::fake(());

    Embeddings::of(["Hello world"]).dimensions(256).queue().await.unwrap();

    Embeddings::assert_queued(|prompt| prompt.dimensions == Some(256) && prompt.count() == 1);
}

#[laravel::test(app = common::create)]
async fn queued_embeddings_timeout_is_recorded(_app: Application) {
    Embeddings::fake(());

    Embeddings::of(["Hello world"]).timeout(90).queue().await.unwrap();

    Embeddings::assert_queued(|prompt| prompt.timeout == 90 && prompt.count() == 1);
}

#[laravel::test(app = common::create)]
async fn queued_embeddings_accept_ai_provider_enum(_app: Application) {
    Embeddings::fake(());

    Embeddings::of(["Queued enum"]).provider(Lab::Gemini).queue().await.unwrap();

    Embeddings::assert_queued(|prompt| prompt.contains("Queued enum") && prompt.provider == Some(ProviderSelection::from(Lab::Gemini)));
}

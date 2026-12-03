//! Ported from tests/Feature/OperationEventsTest.php.
//!
//! Each dataset is a loop over its operations. The fakes here can't throw, so a failing
//! attempt is a real provider answering with an HTTP 500 (or 429) through the HTTP fake.
//! Failure events carry a `Failure` describing the error where PHP carries the exception, so
//! "rethrow the original exception" checks the returned error is the one the event describes.

mod common;

use laravel::event;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::classification::Question;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::events::{
    AudioFailed, ClassificationFailed, Classifying, EmbeddingsFailed, EmbeddingsGenerated, GeneratingAudio, GeneratingEmbeddings,
    GeneratingImage, GeneratingTranscription, ImageFailed, Reranking as RerankingEvent, RerankingFailed, TranscriptionFailed,
};
use laravel_ai_rs::{Audio, Classification, Embeddings, Error, Image, Reranking, Transcription};
use serde_json::json;
use std::sync::Arc;

fn app() -> Application {
    common::configure()
        .with_config(|config, _| {
            let ai = config.section_mut::<AiConfig>();
            for provider in ["openai", "gemini", "cohere", "typesafe"] {
                ai.provider_mut(provider).insert("key".into(), "test-key".into());
            }
        })
        .create()
}

fn audio() -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode("audio")
}

/// Run `$invoke` and check one starting event and one failure event describe the same attempt
/// and the error it returned.
macro_rules! assert_failure_reported {
    ($events:expr, $starting:ty, $failed:ty, $invoke:expr) => {{
        let error: Error = $invoke.await.expect_err(stringify!($failed));

        $events.assert_dispatched_times::<$starting>(1);
        $events.assert_dispatched_times::<$failed>(1);
        let started = $events.dispatched::<$starting>().remove(0);
        let failed = $events.dispatched::<$failed>().remove(0);
        assert_eq!(failed.invocation_id, started.invocation_id);
        assert!(Arc::ptr_eq(&failed.provider, &started.provider));
        assert_eq!(failed.model, started.model);
        assert_eq!(failed.prompt.model, started.prompt.model);
        assert_eq!(failed.failure.message, error.to_string());
    }};
}

#[laravel::test(app = app)]
async fn operation_failures_dispatch_an_event_and_rethrow_the_original_exception(_app: Application) {
    let events = event::fake();
    let _http = client::fake().with("*", client::response().status(500).json(json!({"error": {"message": "Provider failed."}})));

    assert_failure_reported!(events, GeneratingEmbeddings, EmbeddingsFailed, Embeddings::of(["Hello world"]).generate());
    assert_failure_reported!(events, GeneratingImage, ImageFailed, Image::of("A sunset").generate());
    assert_failure_reported!(events, GeneratingAudio, AudioFailed, Audio::of("Hello world").generate());
    assert_failure_reported!(events, GeneratingTranscription, TranscriptionFailed, Transcription::of(audio()).generate());
    assert_failure_reported!(events, RerankingEvent, RerankingFailed, Reranking::of(["Laravel is a framework"]).rerank("What is Laravel?"));
    assert_failure_reported!(
        events,
        Classifying,
        ClassificationFailed,
        Classification::of("Urgent request").question("urgent", Question::boolean("Is it urgent?")).classify()
    );
}

#[laravel::test(app = app)]
async fn successful_operations_do_not_dispatch_failure_events(_app: Application) {
    let events = event::fake();
    Embeddings::fake(());
    Image::fake(());
    Audio::fake(());
    Transcription::fake(());
    Reranking::fake(());
    Classification::fake(());

    Embeddings::of(["Hello world"]).generate().await.unwrap();
    Image::of("A sunset").generate().await.unwrap();
    Audio::of("Hello world").generate().await.unwrap();
    Transcription::of(audio()).generate().await.unwrap();
    Reranking::of(["Laravel is a framework"]).rerank("What is Laravel?").await.unwrap();
    Classification::of("Urgent request").question("urgent", Question::boolean("Is it urgent?")).classify().await.unwrap();

    events.assert_dispatched_times::<GeneratingEmbeddings>(1).assert_not_dispatched::<EmbeddingsFailed>();
    events.assert_dispatched_times::<GeneratingImage>(1).assert_not_dispatched::<ImageFailed>();
    events.assert_dispatched_times::<GeneratingAudio>(1).assert_not_dispatched::<AudioFailed>();
    events.assert_dispatched_times::<GeneratingTranscription>(1).assert_not_dispatched::<TranscriptionFailed>();
    events.assert_dispatched_times::<RerankingEvent>(1).assert_not_dispatched::<RerankingFailed>();
    events.assert_dispatched_times::<Classifying>(1).assert_not_dispatched::<ClassificationFailed>();
}

static FAILED: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

fn app_with_throwing_success_listener() -> Application {
    common::configure()
        .with_events(|events, _| {
            events.listen(|event: event::Event<EmbeddingsFailed>| async move { FAILED.lock().unwrap().push(event.invocation_id.clone()) });
            events.listen(|_: event::Event<EmbeddingsGenerated>| async { Err::<(), _>(laravel::Error::msg("Listener failed.")) });
        })
        .create()
}

#[laravel::test(app = app_with_throwing_success_listener)]
async fn a_throwing_success_listener_does_not_report_the_operation_as_failed(_app: Application) {
    Embeddings::fake(());

    let error = Embeddings::of(["Hello world"]).generate().await.unwrap_err();

    assert!(error.to_string().contains("Listener failed."), "{error}");
    assert!(FAILED.lock().unwrap().is_empty());
}

#[laravel::test(app = app)]
async fn a_recovered_failover_reports_only_the_attempt_that_failed(_app: Application) {
    let events = event::fake();
    let _http = client::fake()
        .with("api.openai.com/*", client::response().status(429).json(json!({"error": {"message": "Rate limited."}})))
        .with("generativelanguage.googleapis.com/*", client::response().json(json!({"embeddings": [{"values": [0.1, 0.2]}]})));

    let response = Embeddings::of(["Hello world"]).provider(["openai", "gemini"]).generate().await.unwrap();

    let attempts: Vec<String> = events.dispatched::<GeneratingEmbeddings>().iter().map(|e| e.invocation_id.clone()).collect();
    let [failed_attempt, recovered_attempt] = attempts.as_slice() else { panic!("expected two attempts, got {attempts:?}") };
    assert_eq!(response.embeddings, [[0.1, 0.2]]);
    events.assert_dispatched_times::<EmbeddingsFailed>(1);
    events.assert_dispatched_where::<EmbeddingsFailed>(|e| &e.invocation_id == failed_attempt);
    events.assert_dispatched_where::<EmbeddingsGenerated>(|e| &e.invocation_id == recovered_attempt);
}

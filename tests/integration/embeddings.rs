//! Ported from tests/Integration/EmbeddingsTest.php.
//!
//! "queued embeddings ... run end-to-end through a real queue driver": PHP pushes the job onto
//! the database queue and runs `queue:work --once`. Here the job goes through the testing
//! application's sync queue, which still serializes the job and runs it from its payload, with
//! the closure provider options resolved for the provider it runs on.

use crate::live::{self, EMBEDDING_PROVIDERS};
use laravel::event;
use laravel::testing::prelude::*;
use laravel_ai_rs::Embeddings;
use laravel_ai_rs::events::{EmbeddingsGenerated, GeneratingEmbeddings};
use serde_json::json;

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn embeddings_can_be_generated(_app: Application) {
    for (label, provider, dimensions) in live::rows(EMBEDDING_PROVIDERS, |row| row.1) {
        eprintln!("--- {label}");
        let events = event::fake();

        let response = Embeddings::of(["I love to watch Star Trek."]).provider(provider).await.unwrap();

        assert_eq!(response.embeddings[0].len(), dimensions as usize);
        assert_eq!(response.meta.provider.as_deref(), Some(provider));
        events.assert_dispatched_where::<GeneratingEmbeddings>(|event| event.prompt.timeout == 30);
        events.assert_dispatched_where::<EmbeddingsGenerated>(|event| event.prompt.timeout == 30);
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn embeddings_can_be_generated_with_custom_dimensions(_app: Application) {
    for (label, provider, _) in live::rows(EMBEDDING_PROVIDERS, |row| row.1) {
        eprintln!("--- {label}");

        let response = Embeddings::of(["test text"]).dimensions(256).provider(provider).await.unwrap();

        assert_eq!(response.embeddings[0].len(), 256);
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn queued_embeddings_with_closure_provider_options_run_end_to_end_through_a_real_queue_driver(_app: Application) {
    for (label, provider, dimensions) in live::rows(EMBEDDING_PROVIDERS, |row| row.1) {
        eprintln!("--- {label}");
        let events = event::fake();

        Embeddings::of(["I love to watch Star Trek."])
            .with_provider_options_using(|resolved| match resolved.driver() {
                "voyageai" => Some(json!({"input_type": "query"})),
                _ => None,
            })
            .provider(provider)
            .queue()
            .await
            .unwrap();

        events.assert_dispatched_where::<EmbeddingsGenerated>(|event| {
            event.response.meta.provider.as_deref() == Some(provider) && event.response.embeddings[0].len() == dimensions as usize
        });
    }
}

//! Ported from tests/Feature/EmbeddingsProviderOptionsTest.php.
//!
//! Skipped: "closure provider options survive queue serialization round-trip". A Rust closure
//! can't be serialized, so a queued generation keeps only flat provider options; closure
//! options are dropped when the job is queued.

mod common;

use std::sync::{Arc, Mutex};

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::Embeddings;
use laravel_ai_rs::config::AiConfig;
use serde_json::{Value, json};

fn app() -> Application {
    common::configure()
        .with_config(|config, _| {
            let ai = config.section_mut::<AiConfig>();
            ai.provider_mut("cohere").insert("key".into(), "test-key".into());
            ai.provider_mut("openai").insert("key".into(), "test-key".into());
        })
        .create()
}

fn cohere_response() -> FakeResponse {
    client::response().json(json!({"embeddings": {"float": [[0.1, 0.2, 0.3]]}, "meta": {"billed_units": {"input_tokens": 1}}}))
}

fn input_types(http: &client::HttpFake) -> Vec<Value> {
    http.sent().iter().map(|r| r.json::<Value>().unwrap_or_default()["input_type"].clone()).collect()
}

async fn cached_with(options: Value) {
    Embeddings::of(["Hello"])
        .cache(Some(3600), None)
        .with_provider_options(options)
        .provider("cohere")
        .model("embed-v4.0")
        .generate()
        .await
        .unwrap();
}

#[laravel::test(app = app)]
async fn cache_key_differs_by_provider_options_so_distinct_option_sets_do_not_collide(_app: Application) {
    let http = client::fake().with("api.cohere.com/*", cohere_response());

    cached_with(json!({"input_type": "search_document"})).await;
    cached_with(json!({"input_type": "search_query"})).await;

    assert_eq!(input_types(&http), [json!("search_document"), json!("search_query")]);
}

#[laravel::test(app = app)]
async fn cache_key_is_stable_for_the_same_provider_options(_app: Application) {
    let http = client::fake().with("api.cohere.com/*", cohere_response());

    cached_with(json!({"input_type": "search_query"})).await;
    cached_with(json!({"input_type": "search_query"})).await;

    assert_eq!(http.sent().len(), 1);
}

#[laravel::test(app = app)]
async fn cache_key_is_insensitive_to_provider_option_key_order(_app: Application) {
    let http = client::fake().with("api.cohere.com/*", cohere_response());

    cached_with(json!({"input_type": "search_query", "truncate": "END"})).await;
    cached_with(json!({"truncate": "END", "input_type": "search_query"})).await;

    assert_eq!(http.sent().len(), 1);
}

#[laravel::test(app = app)]
async fn closure_resolver_receives_the_resolved_provider_and_applies_per_provider_options(_app: Application) {
    let http = client::fake()
        .with("api.cohere.com/*", cohere_response())
        .with(
            "api.openai.com/*",
            client::response().json(json!({"object": "list", "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}], "usage": {"prompt_tokens": 1}})),
        );
    let seen = Arc::new(Mutex::new(Vec::new()));
    let record = seen.clone();

    Embeddings::of(["Hello"])
        .with_provider_options_using(move |provider| {
            record.lock().unwrap().push(provider.driver().to_string());
            Some(if provider.driver() == "cohere" { json!({"input_type": "search_query"}) } else { json!({"encoding_format": "base64"}) })
        })
        .provider("cohere")
        .model("embed-v4.0")
        .generate()
        .await
        .unwrap();

    assert_eq!(*seen.lock().unwrap(), ["cohere"]);
    assert_eq!(input_types(&http), [json!("search_query")]);
}

#[laravel::test(app = app)]
async fn closure_resolver_returning_null_is_treated_as_no_options(_app: Application) {
    let http = client::fake().with("api.cohere.com/*", cohere_response());

    Embeddings::of(["Hello"]).with_provider_options_using(|_| None).provider("cohere").model("embed-v4.0").generate().await.unwrap();

    assert_eq!(input_types(&http), [json!("search_document")]);
}

#[laravel::test(app = app)]
async fn closure_provider_options_are_not_recorded_on_the_queued_prompt_fake(_app: Application) {
    Embeddings::fake(());

    Embeddings::of(["Hello"])
        .with_provider_options_using(|_| Some(json!({"input_type": "search_query"})))
        .provider("cohere")
        .model("embed-v4.0")
        .queue()
        .await
        .unwrap();

    Embeddings::assert_queued(|prompt| prompt.provider_options.is_empty());
}

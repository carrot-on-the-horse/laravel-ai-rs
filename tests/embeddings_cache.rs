//! Ported from tests/Feature/EmbeddingsCacheTest.php.
//!
//! Not ported: the `str()->toEmbeddings()` cases, a PHP `Stringable` macro.

mod common;

use laravel::http::client::{self, HttpFake, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::{Embeddings, Error};
use serde_json::{Value, json};

/// A deterministic stand-in for PHP's `[crc32($text), 0.5]`.
fn fake_cohere_embedding(text: &str) -> Vec<f64> {
    let hash = text.bytes().fold(2166136261u32, |h, b| (h ^ b as u32).wrapping_mul(16777619));
    vec![hash as f64, 0.5]
}

fn app_with(configure: impl Fn(&mut AiConfig) + 'static) -> Application {
    common::configure()
        .with_config(move |config, _| {
            let ai = config.section_mut::<AiConfig>();
            ai.provider_mut("cohere").insert("key".into(), "test-key".into());
            ai.default_for_embeddings = "cohere".into();
            configure(ai);
        })
        .create()
}

fn app() -> Application {
    app_with(|_| {})
}

fn global_cache_app() -> Application {
    app_with(|ai| ai.caching.embeddings.cache = true)
}

fn fake_cohere() -> HttpFake {
    client::fake().with("api.cohere.com/*", |request: &Request| {
        let data: Value = request.json().unwrap_or_default();
        let texts: Vec<String> = data["texts"].as_array().unwrap().iter().map(|t| t.as_str().unwrap().to_string()).collect();
        client::response().json(json!({
            "embeddings": {"float": texts.iter().map(|t| fake_cohere_embedding(t)).collect::<Vec<_>>()},
            "meta": {"billed_units": {"input_tokens": texts.len()}},
        }))
    })
}

async fn generate(inputs: &[&str], seconds: Option<i64>, individually: Option<bool>) -> Result<laravel_ai_rs::embeddings::EmbeddingsResponse, Error> {
    let mut pending = Embeddings::of(inputs.iter().copied()).provider("cohere").model("embed-v4.0");
    if seconds.is_some() || individually.is_some() {
        pending = pending.cache(seconds.or(Some(3600)), individually);
    }
    pending.generate().await
}

async fn cached(inputs: &[&str]) -> laravel_ai_rs::embeddings::EmbeddingsResponse {
    generate(inputs, Some(3600), None).await.unwrap()
}

async fn cached_individually(inputs: &[&str], individually: bool) -> laravel_ai_rs::embeddings::EmbeddingsResponse {
    generate(inputs, Some(3600), Some(individually)).await.unwrap()
}

#[laravel::test(app = app)]
async fn cache_is_used_when_enabled_explicitly(_app: Application) {
    let http = fake_cohere();

    cached(&["Hello"]).await;
    cached(&["Hello"]).await;

    assert_eq!(http.sent().len(), 1);
}

#[laravel::test(app = app)]
async fn only_freshly_generated_embeddings_expose_a_raw_response(app: Application) {
    for individually in [true, false] {
        app.scope(async || {
            let _http = fake_cohere();

            let fresh = cached_individually(&["a"], individually).await;
            let partial = cached_individually(&["b", "a"], individually).await;
            let again = cached_individually(&["b", "a"], individually).await;

            assert!(fresh.raw.is_some());
            let raw: Value = serde_json::from_str(&partial.raw.as_ref().unwrap().body).unwrap();
            assert_eq!(raw["meta"]["billed_units"]["input_tokens"], if individually { 1 } else { 2 });
            assert!(again.raw.is_none(), "{individually}");
        })
        .await;
    }
}

#[laravel::test(app = global_cache_app)]
async fn cache_is_used_when_enabled_globally_via_config(_app: Application) {
    let http = fake_cohere();

    generate(&["Hello"], None, None).await.unwrap();
    generate(&["Hello"], None, None).await.unwrap();

    assert_eq!(http.sent().len(), 1);
}

#[laravel::test(app = app)]
async fn zero_cache_seconds_bypasses_an_existing_cached_entry(_app: Application) {
    let http = fake_cohere();

    cached(&["Hello"]).await;
    assert_eq!(http.sent().len(), 1);

    Embeddings::of(["Hello"]).cache(Some(0), None).provider("cohere").model("embed-v4.0").generate().await.unwrap();
    assert_eq!(http.sent().len(), 2);
}

#[laravel::test(app = app)]
async fn negative_cache_seconds_bypasses_an_existing_cached_entry(_app: Application) {
    let http = fake_cohere();

    cached(&["Hello"]).await;
    assert_eq!(http.sent().len(), 1);

    Embeddings::of(["Hello"]).cache(Some(-1), None).provider("cohere").model("embed-v4.0").generate().await.unwrap();
    assert_eq!(http.sent().len(), 2);
}

#[laravel::test(app = app)]
async fn inputs_that_differ_only_in_their_boundaries_do_not_share_a_cache_entry(_app: Application) {
    let http = fake_cohere();

    cached(&["a-b", "c"]).await;
    cached(&["a", "b-c"]).await;

    assert_eq!(http.sent().len(), 2);
}

#[laravel::test(app = app)]
async fn identical_string_inputs_still_share_a_cache_entry(_app: Application) {
    let http = fake_cohere();

    cached(&["a-b", "c"]).await;
    cached(&["a-b", "c"]).await;

    assert_eq!(http.sent().len(), 1);
}

#[laravel::test(app = app)]
async fn reordered_string_inputs_do_not_share_a_cache_entry(_app: Application) {
    let http = fake_cohere();

    cached_individually(&["a", "b"], false).await;
    cached_individually(&["b", "a"], false).await;

    assert_eq!(http.sent().len(), 2);
}

#[laravel::test(app = app)]
async fn inputs_can_opt_out_of_individual_caching(_app: Application) {
    let http = fake_cohere();

    cached_individually(&["a", "b"], false).await;
    cached_individually(&["b"], false).await;

    assert_eq!(http.sent().len(), 2);
}

#[laravel::test(app = app)]
async fn each_input_is_cached_individually_when_opted_in(_app: Application) {
    let http = fake_cohere();

    cached_individually(&["a", "b"], true).await;
    let response = cached_individually(&["b"], true).await;

    assert_eq!(http.sent().len(), 1);
    assert_eq!(response.embeddings, [fake_cohere_embedding("b")]);
}

fn global_individual_app() -> Application {
    app_with(|ai| {
        ai.caching.embeddings.cache = true;
        ai.caching.embeddings.individually = true;
    })
}

#[laravel::test(app = global_individual_app)]
async fn individual_caching_can_be_enabled_globally_via_config(_app: Application) {
    let http = fake_cohere();

    generate(&["a", "b"], None, None).await.unwrap();
    generate(&["b"], None, None).await.unwrap();

    assert_eq!(http.sent().len(), 1);
}

#[laravel::test(app = app)]
async fn individual_caching_is_enabled_when_the_config_value_is_missing(_app: Application) {
    let http = fake_cohere();

    cached(&["a", "b"]).await;
    cached(&["b"]).await;

    assert_eq!(http.sent().len(), 1);
}

#[laravel::test(app = app)]
async fn fully_individually_cached_requests_are_served_in_any_input_order_without_a_provider_call(_app: Application) {
    let http = fake_cohere();

    cached_individually(&["a", "b"], true).await;
    let response = cached_individually(&["b", "a"], true).await;

    assert_eq!(http.sent().len(), 1);
    assert_eq!(response.usage.input_tokens, 0);
    assert_eq!(response.meta.provider.as_deref(), Some("cohere"));
    assert_eq!(response.meta.model.as_deref(), Some("embed-v4.0"));
    assert_eq!(response.embeddings, [fake_cohere_embedding("b"), fake_cohere_embedding("a")]);
}

#[laravel::test(app = app)]
async fn partially_cached_requests_only_generate_embeddings_for_the_uncached_inputs(_app: Application) {
    let http = fake_cohere();

    cached_individually(&["a", "b"], true).await;
    let response = cached_individually(&["c", "a", "d"], true).await;

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    assert_eq!(sent[1].json::<Value>().unwrap()["texts"], json!(["c", "d"]));
    assert_eq!(response.usage.input_tokens, 2);
    assert_eq!(response.embeddings, [fake_cohere_embedding("c"), fake_cohere_embedding("a"), fake_cohere_embedding("d")]);
}

#[laravel::test(app = app)]
async fn embeddings_generated_by_a_partially_cached_request_are_cached_individually(_app: Application) {
    let http = fake_cohere();

    cached_individually(&["a"], true).await;
    cached_individually(&["a", "b"], true).await;
    cached_individually(&["b"], true).await;

    assert_eq!(http.sent().len(), 2);
}

#[laravel::test(app = app)]
async fn duplicate_inputs_resolve_to_the_same_individual_cache_entry(_app: Application) {
    let http = fake_cohere();

    let response = cached_individually(&["a", "a"], true).await;
    assert_eq!(response.embeddings, [fake_cohere_embedding("a"), fake_cohere_embedding("a")]);

    cached_individually(&["a"], true).await;

    assert_eq!(http.sent().len(), 1);
}

#[laravel::test(app = app)]
async fn individual_caching_throws_when_the_provider_returns_a_mismatched_embedding_count(_app: Application) {
    Embeddings::fake(vec![vec![vec![0.1, 0.2, 0.3]]]);

    let error = generate(&["a", "b"], Some(3600), Some(true)).await.unwrap_err();

    assert!(matches!(error, Error::EmbeddingsCountMismatch { .. }), "{error:?}");
    assert_eq!(error.to_string(), "Provider returned 1 embeddings for 2 inputs.");
}

#[laravel::test(app = app)]
async fn individually_cached_inputs_do_not_share_entries_with_batch_cached_inputs(_app: Application) {
    let http = fake_cohere();

    cached_individually(&["a"], false).await;
    cached_individually(&["a"], true).await;

    assert_eq!(http.sent().len(), 2);
}

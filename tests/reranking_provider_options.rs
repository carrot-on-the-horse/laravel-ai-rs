//! Ported from tests/Feature/RerankingProviderOptionsTest.php.

mod common;

use std::sync::{Arc, Mutex};

use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::Reranking;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::reranking::PendingReranking;
use serde_json::{Value, json};

fn app() -> Application {
    common::configure()
        .with_config(|config, _| {
            let ai = config.section_mut::<AiConfig>();
            ai.provider_mut("cohere").insert("key".into(), "test-key".into());
            ai.provider_mut("voyageai").insert("key".into(), "test-key".into());
        })
        .create()
}

fn fake_reranking_response() -> FakeResponse {
    client::response().json(json!({"results": [{"index": 0, "relevance_score": 0.9}]}))
}

fn documents() -> PendingReranking {
    Reranking::of(["Laravel is a PHP framework"])
}

fn body(request: &Request) -> Value {
    serde_json::from_slice(request.body()).unwrap()
}

#[laravel::test(app = app)]
async fn flat_provider_options_are_sent_on_the_reranking_request(_app: Application) {
    let http = client::fake().with("*", fake_reranking_response());

    documents()
        .with_provider_options(json!({"max_tokens_per_doc": 512}))
        .provider("cohere")
        .model("rerank-v3.5")
        .rerank("What is Laravel?")
        .await
        .unwrap();

    assert_eq!(body(&http.sent()[0])["max_tokens_per_doc"], 512);
}

#[laravel::test(app = app)]
async fn provider_options_may_not_override_the_core_reranking_request_payload(_app: Application) {
    let http = client::fake().with("*", fake_reranking_response());

    documents()
        .with_provider_options(json!({"model": "hijacked", "query": "hijacked"}))
        .provider("cohere")
        .model("rerank-v3.5")
        .rerank("What is Laravel?")
        .await
        .unwrap();

    let body = body(&http.sent()[0]);
    assert_eq!(body["model"], "rerank-v3.5");
    assert_eq!(body["query"], "What is Laravel?");
}

#[laravel::test(app = app)]
async fn closure_provider_options_receive_the_resolved_reranking_provider(_app: Application) {
    let http = client::fake().with("*", fake_reranking_response());
    let seen = Arc::new(Mutex::new(Vec::new()));
    let recorder = seen.clone();

    documents()
        .with_provider_options_using(move |provider| {
            recorder.lock().unwrap().push(provider.driver().to_string());
            Some(json!({"max_tokens_per_doc": 512}))
        })
        .provider("cohere")
        .model("rerank-v3.5")
        .rerank("What is Laravel?")
        .await
        .unwrap();

    assert_eq!(*seen.lock().unwrap(), ["cohere"]);
    assert_eq!(body(&http.sent()[0])["max_tokens_per_doc"], 512);
}

#[laravel::test(app = app)]
async fn falsy_provider_options_are_not_dropped_from_the_reranking_request(_app: Application) {
    let http = client::fake().with("*", fake_reranking_response());

    documents()
        .with_provider_options(json!({"return_documents": false}))
        .provider("cohere")
        .model("rerank-v3.5")
        .rerank("What is Laravel?")
        .await
        .unwrap();

    assert_eq!(body(&http.sent()[0]).get("return_documents"), Some(&json!(false)));
}

#[laravel::test(app = app)]
async fn the_limit_still_wins_over_a_voyage_top_k_provider_option(_app: Application) {
    let http = client::fake().with("*", client::response().json(json!({"data": [{"index": 0, "relevance_score": 0.9}]})));

    documents()
        .limit(1)
        .with_provider_options(json!({"top_k": 99, "truncation": false}))
        .provider("voyageai")
        .model("rerank-2.5-lite")
        .rerank("What is Laravel?")
        .await
        .unwrap();

    let body = body(&http.sent()[0]);
    assert_eq!(body["top_k"], 1);
    assert_eq!(body["truncation"], false);
}

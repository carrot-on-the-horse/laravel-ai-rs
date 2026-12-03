//! Ported from tests/Feature/Providers/Cohere/RerankingTest.php.
//!
//! Not ported: "reranking request uses the configured timeout" spies on the gateway's
//! protected `client()` through a subclass; the Rust fake does not record timeouts.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::{Error, Reranking};
use serde_json::{Value, json};

fn app() -> Application {
    crate::common::configure()
        .with_config(|config, _| {
            config.section_mut::<AiConfig>().provider_mut("cohere").insert("key".into(), "test-key".into());
        })
        .create()
}

fn reranking_response() -> FakeResponse {
    client::response().json(json!({"results": [{"index": 0, "relevance_score": 0.95}, {"index": 1, "relevance_score": 0.12}]}))
}

fn body(request: &client::Request) -> Value {
    request.json().unwrap_or_default()
}

#[laravel::test(app = app)]
async fn reranking_request_includes_model_query_and_documents(_app: Application) {
    let http = client::fake().with("*", reranking_response());

    Reranking::of(["Laravel is a PHP framework", "React is a JS library"])
        .provider("cohere")
        .model("rerank-v3.5")
        .rerank("What is Laravel?")
        .await
        .unwrap();

    let sent = http.sent();
    let data = body(&sent[0]);
    assert_eq!(data["model"], "rerank-v3.5");
    assert_eq!(data["query"], "What is Laravel?");
    assert_eq!(data["documents"], json!(["Laravel is a PHP framework", "React is a JS library"]));
    assert!(data.get("top_n").is_none());
    assert_eq!(sent[0].url(), "https://api.cohere.com/v2/rerank");
}

#[laravel::test(app = app)]
async fn reranking_request_includes_top_n_when_limit_set(_app: Application) {
    let http = client::fake().with("*", reranking_response());

    Reranking::of(["Doc A", "Doc B", "Doc C"]).limit(2).provider("cohere").model("rerank-v3.5").rerank("query").await.unwrap();

    assert_eq!(body(&http.sent()[0])["top_n"], 2);
}

#[laravel::test(app = app)]
async fn reranking_response_is_correctly_parsed_into_rankeddocuments(_app: Application) {
    let _http = client::fake().with("*", reranking_response());

    let response = Reranking::of(["Laravel is a PHP framework", "React is a JS library"])
        .provider("cohere")
        .model("rerank-v3.5")
        .rerank("What is Laravel?")
        .await
        .unwrap();

    assert_eq!(response.len(), 2);
    let first = response.first().unwrap();
    assert_eq!(first.index, 0);
    assert_eq!(first.document, "Laravel is a PHP framework");
    assert_eq!(first.score, 0.95);
    assert_eq!(response.meta.provider.as_deref(), Some("cohere"));
    assert_eq!(response.meta.model.as_deref(), Some("rerank-v3.5"));
    assert_eq!(response.raw.as_ref().unwrap().json()["results"][0]["relevance_score"], 0.95);
}

#[laravel::test(app = app)]
async fn reranking_request_sends_bearer_token(_app: Application) {
    let http = client::fake().with("*", reranking_response());

    Reranking::of(["Doc A", "Doc B"]).provider("cohere").model("rerank-v3.5").rerank("query").await.unwrap();

    assert!(http.sent()[0].has_header("Authorization", "Bearer test-key"));
}

#[laravel::test(app = app)]
async fn reranking_uses_default_model_when_none_specified(_app: Application) {
    let http = client::fake().with("*", reranking_response());

    Reranking::of(["Doc A", "Doc B"]).provider("cohere").rerank("query").await.unwrap();

    assert_eq!(body(&http.sent()[0])["model"], "rerank-v4.0-pro");
}

#[laravel::test(app = app)]
async fn reranking_maps_documents_by_index_when_results_are_returned_out_of_order(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({"results": [
            {"index": 2, "relevance_score": 0.91},
            {"index": 0, "relevance_score": 0.42},
            {"index": 1, "relevance_score": 0.10},
        ]})),
    );

    let response = Reranking::of(["Doc A", "Doc B", "Doc C"]).provider("cohere").model("rerank-v3.5").rerank("query").await.unwrap();

    let ranked: Vec<_> = response.iter().collect();
    assert_eq!(ranked[0].index, 2);
    assert_eq!(ranked[0].document, "Doc C");
    assert_eq!(ranked[0].score, 0.91);
    assert_eq!(ranked[1].index, 0);
    assert_eq!(ranked[1].document, "Doc A");
}

#[laravel::test(app = app)]
async fn reranking_throws_when_the_api_returns_an_error(_app: Application) {
    let _http = client::fake().with("*", client::response().json(json!({"message": "unauthorized"})).status(401));

    let error = Reranking::of(["Doc A", "Doc B"]).provider("cohere").model("rerank-v3.5").rerank("query").await.unwrap_err();

    // PHP's InvalidApiKeyException is a RequestException.
    assert!(matches!(error, Error::Request(_) | Error::InvalidApiKey { .. }), "{error:?}");
}

#[laravel::test(app = app)]
async fn reranking_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let _http = client::fake().with("api.cohere.com/*", client::response().json(json!({"message": "rate limit exceeded"})).status(429));

    let error = Reranking::of(["Doc A", "Doc B"]).provider("cohere").model("rerank-v3.5").rerank("query").await.unwrap_err();

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn reranking_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let _http = client::fake().with("api.cohere.com/*", client::response().json(json!({"message": "service unavailable"})).status(503));

    let error = Reranking::of(["Doc A", "Doc B"]).provider("cohere").model("rerank-v3.5").rerank("query").await.unwrap_err();

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn reranking_response_reports_the_billed_units(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "results": [{"index": 0, "relevance_score": 0.95}],
            "meta": {"billed_units": {"input_tokens": 320, "search_units": 2.0}, "tokens": {"input_tokens": 298}},
        })),
    );

    let response =
        Reranking::of(["Laravel is a PHP framework"]).provider("cohere").model("rerank-v3.5").rerank("What is Laravel?").await.unwrap();

    assert_eq!(response.usage.input_tokens, 320);
    assert_eq!(response.usage.search_units, Some(2.0));
}

#[laravel::test(app = app)]
async fn reranking_response_leaves_the_search_units_null_when_cohere_omits_the_meta(_app: Application) {
    let _http = client::fake().with("*", reranking_response());

    let response = Reranking::of(["Laravel is a PHP framework", "React is a JS library"])
        .provider("cohere")
        .model("rerank-v3.5")
        .rerank("What is Laravel?")
        .await
        .unwrap();

    assert_eq!(response.usage.input_tokens, 0);
    assert_eq!(response.usage.search_units, None);
}

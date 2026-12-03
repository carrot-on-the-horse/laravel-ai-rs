//! Ported from tests/Feature/Providers/VoyageAi/RerankingTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Error, Reranking};
use serde_json::{Value, json};

use crate::app;

const MODEL: &str = "rerank-2.5-lite";

fn reranking_response() -> FakeResponse {
    client::response().json(json!({
        "object": "list",
        "data": [{"index": 0, "relevance_score": 0.95}, {"index": 1, "relevance_score": 0.12}],
        "model": MODEL,
        "usage": {"total_tokens": 25},
    }))
}

fn body(request: &client::Request) -> Value {
    request.json().unwrap_or_default()
}

async fn rerank_error(status: u16, detail: &str) -> Error {
    let _http = client::fake().with("api.voyageai.com/*", client::response().json(json!({"detail": detail})).status(status));
    Reranking::of(["Doc A", "Doc B"]).provider("voyageai").model(MODEL).rerank("query").await.unwrap_err()
}

#[laravel::test(app = app)]
async fn reranking_request_includes_model_query_and_documents(_app: Application) {
    let http = client::fake().with("*", reranking_response());

    Reranking::of(["Laravel is a PHP framework", "React is a JS library"])
        .provider("voyageai")
        .model(MODEL)
        .rerank("What is Laravel?")
        .await
        .unwrap();

    let sent = http.sent();
    let data = body(&sent[0]);
    assert_eq!(data["model"], MODEL);
    assert_eq!(data["query"], "What is Laravel?");
    assert_eq!(data["documents"], json!(["Laravel is a PHP framework", "React is a JS library"]));
    assert!(data.get("top_k").is_none());
    assert_eq!(sent[0].url(), "https://api.voyageai.com/v1/rerank");
}

#[laravel::test(app = app)]
async fn reranking_request_includes_top_k_when_limit_set(_app: Application) {
    let http = client::fake().with("*", reranking_response());

    Reranking::of(["Doc A", "Doc B", "Doc C"]).limit(2).provider("voyageai").model(MODEL).rerank("query").await.unwrap();

    assert_eq!(body(&http.sent()[0])["top_k"], 2);
}

#[laravel::test(app = app)]
async fn reranking_response_is_correctly_parsed_into_rankeddocuments(_app: Application) {
    let _http = client::fake().with("*", reranking_response());

    let response = Reranking::of(["Laravel is a PHP framework", "React is a JS library"])
        .provider("voyageai")
        .model(MODEL)
        .rerank("What is Laravel?")
        .await
        .unwrap();

    assert_eq!(response.len(), 2);
    let first = response.first().unwrap();
    assert_eq!(first.index, 0);
    assert_eq!(first.document, "Laravel is a PHP framework");
    assert_eq!(first.score, 0.95);
    assert_eq!(response.meta.provider.as_deref(), Some("voyageai"));
    assert_eq!(response.meta.model.as_deref(), Some(MODEL));
    assert_eq!(response.raw.as_ref().unwrap().json()["usage"]["total_tokens"], 25);
}

#[laravel::test(app = app)]
async fn reranking_request_sends_bearer_token(_app: Application) {
    let http = client::fake().with("*", reranking_response());

    Reranking::of(["Doc A", "Doc B"]).provider("voyageai").model(MODEL).rerank("query").await.unwrap();

    assert!(http.sent()[0].has_header("Authorization", "Bearer test-key"));
}

#[laravel::test(app = app)]
async fn reranking_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = rerank_error(429, "Rate limit exceeded").await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn reranking_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = rerank_error(503, "Service unavailable").await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn reranking_http_error_response_throws_request_exception(_app: Application) {
    let error = rerank_error(400, "Invalid model").await;

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn reranking_response_reports_the_total_tokens(_app: Application) {
    let _http = client::fake().with("*", reranking_response());

    let response = Reranking::of(["Laravel is a PHP framework", "React is a JS library"])
        .provider("voyageai")
        .model(MODEL)
        .rerank("What is Laravel?")
        .await
        .unwrap();

    assert_eq!(response.usage.input_tokens, 25);
    assert_eq!(response.usage.search_units, None);
}

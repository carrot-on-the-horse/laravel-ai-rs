//! Ported from tests/Feature/Providers/OpenRouter/RerankingTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Error, Reranking};
use serde_json::json;

use crate::helpers::{self, HOST, body};

/// `fakeOpenRouterRerankingResponse()`.
fn reranking_response() -> FakeResponse {
    client::response().json(json!({"results": [{"index": 0, "relevance_score": 0.95}, {"index": 1, "relevance_score": 0.12}]}))
}

#[laravel::test(app = helpers::app)]
async fn reranking_request_includes_model_query_and_documents(_app: Application) {
    let http = client::fake().with("*", reranking_response());

    Reranking::of(["Laravel is a PHP framework", "React is a JS library"])
        .provider("openrouter")
        .model("cohere/rerank-v3.5")
        .rerank("What is Laravel?")
        .await
        .unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["model"] == "cohere/rerank-v3.5"
            && body["query"] == "What is Laravel?"
            && body["documents"] == json!(["Laravel is a PHP framework", "React is a JS library"])
            && body.get("top_n").is_none()
            && request.url() == "https://openrouter.ai/api/v1/rerank"
    });
}

#[laravel::test(app = helpers::app)]
async fn reranking_request_includes_top_n_when_limit_set(_app: Application) {
    let http = client::fake().with("*", reranking_response());

    Reranking::of(["Doc A", "Doc B", "Doc C"]).limit(2).provider("openrouter").model("cohere/rerank-v3.5").rerank("query").await.unwrap();

    http.assert_sent(|request| body(request)["top_n"] == 2);
}

#[laravel::test(app = helpers::app)]
async fn reranking_uses_default_model_when_none_specified(_app: Application) {
    let http = client::fake().with("*", reranking_response());

    Reranking::of(["Doc A", "Doc B"]).provider("openrouter").rerank("query").await.unwrap();

    http.assert_sent(|request| body(request)["model"] == "cohere/rerank-4-pro");
}

#[laravel::test(app = helpers::app)]
async fn reranking_maps_documents_by_index_when_results_are_returned_out_of_order(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({"results": [
            {"index": 2, "relevance_score": 0.91},
            {"index": 0, "relevance_score": 0.42},
            {"index": 1, "relevance_score": 0.10},
        ]})),
    );

    let response = Reranking::of(["Doc A", "Doc B", "Doc C"]).provider("openrouter").model("cohere/rerank-v3.5").rerank("query").await.unwrap();

    let ranked = &response.results;
    assert_eq!(ranked[0].index, 2);
    assert_eq!(ranked[0].document, "Doc C");
    assert_eq!(ranked[0].score, 0.91);
    assert_eq!(ranked[1].index, 0);
    assert_eq!(ranked[1].document, "Doc A");
    assert_eq!(response.meta.provider.as_deref(), Some("openrouter"));
    assert_eq!(response.meta.model.as_deref(), Some("cohere/rerank-v3.5"));
}

#[laravel::test(app = helpers::app)]
async fn reranking_error_in_200_response_throws_ai_exception(_app: Application) {
    let _http = client::fake().with(HOST, client::response().json(json!({"error": {"type": "invalid_request_error", "message": "The model does not exist."}})));

    let error = Reranking::of(["Doc A", "Doc B"]).provider("openrouter").model("cohere/rerank-v3.5").rerank("query").await.unwrap_err();

    assert!(matches!(&error, Error::Ai(message) if message.contains("OpenRouter Error")), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn reranking_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let _http = client::fake().with(HOST, client::response().status(429).json(json!({"message": "rate limit exceeded"})));

    let error = Reranking::of(["Doc A", "Doc B"]).provider("openrouter").model("cohere/rerank-v3.5").rerank("query").await.unwrap_err();

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn reranking_response_reports_the_total_tokens_and_search_units(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "results": [{"index": 0, "relevance_score": 0.95}],
            "usage": {"total_tokens": 320, "search_units": 1, "cost": 0.001},
        })),
    );

    let response = Reranking::of(["Doc A"]).provider("openrouter").model("cohere/rerank-v3.5").rerank("query").await.unwrap();

    assert_eq!(response.usage.input_tokens, 320);
    assert_eq!(response.usage.search_units, Some(1.0));
    assert_eq!(response.raw.as_ref().expect("the raw response is kept").json()["usage"]["cost"], 0.001);
}

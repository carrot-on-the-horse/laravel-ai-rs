//! Ported from tests/Feature/Providers/Bedrock/RerankingTest.php.
//!
//! PHP swaps in a gateway with a mocked AWS client; here the configured `bedrock` provider runs
//! against `client::fake()`, and the command's `modelId` is read from the request URL.

use laravel::http::client::{self, FakeResponse, HttpFake};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Error, Reranking};
use serde_json::{Value, json};

use crate::helpers::{self, body, exception, model_id, result};

/// `fakeBedrockRerankingResponse()`.
fn reranking_response() -> FakeResponse {
    result(json!({"results": [{"index": 0, "relevance_score": 0.95}, {"index": 1, "relevance_score": 0.12}]}))
}

fn sent_body(http: &HttpFake) -> Value {
    body(http.sent().last().unwrap())
}

#[laravel::test(app = helpers::app)]
async fn reranking_request_includes_model_query_and_documents(_app: Application) {
    let http = client::fake().with("*", reranking_response());

    Reranking::of(["Laravel is a PHP framework", "React is a JS library"])
        .provider("bedrock")
        .model("cohere.rerank-v3-5:0")
        .rerank("What is Laravel?")
        .await
        .unwrap();

    assert_eq!(model_id(http.sent().last().unwrap()), "cohere.rerank-v3-5:0");
    assert_eq!(
        sent_body(&http),
        json!({"query": "What is Laravel?", "documents": ["Laravel is a PHP framework", "React is a JS library"], "api_version": 2})
    );
}

#[laravel::test(app = helpers::app)]
async fn reranking_request_omits_api_version_for_amazon_rerank_models(_app: Application) {
    let http = client::fake().with("*", reranking_response());

    Reranking::of(["Laravel is a PHP framework", "React is a JS library"])
        .provider("bedrock")
        .model("amazon.rerank-v1:0")
        .rerank("What is Laravel?")
        .await
        .unwrap();

    assert_eq!(sent_body(&http), json!({"query": "What is Laravel?", "documents": ["Laravel is a PHP framework", "React is a JS library"]}));
}

#[laravel::test(app = helpers::app)]
async fn reranking_request_includes_top_n_when_limit_set(_app: Application) {
    let http = client::fake().with("*", reranking_response());

    Reranking::of(["Doc A", "Doc B", "Doc C"]).limit(2).provider("bedrock").model("cohere.rerank-v3-5:0").rerank("query").await.unwrap();

    assert_eq!(sent_body(&http)["top_n"], 2);
}

#[laravel::test(app = helpers::app)]
async fn reranking_response_is_correctly_parsed_into_rankeddocuments(_app: Application) {
    let _http = client::fake().with("*", reranking_response());

    let response = Reranking::of(["Laravel is a PHP framework", "React is a JS library"])
        .provider("bedrock")
        .model("cohere.rerank-v3-5:0")
        .rerank("What is Laravel?")
        .await
        .unwrap();

    assert_eq!(response.len(), 2);
    let first = response.first().unwrap();
    assert_eq!(first.index, 0);
    assert_eq!(first.document, "Laravel is a PHP framework");
    assert_eq!(first.score, 0.95);
    assert_eq!(response.meta.provider.as_deref(), Some("bedrock"));
    assert_eq!(response.meta.model.as_deref(), Some("cohere.rerank-v3-5:0"));
}

#[laravel::test(app = helpers::app)]
async fn reranking_uses_default_model_when_none_specified(_app: Application) {
    let http = client::fake().with("*", reranking_response());

    Reranking::of(["Doc A", "Doc B"]).provider("bedrock").rerank("query").await.unwrap();

    assert_eq!(model_id(http.sent().last().unwrap()), "cohere.rerank-v3-5:0");
}

#[laravel::test(app = helpers::app)]
async fn reranking_maps_documents_by_index_when_results_are_returned_out_of_order(_app: Application) {
    let _http = client::fake().with(
        "*",
        result(json!({"results": [
            {"index": 2, "relevance_score": 0.91},
            {"index": 0, "relevance_score": 0.42},
            {"index": 1, "relevance_score": 0.10},
        ]})),
    );

    let response = Reranking::of(["Doc A", "Doc B", "Doc C"]).provider("bedrock").model("cohere.rerank-v3-5:0").rerank("query").await.unwrap();

    let ranked = &response.results;
    assert_eq!(ranked[0].index, 2);
    assert_eq!(ranked[0].document, "Doc C");
    assert_eq!(ranked[0].score, 0.91);
    assert_eq!(ranked[1].index, 0);
    assert_eq!(ranked[1].document, "Doc A");
}

#[laravel::test(app = helpers::app)]
async fn reranking_throttling_maps_to_rate_limited_exception(_app: Application) {
    let _http = client::fake().with("*", exception("ThrottlingException", 429, "Rate exceeded"));

    let error = Reranking::of(["Doc A", "Doc B"]).provider("bedrock").model("cohere.rerank-v3-5:0").rerank("query").await.unwrap_err();

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

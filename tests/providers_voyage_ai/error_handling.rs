//! Ported from tests/Feature/Providers/VoyageAi/ErrorHandlingTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Embeddings, Error, Reranking};
use serde_json::json;

use crate::app;

fn fake(status: u16, detail: &str) -> client::HttpFake {
    client::fake().with("api.voyageai.com/*", client::response().json(json!({"detail": detail})).status(status))
}

async fn embeddings_error(status: u16, detail: &str) -> Error {
    let _http = fake(status, detail);
    Embeddings::of(["Hello"]).provider("voyageai").model("voyage-4").generate().await.unwrap_err()
}

async fn reranking_error(status: u16, detail: &str) -> Error {
    let _http = fake(status, detail);
    Reranking::of(["doc1"]).provider("voyageai").model("rerank-2.5-lite").rerank("What is AI?").await.unwrap_err()
}

#[laravel::test(app = app)]
async fn embeddings_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = embeddings_error(429, "Rate limit exceeded").await;
    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn embeddings_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = embeddings_error(503, "Service overloaded").await;
    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn embeddings_http_error_response_throws_request_exception(_app: Application) {
    let error = embeddings_error(401, "Unauthorized").await;
    // PHP's InvalidApiKeyException is a RequestException.
    assert!(matches!(error, Error::Request(_) | Error::InvalidApiKey { .. }), "{error:?}");
}

#[laravel::test(app = app)]
async fn reranking_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = reranking_error(429, "Rate limit exceeded").await;
    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn reranking_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = reranking_error(503, "Service overloaded").await;
    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn reranking_http_error_response_throws_request_exception(_app: Application) {
    let error = reranking_error(401, "Unauthorized").await;
    assert!(matches!(error, Error::Request(_) | Error::InvalidApiKey { .. }), "{error:?}");
}

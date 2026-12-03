//! Ported from tests/Feature/Providers/Cohere/ErrorHandlingTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Embeddings, Error, Promptable, Reranking, agent};
use serde_json::json;

use crate::text_app as app;

fn fake(status: u16, message: &str) -> client::HttpFake {
    client::fake().with("api.cohere.com/*", client::response().json(json!({"message": message})).status(status))
}

async fn embeddings_error(status: u16, message: &str) -> Error {
    let _http = fake(status, message);
    Embeddings::of(["Hello"]).provider("cohere").model("embed-v4.0").generate().await.unwrap_err()
}

async fn reranking_error(status: u16, message: &str) -> Error {
    let _http = fake(status, message);
    Reranking::of(["doc1"]).provider("cohere").model("rerank-v3.5").rerank("What is AI?").await.unwrap_err()
}

async fn text_error(status: u16, message: &str) -> Error {
    let _http = fake(status, message);
    agent().prompt("Hello").provider("cohere").await.unwrap_err()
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

#[laravel::test(app = app)]
async fn text_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = text_error(429, "Rate limit exceeded").await;
    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn text_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = text_error(503, "Service overloaded").await;
    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn text_http_error_response_throws_request_exception(_app: Application) {
    let error = text_error(401, "invalid api token").await;
    assert!(matches!(error, Error::Request(_) | Error::InvalidApiKey { .. }), "{error:?}");
}

#[laravel::test(app = app)]
async fn text_response_without_a_message_throws_ai_exception(_app: Application) {
    let _http = client::fake().with("api.cohere.com/*", client::response().json(json!({"id": "abc", "message": "Something went wrong"})));

    let error = agent().prompt("Hello").provider("cohere").await.unwrap_err();

    assert!(matches!(&error, Error::Ai(message) if message == "Cohere Error: Something went wrong"), "{error:?}");
}

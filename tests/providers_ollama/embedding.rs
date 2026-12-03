//! Ported from tests/Feature/Providers/Ollama/EmbeddingTest.php.
//!
//! "embeddings request omits dimensions when an explicit model is passed" calls
//! `Ai::instance('ollama')->embeddings(...)` in PHP. Rust has no provider-level embeddings
//! call, so the test goes through `Embeddings` with the explicit model, which reaches the same
//! gateway call with Ollama's unset (zero) dimensions.

use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::embeddings::PendingEmbeddingsGeneration;
use laravel_ai_rs::{Embeddings, Error};
use serde_json::json;

use crate::{app, app_with, body};

const MODEL: &str = "nomic-embed-text";

fn embeddings_response() -> FakeResponse {
    client::response().json(json!({"model": MODEL, "embeddings": [[0.1, 0.2, 0.3]], "prompt_eval_count": 10}))
}

async fn sent(embeddings: PendingEmbeddingsGeneration) -> Request {
    let http = client::fake().with("*", embeddings_response());
    embeddings.provider("ollama").generate().await.unwrap();
    http.sent().remove(0)
}

async fn embeddings_error(status: u16, message: &str) -> Error {
    let _http = client::fake().with("localhost:11434/*", client::response().json(json!({"error": message})).status(status));
    Embeddings::of(["Hello"]).provider("ollama").model(MODEL).generate().await.unwrap_err()
}

#[laravel::test(app = app)]
async fn embeddings_request_includes_model_and_input(_app: Application) {
    let request = sent(Embeddings::of(["Hello world"]).model(MODEL)).await;

    let data = body(&request);
    assert_eq!(data["model"], MODEL);
    assert_eq!(data["input"], json!(["Hello world"]));
    assert!(request.url().ends_with("/api/embed"));
}

#[laravel::test(app = app)]
async fn embeddings_response_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", embeddings_response());

    let response = Embeddings::of(["Hello world"]).provider("ollama").model(MODEL).generate().await.unwrap();

    assert_eq!(response.embeddings.len(), 1);
    assert_eq!(response.embeddings[0].len(), 3);
    assert_eq!(response.usage.input_tokens, 10);
    assert_eq!(response.meta.provider.as_deref(), Some("ollama"));
}

#[laravel::test(app = app)]
async fn multiple_inputs_return_multiple_embeddings(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({"model": MODEL, "embeddings": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], "prompt_eval_count": 20})),
    );

    let response = Embeddings::of(["Hello", "World"]).provider("ollama").model(MODEL).generate().await.unwrap();

    assert_eq!(response.embeddings.len(), 2);
}

fn keyed_app() -> Application {
    app_with(|settings| {
        settings.insert("key".into(), "test-key".into());
    })
}

#[laravel::test(app = keyed_app)]
async fn embeddings_request_sends_bearer_token_when_key_is_set(_app: Application) {
    let request = sent(Embeddings::of(["Hello"]).model(MODEL)).await;

    assert!(request.has_header("Authorization", "Bearer test-key"));
}

#[laravel::test(app = app)]
async fn embeddings_request_sends_no_authorization_header_when_key_is_empty(_app: Application) {
    let request = sent(Embeddings::of(["Hello"]).model(MODEL)).await;

    assert!(request.header("Authorization").is_none());
}

#[laravel::test(app = app)]
async fn embeddings_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = embeddings_error(429, "rate limit exceeded").await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn embeddings_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = embeddings_error(503, "server overloaded").await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn embeddings_http_error_response_throws_request_exception(_app: Application) {
    let error = embeddings_error(400, "model not found").await;

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn embeddings_request_includes_provider_options_in_the_request_body(_app: Application) {
    let request = sent(Embeddings::of(["Hello"]).with_provider_options(json!({"truncate": false, "keep_alive": "5m"})).model(MODEL)).await;

    let data = body(&request);
    assert_eq!(data["truncate"], false);
    assert_eq!(data["keep_alive"], "5m");
    assert_eq!(data["model"], MODEL);
}

#[laravel::test(app = app)]
async fn embeddings_request_omits_dimensions_when_none_are_configured(_app: Application) {
    let data = body(&sent(Embeddings::of(["Hello"]).model("qwen3-embedding:0.6b")).await);

    assert_eq!(data["model"], "qwen3-embedding:0.6b");
    assert!(data.get("dimensions").is_none());
}

fn dimensions_app() -> Application {
    app_with(|settings| {
        settings.insert("models".into(), json!({"embeddings": {"dimensions": 1024}}));
    })
}

#[laravel::test(app = dimensions_app)]
async fn embeddings_request_sends_the_configured_dimensions(_app: Application) {
    let data = body(&sent(Embeddings::of(["Hello"]).model("qwen3-embedding:0.6b")).await);

    assert_eq!(data["dimensions"], 1024);
}

#[laravel::test(app = app)]
async fn embeddings_request_sends_explicit_dimensions(_app: Application) {
    let data = body(&sent(Embeddings::of(["Hello"]).dimensions(512).model(MODEL)).await);

    assert_eq!(data["dimensions"], 512);
}

#[laravel::test(app = app)]
async fn embeddings_request_omits_dimensions_when_an_explicit_model_is_passed(_app: Application) {
    let data = body(&sent(Embeddings::of(["Hello"]).model("qwen3-embedding:0.6b")).await);

    assert_eq!(data["model"], "qwen3-embedding:0.6b");
    assert!(data.get("dimensions").is_none());
}

#[laravel::test(app = app)]
async fn automatic_embedding_fakes_require_dimensions_when_the_model_dimensions_are_unknown(_app: Application) {
    Embeddings::fake(());

    let error = Embeddings::of(["Hello"]).provider("ollama").model("qwen3-embedding:0.6b").generate().await.unwrap_err();

    assert!(
        matches!(&error, Error::Runtime(message) if message.contains("Unable to generate fake embeddings without positive dimensions")),
        "{error:?}"
    );
}

//! Ported from tests/Feature/Providers/Mistral/EmbeddingTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Embeddings, Error};
use serde_json::json;

use crate::{app, body};

const MODEL: &str = "mistral-embed";

fn embeddings_response() -> FakeResponse {
    client::response().json(json!({
        "id": "embd-123",
        "object": "list",
        "model": MODEL,
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 0, "total_tokens": 10},
    }))
}

async fn embeddings_error(status: u16, message: &str, ty: &str) -> Error {
    let _http = client::fake()
        .with("api.mistral.ai/*", client::response().json(json!({"object": "error", "message": message, "type": ty})).status(status));
    Embeddings::of(["Hello"]).provider("mistral").model(MODEL).generate().await.unwrap_err()
}

#[laravel::test(app = app)]
async fn embeddings_request_includes_model_and_input(_app: Application) {
    let http = client::fake().with("*", embeddings_response());

    Embeddings::of(["Hello world"]).provider("mistral").model(MODEL).generate().await.unwrap();

    let request = &http.sent()[0];
    let data = body(request);
    assert_eq!(data["model"], MODEL);
    assert_eq!(data["input"], json!(["Hello world"]));
    assert_eq!(request.url(), "https://api.mistral.ai/v1/embeddings");
}

#[laravel::test(app = app)]
async fn embeddings_response_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", embeddings_response());

    let response = Embeddings::of(["Hello world"]).provider("mistral").model(MODEL).generate().await.unwrap();

    assert_eq!(response.len(), 1);
    assert_eq!(response.embeddings[0].len(), 3);
    assert_eq!(response.usage.input_tokens, 10);
    assert_eq!(response.meta.provider.as_deref(), Some("mistral"));
}

#[laravel::test(app = app)]
async fn embeddings_request_sends_bearer_token(_app: Application) {
    let http = client::fake().with("*", embeddings_response());

    Embeddings::of(["Hello"]).provider("mistral").model(MODEL).generate().await.unwrap();

    assert!(http.sent()[0].has_header("Authorization", "Bearer test-key"));
}

#[laravel::test(app = app)]
async fn multiple_inputs_return_multiple_embeddings(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "id": "embd-123",
            "object": "list",
            "model": MODEL,
            "data": [
                {"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]},
                {"object": "embedding", "index": 1, "embedding": [0.4, 0.5, 0.6]},
            ],
            "usage": {"prompt_tokens": 20, "completion_tokens": 0, "total_tokens": 20},
        })),
    );

    let response = Embeddings::of(["Hello", "World"]).provider("mistral").model(MODEL).generate().await.unwrap();

    assert_eq!(response.len(), 2);
}

#[laravel::test(app = app)]
async fn embeddings_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = embeddings_error(429, "Rate limit exceeded", "rate_limit_error").await;
    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn embeddings_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = embeddings_error(503, "The server is currently overloaded.", "server_error").await;
    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn embeddings_http_error_response_throws_request_exception(_app: Application) {
    let error = embeddings_error(401, "Invalid API key", "authentication_error").await;
    // PHP's InvalidApiKeyException is a RequestException.
    assert!(matches!(error, Error::Request(_) | Error::InvalidApiKey { .. }), "{error:?}");
}

#[laravel::test(app = app)]
async fn embeddings_request_includes_provider_options_in_the_request_body(_app: Application) {
    let http = client::fake().with("*", embeddings_response());

    Embeddings::of(["Hello"])
        .with_provider_options(json!({"output_dimension": 256, "output_dtype": "float"}))
        .provider("mistral")
        .model(MODEL)
        .generate()
        .await
        .unwrap();

    let data = body(&http.sent()[0]);
    assert_eq!(data["output_dimension"], 256);
    assert_eq!(data["output_dtype"], "float");
    assert_eq!(data["model"], MODEL);
}

//! Ported from tests/Feature/Providers/AzureOpenAi/EmbeddingTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::embeddings::{EmbeddingsResponse, PendingEmbeddingsGeneration};
use laravel_ai_rs::{Embeddings, Error};
use serde_json::{Value, json};

use crate::helpers::{self, PROVIDER, body};

fn app() -> Application {
    helpers::app_with(|settings| {
        settings.insert("embedding_deployment".into(), "text-embedding-3-small".into());
    })
}

/// `fakeAzureEmbeddingsResponse()`.
fn embeddings_response() -> FakeResponse {
    client::response().json(json!({
        "id": "embd-123",
        "object": "list",
        "model": "text-embedding-3-small",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
        "usage": {"prompt_tokens": 10},
    }))
}

async fn embed(pending: PendingEmbeddingsGeneration) -> Result<EmbeddingsResponse, Error> {
    pending.provider(PROVIDER).model("text-embedding-3-small").generate().await
}

async fn embed_with_error(kind: &str, message: &str, status: u16) -> Error {
    let _http = client::fake().with(
        "my-resource.cognitiveservices.azure.com/*",
        client::response().status(status).json(json!({"error": {"type": kind, "message": message}})),
    );
    embed(Embeddings::of(["Hello"])).await.unwrap_err()
}

#[laravel::test(app = app)]
async fn embeddings_request_includes_model_input_and_dimensions(_app: Application) {
    let http = client::fake().with("*", embeddings_response());

    embed(Embeddings::of(["Hello world"]).dimensions(1536)).await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["model"] == "text-embedding-3-small" && body["input"] == json!(["Hello world"]) && body["dimensions"] == 1536
    });
}

#[laravel::test(app = app)]
async fn embeddings_request_uses_the_v1_embeddings_endpoint(_app: Application) {
    let http = client::fake().with("*", embeddings_response());

    embed(Embeddings::of(["Hello"])).await.unwrap();

    http.assert_sent(|request| request.url().contains("/openai/v1/embeddings"));
}

#[laravel::test(app = app)]
async fn embeddings_response_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", embeddings_response());

    let response = embed(Embeddings::of(["Hello world"])).await.unwrap();

    assert_eq!(response.embeddings.len(), 1);
    assert_eq!(response.embeddings[0].len(), 3);
    assert_eq!(response.usage.input_tokens, 10);
    assert_eq!(response.meta.provider.as_deref(), Some(PROVIDER));
}

#[laravel::test(app = app)]
async fn embeddings_request_sends_api_key_header(_app: Application) {
    let http = client::fake().with("*", embeddings_response());

    embed(Embeddings::of(["Hello"])).await.unwrap();

    http.assert_sent(|request| request.header("api-key") == Some("test-key"));
}

#[laravel::test(app = app)]
async fn embeddings_request_does_not_include_api_version_query_parameter(_app: Application) {
    let http = client::fake().with("*", embeddings_response());

    embed(Embeddings::of(["Hello"])).await.unwrap();

    http.assert_sent(|request| !request.url().contains("api-version"));
}

#[laravel::test(app = app)]
async fn multiple_inputs_return_multiple_embeddings(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "id": "embd-123",
            "object": "list",
            "model": "text-embedding-3-small",
            "data": [
                {"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]},
                {"object": "embedding", "index": 1, "embedding": [0.4, 0.5, 0.6]},
            ],
            "usage": {"prompt_tokens": 20},
        })),
    );

    let response = embed(Embeddings::of(["Hello", "World"])).await.unwrap();

    assert_eq!(response.embeddings.len(), 2);
}

#[laravel::test(app = app)]
async fn embeddings_are_returned_in_input_order_even_when_the_response_is_shuffled(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "id": "embd-123",
            "object": "list",
            "model": "text-embedding-3-small",
            "data": [
                {"object": "embedding", "index": 2, "embedding": [0.7, 0.8, 0.9]},
                {"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]},
                {"object": "embedding", "index": 1, "embedding": [0.4, 0.5, 0.6]},
            ],
            "usage": {"prompt_tokens": 30},
        })),
    );

    let response = embed(Embeddings::of(["Hello", "World", "Again"])).await.unwrap();

    assert_eq!(response.embeddings, [vec![0.1, 0.2, 0.3], vec![0.4, 0.5, 0.6], vec![0.7, 0.8, 0.9]]);
}

#[laravel::test(app = app)]
async fn embeddings_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = embed_with_error("rate_limit_error", "Rate limit exceeded", 429).await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn embeddings_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = embed_with_error("server_error", "The server is currently overloaded. Please try again later.", 503).await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn embeddings_http_error_response_throws_request_exception(_app: Application) {
    let error = embed_with_error("invalid_request_error", "Invalid input", 400).await;

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn embeddings_request_includes_provider_options_in_the_request_body(_app: Application) {
    let http = client::fake().with("*", embeddings_response());

    embed(Embeddings::of(["Hello"]).with_provider_options(json!({"encoding_format": "base64", "user": "tester"}))).await.unwrap();

    http.assert_sent(|request| {
        let body: Value = body(request);
        body["encoding_format"] == "base64" && body["user"] == "tester" && body["model"] == "text-embedding-3-small"
    });
}

//! Ported from tests/Feature/Providers/OpenAi/EmbeddingTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::embeddings::EmbeddingsResponse;
use laravel_ai_rs::{Embeddings, Error};
use serde_json::{Value, json};

use crate::common::openai::{self, body};

fn embedding_response() -> FakeResponse {
    client::response().json(json!({
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
        "usage": {"prompt_tokens": 10},
    }))
}

async fn embed(inputs: &[&str]) -> Result<EmbeddingsResponse, Error> {
    Embeddings::of(inputs.iter().copied()).provider("openai").model("text-embedding-3-small").generate().await
}

#[laravel::test(app = openai::app)]
async fn embeddings_request_includes_model_input_and_dimensions(_app: Application) {
    let http = client::fake().with("*", embedding_response());

    Embeddings::of(["Hello world"]).dimensions(768).provider("openai").model("text-embedding-3-small").generate().await.unwrap();

    let sent = http.sent();
    let data = body(&sent[0]);
    assert_eq!(data["model"], "text-embedding-3-small");
    assert_eq!(data["input"], json!(["Hello world"]));
    assert_eq!(data["dimensions"], 768);
    assert_eq!(sent[0].url(), "https://api.openai.com/v1/embeddings");
}

#[laravel::test(app = openai::app)]
async fn embeddings_response_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", embedding_response());

    let response = embed(&["Hello world"]).await.unwrap();

    assert_eq!(response.embeddings, [vec![0.1, 0.2, 0.3]]);
    assert_eq!(response.usage.input_tokens, 10);
    assert_eq!(response.meta.provider.as_deref(), Some("openai"));
    assert_eq!(response.meta.model.as_deref(), Some("text-embedding-3-small"));
}

#[laravel::test(app = openai::app)]
async fn embeddings_expose_the_raw_http_response(_app: Application) {
    let _http = client::fake().with("*", embedding_response());

    let response = embed(&["Hello world"]).await.unwrap();

    let raw: Value = serde_json::from_str(&response.raw.expect("a raw response").body).unwrap();
    assert_eq!(raw["usage"]["prompt_tokens"], 10);
}

#[laravel::test(app = openai::app)]
async fn multiple_inputs_return_multiple_embeddings(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "object": "list",
            "data": [
                {"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]},
                {"object": "embedding", "index": 1, "embedding": [0.4, 0.5, 0.6]},
            ],
            "usage": {"prompt_tokens": 20},
        })),
    );

    let response = embed(&["Hello", "World"]).await.unwrap();

    assert_eq!(response.len(), 2);
    assert_eq!(response.embeddings[1], [0.4, 0.5, 0.6]);
}

#[laravel::test(app = openai::app)]
async fn embeddings_are_returned_in_input_order_even_when_the_response_is_shuffled(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "object": "list",
            "data": [
                {"object": "embedding", "index": 2, "embedding": [0.7, 0.8, 0.9]},
                {"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]},
                {"object": "embedding", "index": 1, "embedding": [0.4, 0.5, 0.6]},
            ],
            "usage": {"prompt_tokens": 30},
        })),
    );

    let response = embed(&["Hello", "World", "Again"]).await.unwrap();

    assert_eq!(response.embeddings, [vec![0.1, 0.2, 0.3], vec![0.4, 0.5, 0.6], vec![0.7, 0.8, 0.9]]);
}

#[laravel::test(app = openai::app)]
async fn embeddings_request_sends_bearer_token(_app: Application) {
    let http = client::fake().with("*", embedding_response());

    embed(&["Hello"]).await.unwrap();

    assert_eq!(http.sent()[0].header("Authorization"), Some("Bearer test-key"));
}

#[laravel::test(app = openai::app)]
async fn embeddings_use_default_model_when_none_specified(_app: Application) {
    let http = client::fake().with("*", embedding_response());

    Embeddings::of(["Hello"]).provider("openai").generate().await.unwrap();

    assert_eq!(body(&http.sent()[0])["model"], "text-embedding-3-small");
}

#[laravel::test(app = openai::app)]
async fn embeddings_default_to_1536_dimensions_when_none_specified(_app: Application) {
    let http = client::fake().with("*", embedding_response());

    embed(&["Hello"]).await.unwrap();

    assert_eq!(body(&http.sent()[0])["dimensions"], 1536);
}

#[laravel::test(app = openai::app)]
async fn embeddings_request_includes_provider_options_in_the_request_body(_app: Application) {
    let http = client::fake().with("*", embedding_response());

    Embeddings::of(["Hello"])
        .with_provider_options(json!({"encoding_format": "base64", "user": "tester"}))
        .provider("openai")
        .model("text-embedding-3-small")
        .generate()
        .await
        .unwrap();

    let data = body(&http.sent()[0]);
    assert_eq!(data["encoding_format"], "base64");
    assert_eq!(data["user"], "tester");
    assert_eq!(data["model"], "text-embedding-3-small");
}

#[laravel::test(app = openai::app)]
async fn provider_options_cannot_override_framework_controlled_keys(_app: Application) {
    let http = client::fake().with("*", embedding_response());

    Embeddings::of(["Hello"])
        .with_provider_options(json!({"model": "hijacked", "input": ["hijacked"], "dimensions": 1}))
        .provider("openai")
        .model("text-embedding-3-small")
        .generate()
        .await
        .unwrap();

    let data = body(&http.sent()[0]);
    assert_eq!(data["model"], "text-embedding-3-small");
    assert_eq!(data["input"], json!(["Hello"]));
    assert_eq!(data["dimensions"], 1536);
}

async fn embed_with_error(kind: &str, message: &str, status: u16) -> Error {
    let _http = client::fake().with("api.openai.com/*", client::response().status(status).json(json!({"error": {"type": kind, "message": message}})));
    embed(&["Hello"]).await.unwrap_err()
}

#[laravel::test(app = openai::app)]
async fn embeddings_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = embed_with_error("rate_limit_error", "Rate limit exceeded", 429).await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = openai::app)]
async fn embeddings_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = embed_with_error("server_error", "The server is currently overloaded. Please try again later.", 503).await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = openai::app)]
async fn embeddings_http_error_response_throws_request_exception(_app: Application) {
    let error = embed_with_error("invalid_request_error", "Unauthorized", 401).await;

    // PHP's InvalidApiKeyException is a RequestException.
    assert!(matches!(error, Error::Request(_) | Error::InvalidApiKey { .. }), "{error:?}");
}

//! Ported from tests/Feature/Providers/OpenRouter/EmbeddingsTest.php.
//!
//! PHP calls `Ai::instance('openrouter')->embeddings()`; the Rust port goes through
//! `Embeddings::of()`, which resolves the provider's default model and dimensions the same way.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Embeddings, Error};
use serde_json::{Value, json};

use crate::helpers::{self, HOST, body};

fn embeddings_response(data: Value, usage: Value) -> FakeResponse {
    client::response().json(json!({"object": "list", "data": data, "usage": usage}))
}

fn single() -> FakeResponse {
    embeddings_response(json!([{"object": "embedding", "index": 0, "embedding": [0.1]}]), json!({"prompt_tokens": 1}))
}

async fn embeddings_error(response: Value, status: u16) -> Error {
    let _http = client::fake().with(HOST, client::response().status(status).json(response));
    Embeddings::of(["Hello"]).provider("openrouter").generate().await.unwrap_err()
}

#[laravel::test(app = helpers::app)]
async fn embeddings_request_is_correctly_formatted(_app: Application) {
    let http = client::fake().with(
        "*",
        embeddings_response(json!([{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}]), json!({"prompt_tokens": 5})),
    );

    Embeddings::of(["Hello world"]).provider("openrouter").generate().await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["model"] == "google/gemini-embedding-001"
            && body["input"] == json!(["Hello world"])
            && body["dimensions"] == 1536
            && request.url().contains("embeddings")
    });
}

#[laravel::test(app = helpers::app)]
async fn embeddings_response_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with(
        "*",
        embeddings_response(
            json!([
                {"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]},
                {"object": "embedding", "index": 1, "embedding": [0.4, 0.5, 0.6]},
            ]),
            json!({"prompt_tokens": 10}),
        ),
    );

    let response = Embeddings::of(["Hello", "World"]).provider("openrouter").generate().await.unwrap();

    assert_eq!(response.embeddings.len(), 2);
    assert_eq!(response.embeddings[0], vec![0.1, 0.2, 0.3]);
    assert_eq!(response.embeddings[1], vec![0.4, 0.5, 0.6]);
    assert_eq!(response.usage.input_tokens, 10);
}

#[laravel::test(app = helpers::app)]
async fn embeddings_expose_provider_specific_usage_from_the_raw_response(_app: Application) {
    let _http = client::fake().with(
        "*",
        embeddings_response(json!([{"object": "embedding", "index": 0, "embedding": [0.1]}]), json!({"prompt_tokens": 1, "cost": 0.000013})),
    );

    let response = Embeddings::of(["Hello"]).provider("openrouter").generate().await.unwrap();

    assert_eq!(response.raw.as_ref().unwrap().json()["usage"]["cost"], 0.000013);
}

#[laravel::test(app = helpers::app)]
async fn embeddings_request_sends_bearer_token(_app: Application) {
    let http = client::fake().with("*", single());

    Embeddings::of(["test"]).provider("openrouter").generate().await.unwrap();

    http.assert_sent(|request| request.header("Authorization") == Some("Bearer test-key"));
}

#[laravel::test(app = helpers::app)]
async fn embeddings_request_uses_openrouter_base_url(_app: Application) {
    let http = client::fake().with("*", single());

    Embeddings::of(["test"]).provider("openrouter").generate().await.unwrap();

    http.assert_sent(|request| request.url() == "https://openrouter.ai/api/v1/embeddings");
}

#[laravel::test(app = helpers::app)]
async fn embeddings_request_includes_provider_options_in_the_request_body(_app: Application) {
    let http = client::fake().with("*", single());

    Embeddings::of(["Hello"]).provider("openrouter").with_provider_options(json!({"encoding_format": "base64"})).generate().await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["encoding_format"] == "base64" && body["input"] == json!(["Hello"])
    });
}

#[laravel::test(app = helpers::app)]
async fn embeddings_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = embeddings_error(json!({"error": {"message": "Rate limited"}}), 429).await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn embeddings_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = embeddings_error(json!({"error": {"message": "Server overloaded"}}), 503).await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn embeddings_error_in_200_response_throws_ai_exception(_app: Application) {
    let error = embeddings_error(json!({"error": {"type": "invalid_request_error", "message": "The model does not exist."}}), 200).await;

    assert!(matches!(&error, Error::Ai(message) if message.contains("OpenRouter Error")), "{error:?}");
}

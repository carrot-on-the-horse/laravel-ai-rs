//! Ported from tests/Feature/Providers/Jina/EmbeddingTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::embeddings::PendingEmbeddingsGeneration;
use laravel_ai_rs::{Embeddings, Error};
use serde_json::{Value, json};

use crate::app;

const MODEL: &str = "jina-embeddings-v4";

fn embeddings_response() -> FakeResponse {
    client::response().json(json!({
        "model": MODEL,
        "object": "list",
        "usage": {"total_tokens": 10},
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
    }))
}

/// Generates against the default fake and returns the request's body.
async fn sent_body(pending: PendingEmbeddingsGeneration) -> (client::Request, Value) {
    let http = client::fake().with("*", embeddings_response());
    pending.generate().await.unwrap();
    let request = http.sent()[0].clone();
    let body = request.json().unwrap_or_default();
    (request, body)
}

#[laravel::test(app = app)]
async fn embeddings_request_includes_model_input_and_dimensions(_app: Application) {
    let (request, data) = sent_body(Embeddings::of(["Hello world"]).dimensions(1024).provider("jina").model(MODEL)).await;

    assert_eq!(data["model"], MODEL);
    assert_eq!(data["input"][0]["text"], "Hello world");
    assert_eq!(data["dimensions"], 1024);
    assert_eq!(data["task"], "retrieval.passage");
    assert_eq!(request.url(), "https://api.jina.ai/v1/embeddings");
}

#[laravel::test(app = app)]
async fn embeddings_response_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", embeddings_response());

    let response = Embeddings::of(["Hello world"]).provider("jina").model(MODEL).generate().await.unwrap();

    assert_eq!(response.embeddings, [vec![0.1, 0.2, 0.3]]);
    assert_eq!(response.usage.input_tokens, 10);
    assert_eq!(response.meta.provider.as_deref(), Some("jina"));
    assert_eq!(response.meta.model.as_deref(), Some(MODEL));
}

#[laravel::test(app = app)]
async fn embeddings_request_sends_bearer_token(_app: Application) {
    let (request, _) = sent_body(Embeddings::of(["Hello"]).provider("jina").model(MODEL)).await;

    assert!(request.has_header("Authorization", "Bearer test-key"));
}

#[laravel::test(app = app)]
async fn embeddings_use_default_model_when_none_specified(_app: Application) {
    let (_, data) = sent_body(Embeddings::of(["Hello"]).provider("jina")).await;

    assert_eq!(data["model"], MODEL);
}

#[laravel::test(app = app)]
async fn embeddings_throw_when_the_api_returns_an_error(_app: Application) {
    let _http = client::fake().with("*", client::response().json(json!({"detail": "unauthorized"})).status(401));

    let error = Embeddings::of(["Hello"]).provider("jina").model(MODEL).generate().await.unwrap_err();

    // PHP's InvalidApiKeyException is a RequestException.
    assert!(matches!(error, Error::Request(_) | Error::InvalidApiKey { .. }), "{error:?}");
}

#[laravel::test(app = app)]
async fn multiple_inputs_return_multiple_embeddings(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "model": MODEL,
            "object": "list",
            "usage": {"total_tokens": 20},
            "data": [
                {"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]},
                {"object": "embedding", "index": 1, "embedding": [0.4, 0.5, 0.6]},
            ],
        })),
    );

    let response = Embeddings::of(["Hello", "World"]).provider("jina").model(MODEL).generate().await.unwrap();

    assert_eq!(response.len(), 2);
    assert_eq!(response.embeddings[1], [0.4, 0.5, 0.6]);
}

#[laravel::test(app = app)]
async fn embeddings_default_to_2048_dimensions_when_none_specified(_app: Application) {
    let (_, data) = sent_body(Embeddings::of(["Hello"]).provider("jina").model(MODEL)).await;

    assert_eq!(data["dimensions"], 2048);
}

#[laravel::test(app = app)]
async fn embeddings_request_includes_provider_options_and_overrides_default_task(_app: Application) {
    let (_, data) = sent_body(
        Embeddings::of(["Hello"])
            .with_provider_options(json!({"task": "retrieval.query", "late_chunking": true}))
            .provider("jina")
            .model(MODEL),
    )
    .await;

    assert_eq!(data["task"], "retrieval.query");
    assert_eq!(data["late_chunking"], true);
    assert_eq!(data["model"], MODEL);
}

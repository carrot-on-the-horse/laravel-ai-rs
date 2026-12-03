//! Ported from tests/Feature/Providers/OpenAiCompatible/EmbeddingsTest.php.
//!
//! PHP calls `Ai::instance('openai-compatible')->embeddings()`; the Rust port goes through
//! `Embeddings::of()`, which resolves the provider's default model and dimensions the same way.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::embeddings::{EmbeddingsResponse, PendingEmbeddingsGeneration};
use laravel_ai_rs::{Embeddings, Error};
use serde_json::{Value, json};

use crate::helpers::{self, URL, body};

const PROVIDER: &str = "openai-compatible";

fn settings() -> Value {
    json!({
        "driver": "openai-compatible",
        "url": URL,
        "key": "test-key",
        "models": {
            "text": {"default": "local-model"},
            "embeddings": {"default": "local-embeddings-model", "dimensions": 768},
        },
    })
}

fn app() -> Application {
    helpers::app_with(settings())
}

fn null_key_app() -> Application {
    let mut settings = settings();
    settings["key"] = Value::Null;
    helpers::app_with(settings)
}

fn no_embeddings_model_app() -> Application {
    helpers::app_with(json!({"driver": "openai-compatible", "url": URL, "key": "test-key"}))
}

fn no_dimensions_app() -> Application {
    helpers::app_with(json!({"driver": "openai-compatible", "url": URL, "key": "test-key", "models": {"embeddings": {"default": "local-embeddings-model"}}}))
}

fn keyless_no_dimensions_app() -> Application {
    helpers::app_with(json!({"driver": "openai-compatible", "url": URL, "models": {"embeddings": {"default": "local-embeddings-model"}}}))
}

fn one_embedding() -> FakeResponse {
    client::response().json(json!({
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1]}],
        "usage": {"prompt_tokens": 1},
    }))
}

async fn embed(pending: PendingEmbeddingsGeneration) -> Result<EmbeddingsResponse, Error> {
    pending.provider(PROVIDER).generate().await
}

#[laravel::test(app = app)]
async fn embeddings_request_is_correctly_formatted(_app: Application) {
    let http = client::fake().with(
        "*",
        client::response().json(json!({
            "object": "list",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
            "usage": {"prompt_tokens": 5},
        })),
    );

    embed(Embeddings::of(["Hello world"])).await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["model"] == "local-embeddings-model"
            && body["input"] == json!(["Hello world"])
            && body["dimensions"] == 768
            && request.url() == "http://localhost:1234/v1/embeddings"
    });
}

#[laravel::test(app = app)]
async fn embeddings_response_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "object": "list",
            "data": [
                {"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]},
                {"object": "embedding", "index": 1, "embedding": [0.4, 0.5, 0.6]},
            ],
            "usage": {"prompt_tokens": 10},
        })),
    );

    let response = embed(Embeddings::of(["Hello", "World"])).await.unwrap();

    assert_eq!(response.embeddings, [vec![0.1, 0.2, 0.3], vec![0.4, 0.5, 0.6]]);
    assert_eq!(response.usage.input_tokens, 10);
    assert_eq!(response.meta.provider.as_deref(), Some(PROVIDER));
}

#[laravel::test(app = app)]
async fn embeddings_request_sends_bearer_token(_app: Application) {
    let http = client::fake().with("*", one_embedding());

    embed(Embeddings::of(["test"])).await.unwrap();

    http.assert_sent(|request| request.header("Authorization") == Some("Bearer test-key"));
}

#[laravel::test(app = null_key_app)]
async fn embeddings_request_omits_authorization_header_when_no_key_is_configured(_app: Application) {
    let http = client::fake().with("*", one_embedding());

    embed(Embeddings::of(["test"])).await.unwrap();

    http.assert_sent(|request| request.header("Authorization").is_none());
}

#[laravel::test(app = app)]
async fn embeddings_request_includes_provider_options_in_the_request_body(_app: Application) {
    let http = client::fake().with("*", one_embedding());

    embed(Embeddings::of(["Hello"]).with_provider_options(json!({"user": "test-user"}))).await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["user"] == "test-user" && body["input"] == json!(["Hello"])
    });
}

#[laravel::test(app = app)]
async fn embeddings_reject_response_formats_that_do_not_return_float_vectors(_app: Application) {
    let _http = client::fake().with("*", one_embedding());

    let error = embed(Embeddings::of(["Hello"]).with_provider_options(json!({"encoding_format": "base64"}))).await.unwrap_err();

    assert!(matches!(&error, Error::InvalidArgument(message) if message.contains("only supports float embedding responses")), "{error:?}");
}

#[laravel::test(app = no_embeddings_model_app)]
async fn throws_when_no_default_embeddings_model_is_configured_and_none_is_passed(_app: Application) {
    let _http = client::fake().with("*", one_embedding());

    let error = embed(Embeddings::of(["Hello"])).await.unwrap_err();

    assert!(matches!(&error, Error::InvalidArgument(message) if message.contains("requires a default embeddings model")), "{error:?}");
}

#[laravel::test(app = no_dimensions_app)]
async fn embeddings_request_omits_dimensions_when_none_are_configured(_app: Application) {
    let http = client::fake().with("*", one_embedding());

    embed(Embeddings::of(["Hello"])).await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["model"] == "local-embeddings-model" && body.get("dimensions").is_none()
    });
}

#[laravel::test(app = no_embeddings_model_app)]
async fn embeddings_request_omits_dimensions_when_an_explicit_model_is_passed(_app: Application) {
    let http = client::fake().with("*", one_embedding());

    embed(Embeddings::of(["Hello"]).model("explicit-embeddings-model")).await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["model"] == "explicit-embeddings-model" && body.get("dimensions").is_none()
    });
}

#[laravel::test(app = keyless_no_dimensions_app)]
async fn automatic_embedding_fakes_require_dimensions_when_the_model_dimensions_are_unknown(_app: Application) {
    let _fake = Embeddings::fake(());

    let error = embed(Embeddings::of(["Hello"])).await.unwrap_err();

    assert!(error.to_string().contains("Unable to generate fake embeddings without positive dimensions"), "{error:?}");
}

#[laravel::test(app = app)]
async fn embeddings_reject_responses_with_missing_vectors(_app: Application) {
    let _http = client::fake().with("*", client::response().json(json!({"object": "list", "usage": {"prompt_tokens": 1}})));

    let error = embed(Embeddings::of(["Hello"])).await.unwrap_err();

    assert!(matches!(&error, Error::Ai(message) if message.contains("expected number of embeddings")), "{error:?}");
}

#[laravel::test(app = app)]
async fn embeddings_reject_malformed_vectors(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "object": "list",
            "data": [{"object": "embedding", "index": 0, "embedding": ["invalid"]}],
            "usage": {"prompt_tokens": 1},
        })),
    );

    let error = embed(Embeddings::of(["Hello"])).await.unwrap_err();

    assert!(matches!(&error, Error::Ai(message) if message.contains("invalid embedding vector")), "{error:?}");
}

#[laravel::test(app = app)]
async fn embeddings_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let _http = client::fake().with("*", client::response().status(429).json(json!({"error": {"message": "Rate limited"}})));

    let error = embed(Embeddings::of(["Hello"])).await.unwrap_err();

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn embeddings_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let _http = client::fake().with("*", client::response().status(503).json(json!({"error": {"message": "Server overloaded"}})));

    let error = embed(Embeddings::of(["Hello"])).await.unwrap_err();

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn embeddings_error_in_200_response_throws_ai_exception(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({"error": {"type": "invalid_request_error", "message": "The model does not exist."}})),
    );

    let error = embed(Embeddings::of(["Hello"])).await.unwrap_err();

    assert!(matches!(&error, Error::Ai(message) if message.contains("OpenAI-compatible Error")), "{error:?}");
}

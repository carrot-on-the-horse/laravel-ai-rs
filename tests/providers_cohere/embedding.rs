//! Ported from tests/Feature/Providers/Cohere/EmbeddingTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::{Embeddings, Error};
use serde_json::{Value, json};

fn app() -> Application {
    crate::common::configure()
        .with_config(|config, _| {
            config.section_mut::<AiConfig>().provider_mut("cohere").insert("key".into(), "test-key".into());
        })
        .create()
}

fn embeddings_response() -> FakeResponse {
    client::response().json(json!({"embeddings": {"float": [[0.1, 0.2, 0.3]]}, "meta": {"billed_units": {"input_tokens": 10}}}))
}

fn body(request: &client::Request) -> Value {
    request.json().unwrap_or_default()
}

#[laravel::test(app = app)]
async fn embeddings_request_includes_model_texts_input_type_and_embedding_types(_app: Application) {
    let http = client::fake().with("*", embeddings_response());

    Embeddings::of(["Hello world"]).provider("cohere").model("embed-v4.0").generate().await.unwrap();

    let sent = http.sent();
    let data = body(&sent[0]);
    assert_eq!(data["model"], "embed-v4.0");
    assert_eq!(data["texts"], json!(["Hello world"]));
    assert_eq!(data["input_type"], "search_document");
    assert_eq!(data["embedding_types"], json!(["float"]));
    assert_eq!(sent[0].url(), "https://api.cohere.com/v2/embed");
}

#[laravel::test(app = app)]
async fn embeddings_response_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", embeddings_response());

    let response = Embeddings::of(["Hello world"]).provider("cohere").model("embed-v4.0").generate().await.unwrap();

    assert_eq!(response.embeddings, [vec![0.1, 0.2, 0.3]]);
    assert_eq!(response.usage.input_tokens, 10);
    assert_eq!(response.meta.provider.as_deref(), Some("cohere"));
    assert_eq!(response.meta.model.as_deref(), Some("embed-v4.0"));
}

#[laravel::test(app = app)]
async fn embeddings_request_sends_bearer_token(_app: Application) {
    let http = client::fake().with("*", embeddings_response());

    Embeddings::of(["Hello"]).provider("cohere").model("embed-v4.0").generate().await.unwrap();

    assert_eq!(http.sent()[0].header("Authorization"), Some("Bearer test-key"));
}

#[laravel::test(app = app)]
async fn embeddings_use_default_model_when_none_specified(_app: Application) {
    let http = client::fake().with("*", embeddings_response());

    Embeddings::of(["Hello"]).provider("cohere").generate().await.unwrap();

    assert_eq!(body(&http.sent()[0])["model"], "embed-v4.0");
}

#[laravel::test(app = app)]
async fn multiple_inputs_return_multiple_embeddings(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({"embeddings": {"float": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]}, "meta": {"billed_units": {"input_tokens": 20}}})),
    );

    let response = Embeddings::of(["Hello", "World"]).provider("cohere").model("embed-v4.0").generate().await.unwrap();

    assert_eq!(response.len(), 2);
    assert_eq!(response.embeddings[1], [0.4, 0.5, 0.6]);
}

#[laravel::test(app = app)]
async fn embeddings_request_includes_provider_options_and_lets_them_override_default_input_type(_app: Application) {
    let http = client::fake().with("*", embeddings_response());

    Embeddings::of(["Hello"])
        .with_provider_options(json!({"input_type": "search_query", "truncate": "END"}))
        .provider("cohere")
        .model("embed-v4.0")
        .generate()
        .await
        .unwrap();

    let data = body(&http.sent()[0]);
    assert_eq!(data["input_type"], "search_query");
    assert_eq!(data["truncate"], "END");
    assert_eq!(data["model"], "embed-v4.0");
    assert_eq!(data["texts"], json!(["Hello"]));
}

#[laravel::test(app = app)]
async fn provider_options_cannot_override_framework_controlled_keys(_app: Application) {
    let http = client::fake().with("*", embeddings_response());

    Embeddings::of(["Hello"])
        .with_provider_options(json!({"model": "hijacked", "texts": ["hijacked"]}))
        .provider("cohere")
        .model("embed-v4.0")
        .generate()
        .await
        .unwrap();

    let data = body(&http.sent()[0]);
    assert_eq!(data["model"], "embed-v4.0");
    assert_eq!(data["texts"], json!(["Hello"]));
}

#[laravel::test(app = app)]
async fn embeddings_throw_when_the_api_returns_an_error(_app: Application) {
    let _http = client::fake().with("*", client::response().status(401).json(json!({"message": "unauthorized"})));

    let error = Embeddings::of(["Hello"]).provider("cohere").model("embed-v4.0").generate().await.unwrap_err();

    // PHP's InvalidApiKeyException is a RequestException.
    assert!(matches!(error, Error::Request(_) | Error::InvalidApiKey { .. }), "{error:?}");
}

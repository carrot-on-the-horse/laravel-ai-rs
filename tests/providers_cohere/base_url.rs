//! Ported from tests/Feature/Providers/Cohere/BaseUrlTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Embeddings, Promptable, Reranking, agent};
use serde_json::json;

use crate::{app_with, text, text_app};

fn embeddings_response() -> FakeResponse {
    client::response().json(json!({"embeddings": {"float": [[0.1, 0.2, 0.3]]}, "meta": {"billed_units": {"input_tokens": 5}}}))
}

fn custom_app() -> Application {
    app_with(|settings| {
        settings.insert("url".into(), "http://localhost:8080/v2".into());
    })
}

#[laravel::test(app = custom_app)]
async fn cohere_embedding_requests_use_the_configured_base_url(_app: Application) {
    let http = client::fake().with("*", embeddings_response());

    Embeddings::of(["Hello"]).provider("cohere").model("embed-v4.0").generate().await.unwrap();

    http.assert_sent(|request| request.url() == "http://localhost:8080/v2/embed");
}

#[laravel::test(app = custom_app)]
async fn cohere_reranking_requests_use_the_configured_base_url(_app: Application) {
    let http = client::fake().with(
        "*",
        client::response().json(json!({"results": [{"index": 0, "relevance_score": 0.9}], "meta": {"billed_units": {"search_units": 1}}})),
    );

    Reranking::of(["doc1"]).provider("cohere").model("rerank-v3.5").rerank("What is AI?").await.unwrap();

    http.assert_sent(|request| request.url() == "http://localhost:8080/v2/rerank");
}

#[laravel::test(app = custom_app)]
async fn cohere_text_requests_use_the_configured_base_url(_app: Application) {
    let http = client::fake().with("*", text("Hello"));

    agent().prompt("Hello").provider("cohere").await.unwrap();

    http.assert_sent(|request| request.url() == "http://localhost:8080/v2/chat");
}

#[laravel::test(app = text_app)]
async fn cohere_requests_fall_back_to_the_default_base_url(_app: Application) {
    let http = client::fake().with("*", embeddings_response());

    Embeddings::of(["Hello"]).provider("cohere").model("embed-v4.0").generate().await.unwrap();

    http.assert_sent(|request| request.url() == "https://api.cohere.com/v2/embed");
}

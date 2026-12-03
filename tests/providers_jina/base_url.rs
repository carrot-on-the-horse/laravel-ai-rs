//! Ported from tests/Feature/Providers/Jina/BaseUrlTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Embeddings, Reranking};
use serde_json::json;

use crate::app_with;

fn embeddings_response() -> FakeResponse {
    client::response().json(json!({
        "model": "jina-embeddings-v4",
        "data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}],
        "usage": {"total_tokens": 5},
    }))
}

fn reranking_response() -> FakeResponse {
    client::response().json(json!({"model": "jina-reranker-v3", "results": [{"index": 0, "relevance_score": 0.9}]}))
}

fn local_app() -> Application {
    app_with(|settings| {
        settings.insert("url".into(), "http://localhost:8080/v1".into());
    })
}

fn default_app() -> Application {
    app_with(|settings| {
        settings.remove("url");
    })
}

#[laravel::test(app = local_app)]
async fn jina_embedding_requests_use_the_configured_base_url(_app: Application) {
    let http = client::fake().with("*", embeddings_response());

    Embeddings::of(["Hello"]).provider("jina").model("jina-embeddings-v4").generate().await.unwrap();

    assert_eq!(http.sent()[0].url(), "http://localhost:8080/v1/embeddings");
}

#[laravel::test(app = local_app)]
async fn jina_reranking_requests_use_the_configured_base_url(_app: Application) {
    let http = client::fake().with("*", reranking_response());

    Reranking::of(["doc1"]).provider("jina").model("jina-reranker-v3").rerank("What is AI?").await.unwrap();

    assert_eq!(http.sent()[0].url(), "http://localhost:8080/v1/rerank");
}

#[laravel::test(app = default_app)]
async fn jina_requests_fall_back_to_the_default_base_url(_app: Application) {
    let http = client::fake().with("*", embeddings_response());

    Embeddings::of(["Hello"]).provider("jina").model("jina-embeddings-v4").generate().await.unwrap();

    assert_eq!(http.sent()[0].url(), "https://api.jina.ai/v1/embeddings");
}

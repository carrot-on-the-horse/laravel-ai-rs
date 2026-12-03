//! Ported from tests/Feature/Providers/VoyageAi/BaseUrlTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Embeddings, Reranking};
use serde_json::json;

use crate::app_with;

fn embeddings_response() -> FakeResponse {
    client::response().json(json!({
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
        "model": "voyage-4",
        "usage": {"total_tokens": 5},
    }))
}

fn reranking_response() -> FakeResponse {
    client::response().json(json!({
        "object": "list",
        "data": [{"index": 0, "relevance_score": 0.9}],
        "model": "rerank-2.5-lite",
        "usage": {"total_tokens": 5},
    }))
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
async fn voyageai_embedding_requests_use_the_configured_base_url(_app: Application) {
    let http = client::fake().with("*", embeddings_response());

    Embeddings::of(["Hello"]).provider("voyageai").model("voyage-4").generate().await.unwrap();

    assert_eq!(http.sent()[0].url(), "http://localhost:8080/v1/embeddings");
}

#[laravel::test(app = local_app)]
async fn voyageai_reranking_requests_use_the_configured_base_url(_app: Application) {
    let http = client::fake().with("*", reranking_response());

    Reranking::of(["doc1"]).provider("voyageai").model("rerank-2.5-lite").rerank("What is AI?").await.unwrap();

    assert_eq!(http.sent()[0].url(), "http://localhost:8080/v1/rerank");
}

#[laravel::test(app = default_app)]
async fn voyageai_requests_fall_back_to_the_default_base_url(_app: Application) {
    let http = client::fake().with("*", embeddings_response());

    Embeddings::of(["Hello"]).provider("voyageai").model("voyage-4").generate().await.unwrap();

    assert_eq!(http.sent()[0].url(), "https://api.voyageai.com/v1/embeddings");
}

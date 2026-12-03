//! Ported from tests/Feature/Providers/CustomHeadersTest.php.

mod common;

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Embeddings;
use laravel_ai_rs::config::AiConfig;
use serde_json::{Value, json};

fn app_with_headers(headers: Value) -> Application {
    common::configure()
        .with_config(move |config, _| {
            let voyage = config.section_mut::<AiConfig>().provider_mut("voyageai");
            voyage.insert("key".into(), "test-key".into());
            voyage.insert("headers".into(), headers.clone());
        })
        .create()
}

fn fake() -> client::HttpFake {
    client::fake().with(
        "*",
        client::response().json(json!({
            "object": "list",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, 0.3]}],
            "model": "voyage-4",
            "usage": {"total_tokens": 5},
        })),
    )
}

/// The values of `name` on every request sent.
fn sent_header(http: &client::HttpFake, name: &str) -> Vec<Vec<String>> {
    http.sent()
        .iter()
        .map(|request| request.headers().get_all(name).iter().map(|v| v.to_str().unwrap().to_string()).collect())
        .collect()
}

fn session_affinity_app() -> Application {
    app_with_headers(json!({"X-Session-Affinity": "abc-123"}))
}

#[laravel::test(app = session_affinity_app)]
async fn configured_headers_are_sent_with_provider_requests(_app: Application) {
    let http = fake();

    Embeddings::of(["Hello"]).provider("voyageai").model("voyage-4").generate().await.unwrap();

    assert!(sent_header(&http, "X-Session-Affinity").contains(&vec!["abc-123".to_string()]));
}

fn proxy_token_app() -> Application {
    app_with_headers(json!({"authorization": "Bearer proxy-token"}))
}

#[laravel::test(app = proxy_token_app)]
async fn configured_headers_override_gateway_default_headers(_app: Application) {
    let http = fake();

    Embeddings::of(["Hello"]).provider("voyageai").model("voyage-4").generate().await.unwrap();

    assert!(sent_header(&http, "Authorization").contains(&vec!["Bearer proxy-token".to_string()]));
}

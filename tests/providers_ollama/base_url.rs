//! Ported from tests/Feature/Providers/Ollama/BaseUrlTest.php.

use laravel::http::client::{self, HttpFake};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Embeddings, Promptable, agent};
use serde_json::json;

use crate::{app_with, text_response};

const CUSTOM_URL: &str = "http://localhost:1234";

/// `configureOllamaProvider($url)`: an empty key, and the URL set or removed.
fn configured(url: Option<&'static str>) -> Application {
    app_with(move |settings| {
        match url {
            Some(url) => settings.insert("url".into(), url.into()),
            None => settings.remove("url"),
        };
    })
}

fn custom_app() -> Application {
    configured(Some(CUSTOM_URL))
}

fn default_app() -> Application {
    configured(None)
}

fn assert_request_sent(http: &HttpFake, method: &str, url: &str) {
    http.assert_sent(|request| request.method().as_str() == method && request.url() == url);
}

#[laravel::test(app = custom_app)]
async fn ollama_text_requests_use_the_configured_base_url(_app: Application) {
    let http = client::fake().with("*", text_response("Hello from local model"));

    let response = agent().prompt("Hello").provider("ollama").await.unwrap();

    assert_eq!(response.text, "Hello from local model");
    http.assert_sent_count(1);
    assert_request_sent(&http, "POST", &format!("{CUSTOM_URL}/api/chat"));
}

#[laravel::test(app = default_app)]
async fn ollama_requests_fall_back_to_the_default_base_url(_app: Application) {
    let http = client::fake().with("*", text_response("Hello from Ollama"));

    let response = agent().prompt("Hello").provider("ollama").await.unwrap();

    assert_eq!(response.text, "Hello from Ollama");
    http.assert_sent_count(1);
    assert_request_sent(&http, "POST", "http://localhost:11434/api/chat");
}

#[laravel::test(app = custom_app)]
async fn ollama_embeddings_use_the_configured_base_url(_app: Application) {
    let http = client::fake().with(
        "*",
        client::response().json(json!({"model": "nomic-embed-text", "embeddings": [[0.1, 0.2, 0.3]], "prompt_eval_count": 5})),
    );

    Embeddings::of(["Hello world"]).provider("ollama").model("nomic-embed-text").generate().await.unwrap();

    assert_request_sent(&http, "POST", &format!("{CUSTOM_URL}/api/embed"));
}

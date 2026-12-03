//! Ported from tests/Feature/Providers/Ollama/ErrorHandlingTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Error, Promptable};
use serde_json::json;

use crate::app;
use crate::common::agents::AssistantAgent;

async fn prompt_error(status: u16, message: &str) -> Error {
    let _http = client::fake().with("localhost:11434/*", client::response().json(json!({"error": message})).status(status));
    AssistantAgent.prompt("Hi").provider("ollama").await.unwrap_err()
}

#[laravel::test(app = app)]
async fn http_error_response_throws_request_exception(_app: Application) {
    let error = prompt_error(400, "model not found").await;

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = prompt_error(429, "rate limit exceeded").await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = prompt_error(503, "server overloaded").await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn error_in_200_response_throws_ai_exception(_app: Application) {
    let error = prompt_error(200, r#"model "unknown-model" not found"#).await;

    assert!(matches!(&error, Error::Ai(message) if message.contains("Ollama Error")), "{error:?}");
}

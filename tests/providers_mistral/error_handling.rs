//! Ported from tests/Feature/Providers/Mistral/ErrorHandlingTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Error, Promptable};
use serde_json::{Value, json};

use crate::app;
use crate::common::agents::AssistantAgent;

async fn prompt_error(data: Value, status: u16) -> Error {
    let _http = client::fake().with("*", client::response().json(data).status(status));
    AssistantAgent.prompt("Hi").provider("mistral").await.unwrap_err()
}

#[laravel::test(app = app)]
async fn http_error_response_throws_request_exception(_app: Application) {
    let error = prompt_error(json!({"object": "error", "message": "Invalid API key", "type": "authentication_error"}), 401).await;

    // PHP's InvalidApiKeyException is a RequestException.
    assert!(matches!(error, Error::Request(_) | Error::InvalidApiKey { .. }), "{error:?}");
}

#[laravel::test(app = app)]
async fn rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = prompt_error(json!({"object": "error", "message": "Rate limit exceeded", "type": "rate_limit_error"}), 429).await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = prompt_error(
        json!({"object": "error", "message": "The server is currently overloaded. Please try again later.", "type": "server_error"}),
        503,
    )
    .await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn error_in_200_response_throws_ai_exception(_app: Application) {
    let error = prompt_error(json!({"object": "error", "error": {"type": "server_error", "message": "Internal server error"}}), 200).await;

    assert!(matches!(&error, Error::Ai(message) if message.contains("Mistral Error")), "{error:?}");
}

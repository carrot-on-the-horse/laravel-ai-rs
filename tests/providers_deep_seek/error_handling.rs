//! Ported from tests/Feature/Providers/DeepSeek/ErrorHandlingTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Error, Promptable};
use serde_json::{Value, json};

use crate::common::agents::AssistantAgent;
use crate::helpers::{self, HOST};

async fn prompt_with(response: Value, status: u16) -> Error {
    let _http = client::fake().with(HOST, client::response().status(status).json(response));

    AssistantAgent.prompt("Hi").provider("deepseek").await.expect_err("the prompt should fail")
}

#[laravel::test(app = helpers::app)]
async fn http_error_response_throws_request_exception(_app: Application) {
    let error = prompt_with(json!({"error": {"type": "invalid_request_error", "message": "max_tokens: must be at least 1"}}), 400).await;

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = prompt_with(json!({"error": {"type": "rate_limit_error", "message": "Rate limit exceeded"}}), 429).await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error =
        prompt_with(json!({"error": {"type": "server_error", "message": "The server is currently overloaded. Please try again later."}}), 503).await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn _402_response_throws_insufficient_credits_exception(_app: Application) {
    let error = prompt_with(
        json!({"error": {"message": "Insufficient Balance", "type": "insufficient_balance_error", "param": null, "code": "insufficient_balance"}}),
        402,
    )
    .await;

    assert!(matches!(error, Error::InsufficientCredits(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn error_in_200_response_throws_ai_exception(_app: Application) {
    let error = prompt_with(json!({"error": {"type": "api_error", "message": "Internal server error"}}), 200).await;

    assert!(matches!(&error, Error::Ai(message) if message.contains("DeepSeek Error")), "{error:?}");
}

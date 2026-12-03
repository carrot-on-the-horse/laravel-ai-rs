//! Ported from tests/Feature/Providers/Groq/ErrorHandlingTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Error, Promptable};
use serde_json::{Value, json};

use crate::common::agents::AssistantAgent;
use crate::helpers::{self, HOST};

async fn prompt(response: client::FakeResponse) -> Error {
    let _http = client::fake().with(HOST, response);

    AssistantAgent.prompt("Hi").provider("groq").await.expect_err("the prompt should fail")
}

async fn prompt_with(response: Value, status: u16) -> Error {
    prompt(client::response().status(status).json(response)).await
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
async fn flex_tier_capacity_exceeded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = prompt_with(json!({"error": {"type": "capacity_exceeded", "message": "Flex tier capacity exceeded. Please try again later."}}), 498).await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn undocumented_gateway_status_code_does_not_fail_over(_app: Application) {
    let error = prompt(client::response().status(524).body("gateway timeout")).await;

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn error_in_200_response_throws_ai_exception(_app: Application) {
    let error = prompt_with(json!({"error": {"type": "api_error", "message": "Internal server error"}}), 200).await;

    assert!(matches!(&error, Error::Ai(message) if message.contains("Groq Error")), "{error:?}");
}

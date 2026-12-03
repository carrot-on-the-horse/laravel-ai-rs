//! Ported from tests/Feature/Providers/OpenRouter/ErrorHandlingTest.php.
//!
//! PHP's `RateLimitedException` and `ProviderOverloadedException` carry the "OpenRouter Error:
//! [code]" message of an error reported in a 200 response; here that message is the variant's text.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Error, Promptable};
use serde_json::{Value, json};

use crate::common::agents::AssistantAgent;
use crate::helpers::{self, HOST};

async fn prompt_with(response: Value, status: u16) -> Error {
    let _http = client::fake().with(HOST, client::response().status(status).json(response));

    AssistantAgent.prompt("Hello").provider("openrouter").await.expect_err("the prompt should fail")
}

#[laravel::test(app = helpers::app)]
async fn http_error_response_throws_request_exception(_app: Application) {
    let error = prompt_with(json!({"error": {"message": "Bad request"}}), 400).await;

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = prompt_with(json!({"error": {"message": "Rate limited"}}), 429).await;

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
    let error =
        prompt_with(json!({"error": {"code": 402, "message": "Insufficient credits. Add more credits at https://openrouter.ai/credits"}}), 402).await;

    assert!(matches!(error, Error::InsufficientCredits(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn error_in_200_response_throws_ai_exception(_app: Application) {
    let error = prompt_with(json!({"error": {"type": "invalid_request_error", "message": "The model does not exist."}}), 200).await;

    assert!(matches!(&error, Error::Ai(message) if message.contains("OpenRouter Error")), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn rate_limit_error_in_200_response_throws_rate_limited_exception(_app: Application) {
    let error = prompt_with(
        json!({"error": {"code": 429, "message": "openai/gpt-5-mini is temporarily rate-limited upstream. Please retry shortly."}}),
        200,
    )
    .await;

    assert!(matches!(&error, Error::RateLimited(message) if message.contains("OpenRouter Error: [429]")), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn overloaded_error_in_200_response_throws_provider_overloaded_exception(_app: Application) {
    let error = prompt_with(json!({"error": {"code": 502, "message": "Provider returned error"}}), 200).await;

    assert!(matches!(&error, Error::ProviderOverloaded(message) if message.contains("OpenRouter Error: [502]")), "{error:?}");
}

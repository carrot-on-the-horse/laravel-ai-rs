//! Ported from tests/Feature/Providers/Anthropic/ErrorHandlingTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Error, Promptable};
use serde_json::json;

use crate::common::agents::AssistantAgent;
use crate::common::anthropic;

async fn prompt_with(kind: &str, message: &str, status: u16) -> Error {
    let response = json!({"type": "error", "error": {"type": kind, "message": message}});
    let _http = client::fake().with("api.anthropic.com/*", client::response().status(status).json(response));

    AssistantAgent.prompt("Hi").provider("anthropic").await.expect_err("the prompt should fail")
}

#[laravel::test(app = anthropic::app)]
async fn http_error_response_throws_request_exception(_app: Application) {
    let error = prompt_with("invalid_request_error", "max_tokens: must be at least 1", 400).await;

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

#[laravel::test(app = anthropic::app)]
async fn rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = prompt_with("rate_limit_error", "Rate limit exceeded", 429).await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = anthropic::app)]
async fn insufficient_credit_response_throws_insufficient_credits_exception(app: Application) {
    let messages = [
        "Your credit balance is too low to access the API.",
        "You have insufficient funds to complete this request.",
        "Your monthly quota exceeded the configured limit.",
        "You have exceeded your current quota, please check your plan.",
        "There is a billing issue with your account; please update your payment method.",
        "You have reached your specified API usage limits. To continue, please adjust your limits.",
    ];
    for message in messages {
        app.scope(async || {
            let error = prompt_with("invalid_request_error", message, 400).await;

            assert!(matches!(error, Error::InsufficientCredits(_)), "{message}: {error:?}");
        })
        .await;
    }
}

#[laravel::test(app = anthropic::app)]
async fn error_in_200_response_throws_ai_exception(_app: Application) {
    let error = prompt_with("api_error", "Internal server error", 200).await;

    assert!(matches!(&error, Error::Ai(message) if message.contains("api_error")), "{error:?}");
}

#[laravel::test(app = anthropic::app)]
async fn _529_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = prompt_with("overloaded_error", "Overloaded", 529).await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = anthropic::app)]
async fn transient_upstream_errors_fail_over_as_overloaded(app: Application) {
    for status in [502, 503, 504, 520, 522, 524] {
        app.scope(async || {
            let error = prompt_with("api_error", "The service is temporarily unavailable.", status).await;

            assert!(matches!(error, Error::ProviderOverloaded(_)), "{status}: {error:?}");
        })
        .await;
    }
}

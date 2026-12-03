//! Ported from tests/Feature/Providers/Xai/ErrorHandlingTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Error, Promptable};
use serde_json::{Value, json};

use crate::common::agents::AssistantAgent;
use crate::helpers;

async fn prompt_with(response: Value, status: u16) -> Error {
    let _http = client::fake().with("*", client::response().status(status).json(response));

    AssistantAgent.prompt("Hi").provider("xai").await.expect_err("the prompt should fail")
}

// PHP's InvalidApiKeyException extends RequestException, and xAI reports a 401 as an invalid key.
#[laravel::test(app = helpers::app)]
async fn http_error_response_throws_request_exception(_app: Application) {
    let error = prompt_with(json!({"error": {"type": "invalid_request_error", "message": "Invalid API key"}}), 401).await;

    assert!(matches!(error, Error::Request(_) | Error::InvalidApiKey { .. }), "{error:?}");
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
async fn error_in_200_response_throws_ai_exception(_app: Application) {
    let error = prompt_with(json!({"error": {"type": "server_error", "message": "Internal server error"}}), 200).await;

    assert!(matches!(&error, Error::Ai(message) if message.contains("xAI Error")), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn failed_status_response_throws_ai_exception(_app: Application) {
    let error = prompt_with(
        json!({
            "id": "resp_123",
            "object": "response",
            "status": "failed",
            "error": {"code": "server_error", "message": "The response failed."},
            "output": [],
            "usage": {"input_tokens": 0, "output_tokens": 0},
        }),
        200,
    )
    .await;

    assert!(matches!(&error, Error::Ai(message) if message.contains("The response failed.")), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn a_rejected_api_key_hints_at_the_key(app: Application) {
    let cases = [
        ("unauthenticated", 401, json!({"error": "Missing or invalid authorization token."})),
        (
            "incorrect key",
            400,
            json!({"code": "invalid-argument", "error": "Incorrect API key provided. You can obtain an API key from https://console.x.ai."}),
        ),
    ];

    for (name, status, body) in cases {
        let error = app.scope(async || prompt_with(body, status).await).await;

        assert!(matches!(error, Error::InvalidApiKey { .. }), "{name}: {error:?}");
        assert!(error.to_string().contains("Missing or invalid API key for AI provider [xai]."), "{name}: {error}");
    }
}

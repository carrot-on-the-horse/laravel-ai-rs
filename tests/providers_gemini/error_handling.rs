//! Ported from tests/Feature/Providers/Gemini/ErrorHandlingTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::responses::data::FinishReason;
use laravel_ai_rs::{Error, Promptable};
use serde_json::{Value, json};

use crate::common::agents::AssistantAgent;
use crate::common::gemini::{self, text_response};

const HOST: &str = "generativelanguage.googleapis.com/*";

async fn prompt_with(response: Value, status: u16) -> Error {
    let _http = client::fake().with(HOST, client::response().status(status).json(response));

    AssistantAgent.prompt("Hi").provider("gemini").await.expect_err("the prompt should fail")
}

#[laravel::test(app = gemini::app)]
async fn http_error_response_throws_request_exception(_app: Application) {
    let error = prompt_with(json!({"error": {"code": 400, "message": "Invalid value at contents", "status": "INVALID_ARGUMENT"}}), 400).await;

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

#[laravel::test(app = gemini::app)]
async fn rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error =
        prompt_with(json!({"error": {"code": 429, "message": "Resource has been exhausted", "status": "RESOURCE_EXHAUSTED"}}), 429).await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = gemini::app)]
async fn overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = prompt_with(
        json!({"error": {"code": 503, "message": "The model is overloaded. Please try again later.", "status": "UNAVAILABLE"}}),
        503,
    )
    .await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = gemini::app)]
async fn transient_upstream_errors_fail_over_as_overloaded(app: Application) {
    for status in [502, 504, 520, 522, 524] {
        app.scope(async || {
            let error = prompt_with(json!({"error": {"code": status, "message": "The service is temporarily unavailable."}}), status).await;

            assert!(matches!(error, Error::ProviderOverloaded(_)), "{status}: {error:?}");
        })
        .await;
    }
}

#[laravel::test(app = gemini::app)]
async fn error_in_200_response_throws_ai_exception(_app: Application) {
    let error = prompt_with(json!({"error": {"code": "internal", "message": "Internal server error"}}), 200).await;

    assert!(matches!(&error, Error::Ai(message) if message.contains("Gemini Error")), "{error:?}");
}

#[laravel::test(app = gemini::app)]
async fn a_failed_interaction_throws_ai_exception(_app: Application) {
    let error = prompt_with(
        json!({"id": "int_123", "status": "failed", "steps": [], "errors": [{"code": "internal", "message": "The model stopped responding."}]}),
        200,
    )
    .await;

    assert!(
        matches!(&error, Error::Ai(message) if message.contains("Gemini Error: [internal] The model stopped responding.")),
        "{error:?}"
    );
}

#[laravel::test(app = gemini::app)]
async fn a_withheld_answer_is_reported_as_a_content_filter_finish_reason(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::response().json(
            json!({"id": "int_123", "status": "failed", "steps": [], "errors": [{"code": "safety", "message": "The response was blocked."}]}),
        ),
    );

    let response = AssistantAgent.prompt("Hi").provider("gemini").await.unwrap();

    assert_eq!(response.steps.last().unwrap().finish_reason, FinishReason::ContentFilter);
}

#[laravel::test(app = gemini::app)]
async fn connection_failure_throws_a_failoverable_provider_connection_exception(_app: Application) {
    let _http = client::fake().with("*", client::failed_connection());

    let error = AssistantAgent.prompt("Hi").provider("gemini").await.unwrap_err();

    assert!(matches!(error, Error::ProviderConnection { .. }), "{error:?}");
}

fn failover_app() -> Application {
    crate::common::configure()
        .with_config(|config, _| {
            let providers = &mut config.section_mut::<AiConfig>().providers;
            for name in ["primary", "backup"] {
                providers.insert(name.into(), json!({"driver": "gemini", "key": "test-key"}).as_object().cloned().unwrap());
            }
        })
        .create()
}

#[laravel::test(app = failover_app)]
async fn connection_failure_fails_over_to_the_next_provider(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::sequence().push(client::failed_connection()).push(text_response("Recovered on the backup provider")),
    );

    let response = AssistantAgent.prompt("Hi").provider(["primary", "backup"]).await.unwrap();

    assert_eq!(response.text, "Recovered on the backup provider");
}

#[laravel::test(app = gemini::app)]
async fn a_rejected_api_key_hints_at_the_key(app: Application) {
    let cases = [
        (401, json!({"error": {"code": "authentication", "message": "Request had invalid authentication credentials."}})),
        (
            400,
            json!([{"error": {
                "code": 400,
                "message": "API key not valid. Please pass a valid API key.",
                "status": "INVALID_ARGUMENT",
                "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}],
            }}]),
        ),
        (
            403,
            json!([{"error": {
                "code": 403,
                "message": "Method doesn't allow unregistered callers (callers without established identity). Please use API Key or other form of API consumer identity to call this API.",
                "status": "PERMISSION_DENIED",
            }}]),
        ),
        (
            403,
            json!([{"error": {"code": 403, "message": "Your API key was reported as leaked. Please use another API key.", "status": "PERMISSION_DENIED"}}]),
        ),
    ];
    for (status, body) in cases {
        app.scope(async || {
            let error = prompt_with(body.clone(), status).await;

            assert!(matches!(error, Error::InvalidApiKey { .. }), "{status}: {error:?}");
            assert!(error.to_string().contains("Missing or invalid API key for AI provider [gemini]."), "{error}");
        })
        .await;
    }
}

#[laravel::test(app = gemini::app)]
async fn a_permission_error_unrelated_to_the_api_key_stays_a_request_exception(_app: Application) {
    let error = prompt_with(
        json!([{"error": {"code": 403, "message": "Your project has been denied access. Please contact support.", "status": "PERMISSION_DENIED"}}]),
        403,
    )
    .await;

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

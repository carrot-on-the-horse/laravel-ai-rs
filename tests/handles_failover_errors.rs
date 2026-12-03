//! Ported from tests/Unit/Gateway/Concerns/HandlesFailoverErrorsTest.php.
//!
//! PHP's anonymous gateways using `HandlesFailoverErrors` are hook structs implementing
//! `gateway::concerns::FailoverErrors`, and `withErrorHandling()` sends a request to the HTTP
//! fake. PHP's `RequestException` is `Error::Request`. Each dataset case gets its own URL, so
//! the attempts of a case are the requests sent to it.
//!
//! The Rust retry does not wait for the `Retry-After` delay, so where PHP asserts the slept
//! sequence with `Sleep::fake()`, only the attempts are checked.

mod common;

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Error;
use laravel_ai_rs::gateway::concerns::{FailoverErrors, with_error_handling};
use serde_json::{Value, json};

/// PHP's `beforeEach` gateway: overloaded on 529, out of credit on two message patterns.
#[derive(Clone)]
struct Gateway;

impl FailoverErrors for Gateway {
    fn overloaded_status_codes(&self) -> &[u16] {
        &[529]
    }

    fn insufficient_credit_patterns(&self) -> &[&str] {
        &["credit balance", "quota exceeded"]
    }
}

/// A gateway that keeps every default.
#[derive(Clone)]
struct DefaultGateway;

impl FailoverErrors for DefaultGateway {}

/// A gateway that maps no billing error codes.
#[derive(Clone)]
struct NoCreditCodesGateway;

impl FailoverErrors for NoCreditCodesGateway {
    fn insufficient_credit_codes(&self) -> &[&str] {
        &[]
    }
}

fn app() -> Application {
    common::create()
}

fn failoverable(status: u16, body: Value, headers: &[(&str, &str)]) -> client::FakeResponse {
    headers.iter().fold(client::response().status(status).json(body), |response, (name, value)| response.header(name, value))
}

async fn send<G: FailoverErrors + Clone + Send + Sync + 'static>(gateway: &G, provider: &str, url: &str) -> Result<client::Response, Error> {
    with_error_handling(gateway, provider, client::post(url)).await
}

fn attempts(http: &client::HttpFake, url: &str) -> usize {
    http.sent().iter().filter(|request| request.url() == url).count()
}

#[laravel::test(app = app)]
async fn _401_hints_at_a_missing_or_invalid_api_key(_app: Application) {
    let _http = client::fake().with("*", failoverable(401, json!({"error": {"message": "Incorrect API key provided."}}), &[]));

    let error = send(&Gateway, "openai", "https://api.test/v1").await.unwrap_err();

    assert!(matches!(error, Error::InvalidApiKey { .. }), "{error:?}");
    assert_eq!(
        error.to_string(),
        "Missing or invalid API key for AI provider [openai]. HTTP request returned status code 401:\n{\"error\":{\"message\":\"Incorrect API key provided.\"}}\n"
    );
}

#[laravel::test(app = app)]
async fn overriding_overloadedstatuscodes_replaces_the_default_503(_app: Application) {
    let _http = client::fake()
        .with("https://api.test/529", failoverable(529, json!([]), &[]))
        .with("https://api.test/503", failoverable(503, json!([]), &[]));

    assert!(matches!(send(&Gateway, "anthropic", "https://api.test/529").await, Err(Error::ProviderOverloaded(_))));
    assert!(matches!(send(&Gateway, "anthropic", "https://api.test/503").await, Err(Error::Request(_))));
}

#[laravel::test(app = app)]
async fn _429_takes_precedence_over_insufficient_credit_pattern_matching(_app: Application) {
    let _http = client::fake().with("*", failoverable(429, json!({"error": {"message": "Your credit balance is too low."}}), &[]));

    assert!(matches!(send(&Gateway, "anthropic", "https://api.test/v1").await, Err(Error::RateLimited(_))));
}

#[laravel::test(app = app)]
async fn _429_with_an_openai_billing_error_throws_insufficientcreditsexception(_app: Application) {
    let errors = [
        json!({"code": "insufficient_quota"}),
        json!({"type": "insufficient_quota"}),
        json!({"code": "credit_balance_exhausted"}),
        json!({"code": "organization_spend_limit_exceeded"}),
        json!({"code": "project_spend_limit_exceeded"}),
        json!({"code": "organization_usage_limit_exceeded"}),
    ];
    let http = errors
        .iter()
        .enumerate()
        .fold(client::fake(), |http, (i, error)| http.with(&format!("https://api.test/{i}"), failoverable(429, json!({"error": error}), &[])));

    for (i, error) in errors.iter().enumerate() {
        let result = send(&Gateway, "openai", &format!("https://api.test/{i}")).await;

        assert!(matches!(result, Err(Error::InsufficientCredits(_))), "{error}: {result:?}");
    }
    drop(http);
}

#[laravel::test(app = app)]
async fn _429_with_an_openai_slow_down_error_still_throws_ratelimitedexception(_app: Application) {
    let _http = client::fake().with("*", failoverable(429, json!({"error": {"code": "slow_down", "type": "rate_limit_error"}}), &[]));

    assert!(matches!(send(&Gateway, "openai", "https://api.test/v1").await, Err(Error::RateLimited(_))));
}

#[laravel::test(app = app)]
async fn billing_error_codes_are_only_mapped_on_a_429_response(_app: Application) {
    let _http = client::fake().with("*", failoverable(529, json!({"error": {"code": "insufficient_quota"}}), &[]));

    assert!(matches!(send(&Gateway, "openai", "https://api.test/v1").await, Err(Error::ProviderOverloaded(_))));
}

#[laravel::test(app = app)]
async fn billing_error_codes_are_ignored_when_insufficientcreditcodes_is_overridden_empty(_app: Application) {
    let _http = client::fake().with("*", failoverable(429, json!({"error": {"code": "insufficient_quota", "type": "insufficient_quota"}}), &[]));

    assert!(matches!(send(&NoCreditCodesGateway, "groq", "https://api.test/v1").await, Err(Error::RateLimited(_))));
}

#[laravel::test(app = app)]
async fn _429_with_a_non_json_body_still_throws_ratelimitedexception(_app: Application) {
    let _http = client::fake()
        .with("*", client::response().status(429).header("Content-Type", "text/html").body("<html>Too Many Requests</html>"));

    assert!(matches!(send(&Gateway, "openai", "https://api.test/v1").await, Err(Error::RateLimited(_))));
}

#[laravel::test(app = app)]
async fn _429_with_an_insufficient_quota_error_is_not_retried(_app: Application) {
    let http = client::fake().with("*", failoverable(429, json!({"error": {"code": "insufficient_quota"}}), &[("Retry-After", "1")]));

    assert!(matches!(send(&Gateway, "openai", "https://api.test/v1").await, Err(Error::InsufficientCredits(_))));
    assert_eq!(attempts(&http, "https://api.test/v1"), 1);
}

#[laravel::test(app = app)]
async fn _402_throws_insufficientcreditsexception_without_requiring_patterns(_app: Application) {
    let _http = client::fake().with("*", failoverable(402, json!({"error": {"message": "Insufficient Balance"}}), &[]));

    assert!(matches!(send(&DefaultGateway, "deepseek", "https://api.test/v1").await, Err(Error::InsufficientCredits(_))));
}

#[laravel::test(app = app)]
async fn non_matching_message_is_rethrown_as_the_original_requestexception(_app: Application) {
    let _http = client::fake().with("*", failoverable(400, json!({"error": {"message": "invalid prompt"}}), &[]));

    assert!(matches!(send(&Gateway, "anthropic", "https://api.test/v1").await, Err(Error::Request(_))));
}

#[laravel::test(app = app)]
async fn non_string_message_is_rethrown_as_the_original_requestexception(_app: Application) {
    let _http = client::fake().with("*", failoverable(400, json!({"error": {"message": {"code": "invalid_prompt"}}}), &[]));

    assert!(matches!(send(&Gateway, "anthropic", "https://api.test/v1").await, Err(Error::Request(_))));
}

#[laravel::test(app = app)]
async fn a_rate_limited_or_overloaded_request_is_retried_once_after_its_retry_after_delay(_app: Application) {
    let http = [429, 529].iter().fold(client::fake(), |http, status| {
        http.with(
            &format!("https://api.test/{status}"),
            client::sequence().push(failoverable(*status, json!([]), &[("Retry-After", "2")])).push(client::response().body("ok")),
        )
    });

    for status in [429, 529] {
        let url = format!("https://api.test/{status}");
        let response = send(&Gateway, "anthropic", &url).await.unwrap();

        assert_eq!(response.text(), "ok");
        assert_eq!(attempts(&http, &url), 2, "status {status}");
    }
}

#[laravel::test(app = app)]
async fn a_request_that_is_still_rate_limited_after_the_retry_fails_over(_app: Application) {
    let http = client::fake().with("*", failoverable(429, json!([]), &[("Retry-After", "1")]));

    assert!(matches!(send(&Gateway, "anthropic", "https://api.test/v1").await, Err(Error::RateLimited(_))));
    assert_eq!(attempts(&http, "https://api.test/v1"), 2);
}

#[laravel::test(app = app)]
async fn a_request_is_not_retried_without_a_short_retry_after_on_a_failoverable_status(_app: Application) {
    type Case<'a> = (&'a str, u16, &'a [(&'a str, &'a str)]);
    let cases: [Case; 5] = [
        ("no-header", 429, &[]),
        ("long-delay", 429, &[("Retry-After", "60")]),
        ("http-date", 429, &[("Retry-After", "Wed, 21 Oct 2026 07:28:00 GMT")]),
        ("fractional-delay", 429, &[("Retry-After", "1.5")]),
        ("client-error", 400, &[("Retry-After", "1")]),
    ];
    let http = cases
        .iter()
        .fold(client::fake(), |http, (name, status, headers)| http.with(&format!("https://api.test/{name}"), failoverable(*status, json!([]), headers)));

    for (name, _, _) in cases {
        let url = format!("https://api.test/{name}");

        assert!(send(&Gateway, "anthropic", &url).await.is_err(), "{name}");
        assert_eq!(attempts(&http, &url), 1, "{name}");
    }
}

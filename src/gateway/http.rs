//! Shared HTTP plumbing for provider gateways: PHP's `CreatesClient` and `HandlesFailoverErrors`.

use std::time::Duration;

use laravel::http::client::{self, PendingRequest, Response};
use serde_json::{Map, Value};

use crate::Error;

/// A client for a provider API: its base URL, its auth headers, then the configured
/// headers (which win, matching names case-insensitively), and a timeout in seconds.
pub(crate) fn create_client(
    base_url: &str,
    headers: &[(&str, String)],
    configured_headers: Option<&Map<String, Value>>,
    timeout: Option<u64>,
) -> PendingRequest {
    let mut request = client::base_url(base_url);
    for (name, value) in headers {
        request = request.header(name, value);
    }
    for (name, value) in configured_headers.into_iter().flatten() {
        let value = match value {
            Value::String(value) => value.clone(),
            other => other.to_string(),
        };
        request = request.header(name, value);
    }
    if let Some(timeout) = timeout {
        request = request.timeout(Duration::from_secs(timeout));
    }
    request
}

/// Error-classification hooks a gateway may override (PHP's protected methods on the trait).
pub trait FailoverErrors {
    fn overloaded_status_codes(&self) -> &[u16] {
        &[502, 503, 504, 520, 522, 524]
    }

    fn insufficient_credit_patterns(&self) -> &[&str] {
        &[]
    }

    /// OpenAI sends these with a 429 status, and may still use "insufficient_quota" as the error type.
    fn insufficient_credit_codes(&self) -> &[&str] {
        &[
            "insufficient_quota",
            "credit_balance_exhausted",
            "organization_spend_limit_exceeded",
            "project_spend_limit_exceeded",
            "organization_usage_limit_exceeded",
        ]
    }

    fn is_invalid_api_key(&self, response: &Response) -> bool {
        response.status() == 401
    }

    fn is_insufficient_credits(&self, response: &Response) -> bool {
        let status = response.status().as_u16();
        if status == 402 {
            return true;
        }
        if status != 429 {
            return false;
        }
        let body: Value = response.json().unwrap_or_default();
        let codes = self.insufficient_credit_codes();
        ["code", "type"]
            .iter()
            .filter_map(|key| body.pointer(&format!("/error/{key}")).and_then(Value::as_str))
            .any(|value| codes.contains(&value))
    }

    /// A short `Retry-After` delay of a rate limited or overloaded response, if it has one.
    fn retry_after_seconds(&self, response: &Response) -> Option<u64> {
        if self.is_insufficient_credits(response) {
            return None;
        }
        let status = response.status().as_u16();
        if status != 429 && !self.overloaded_status_codes().contains(&status) {
            return None;
        }
        let retry_after = response.header("Retry-After")?;
        if retry_after.is_empty() || !retry_after.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        retry_after.parse().ok().filter(|seconds| *seconds <= 10)
    }
}

/// Retry once after a short `Retry-After`, and fail on error statuses. The wait is recorded
/// when sleeping is faked.
fn prepare<G: FailoverErrors + Clone + Send + Sync + 'static>(gateway: &G, request: PendingRequest) -> PendingRequest {
    let hooks = gateway.clone();
    request
        .ensure_successful()
        .retry(2, Duration::ZERO)
        .retry_when(move |error, _| match error.response().and_then(|r| hooks.retry_after_seconds(r)) {
            Some(seconds) => {
                // The client waits for the delay itself, but skips it for a faked response; a
                // faked sleep records it, as PHP's `Sleep::fake()` does...
                crate::manager::AiManager::current().record_sleep(Duration::from_secs(seconds));
                true
            }
            None => false,
        })
}

/// Send the request, retrying once after a short `Retry-After`, and turn failures into the
/// failover-aware errors PHP's `withErrorHandling` throws.
pub async fn with_error_handling<G: FailoverErrors + Clone + Send + Sync + 'static>(
    gateway: &G,
    provider_name: &str,
    request: PendingRequest,
) -> Result<Response, Error> {
    prepare(gateway, request).send().await.map_err(|error| classify(gateway, provider_name, error))
}

/// [`with_error_handling`] for a response whose body is read as a stream.
pub(crate) async fn with_error_handling_streamed<G: FailoverErrors + Clone + Send + Sync + 'static>(
    gateway: &G,
    provider_name: &str,
    request: PendingRequest,
) -> Result<client::StreamedResponse, Error> {
    prepare(gateway, request).stream().await.map_err(|error| classify(gateway, provider_name, error))
}

fn classify<G: FailoverErrors>(gateway: &G, provider_name: &str, error: client::Error) -> Error {
    let provider = provider_name.to_string();
    let Some(response) = error.response() else {
        return match error {
            client::Error::Connection(_) => Error::ProviderConnection { provider, source: error },
            other => Error::Request(other),
        };
    };

    let status = response.status().as_u16();
    if gateway.is_invalid_api_key(response) {
        return Error::InvalidApiKey { provider, source: error };
    }
    if gateway.is_insufficient_credits(response) {
        return Error::InsufficientCredits(provider);
    }
    if status == 429 {
        return Error::RateLimited(provider);
    }
    if gateway.overloaded_status_codes().contains(&status) {
        return Error::ProviderOverloaded(provider);
    }
    let patterns = gateway.insufficient_credit_patterns();
    if !patterns.is_empty() {
        let body: Value = response.json().unwrap_or_default();
        if let Some(message) = body.pointer("/error/message").and_then(Value::as_str) {
            let message = message.to_lowercase();
            if patterns.iter().any(|p| message.contains(p)) {
                return Error::InsufficientCredits(provider);
            }
        }
    }
    Error::Request(error)
}

//! The Anthropic Messages API gateway (PHP's `Laravel\Ai\Gateway\Anthropic\AnthropicGateway`).

mod attachments;
mod files;
mod request;
mod response;
pub mod schema_sanitizer;
mod stream;

/// PHP's Anthropic `MapsTools::mapTools()`.
pub use files::AnthropicFileGateway;
pub use request::map_tools;

use std::sync::Arc;

use laravel::http::client::PendingRequest;
use laravel::stream::BoxStream;
use serde_json::Value;

use crate::gateway::http::{FailoverErrors, create_client, with_error_handling};
use crate::gateway::{StepRequest, StepResponse, TextGateway};
use crate::providers::Provider;
use crate::responses::RawResponse;
use crate::streaming::StepItem;
use crate::Error;

/// Talks to the Anthropic Messages API.
#[derive(Debug, Clone, Default)]
pub struct AnthropicGateway;

impl FailoverErrors for AnthropicGateway {
    fn overloaded_status_codes(&self) -> &[u16] {
        // 529 is Anthropic's own "overloaded" status, plus the shared transient gateway and Cloudflare codes.
        &[529, 502, 503, 504, 520, 522, 524]
    }

    fn insufficient_credit_patterns(&self) -> &[&str] {
        &["credit balance", "insufficient", "quota exceeded", "exceeded your current quota", "billing", "usage limit"]
    }
}

impl AnthropicGateway {
    pub fn new() -> Self {
        Self
    }

    pub(crate) fn base_url(provider: &Provider) -> String {
        provider
            .config()
            .get("url")
            .and_then(Value::as_str)
            .unwrap_or("https://api.anthropic.com/v1")
            .trim_end_matches('/')
            .to_string()
    }

    pub(crate) fn client(provider: &Provider, timeout: Option<u64>) -> PendingRequest {
        let config = provider.config();
        let setting = |key: &str, default: &str| match config.get(key) {
            Some(Value::String(value)) => value.clone(),
            Some(Value::Null) | None => default.to_string(),
            Some(other) => other.to_string(),
        };
        let headers: Vec<(&str, String)> = [
            ("x-api-key", provider.key().unwrap_or_default().to_string()),
            ("anthropic-version", setting("version", "2023-06-01")),
            ("anthropic-beta", setting("anthropic_beta", "web-fetch-2025-09-10")),
        ]
        .into_iter()
        .filter(|(_, value)| !value.is_empty())
        .collect();
        create_client(&Self::base_url(provider), &headers, config.get("headers").and_then(Value::as_object), Some(timeout.unwrap_or(60)))
    }
}

#[async_trait::async_trait]
impl TextGateway for AnthropicGateway {
    async fn generate_text_step(&self, request: StepRequest) -> Result<StepResponse, Error> {
        Self::generate_step_with(self, request).await
    }

    fn generate_stream_step(self: Arc<Self>, invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
        stream::stream_step(self, invocation_id, request)
    }
}

impl AnthropicGateway {
    /// One step, classifying failures with `hooks` (Laravel Cloud reuses this).
    pub(crate) async fn generate_step_with<G: FailoverErrors + Clone + Send + Sync + 'static>(hooks: &G, request: StepRequest) -> Result<StepResponse, Error> {
        let body = request::with_container(request::build_body(&request).await?, &request.context);
        let http = Self::client(&request.provider, request.timeout).post("messages").json(&body);
        let response = with_error_handling(hooks, request.provider.name(), http).await?;
        let data: Value = response.json().map_err(Error::Request)?;

        response::validate_text_response(&data)?;

        let has_schema = request.schema.as_ref().is_some_and(|s| !s.is_empty());
        let mut step = response::parse_text_response(&data, &request.provider, has_schema);
        step.raw = Some(RawResponse::from(&response));
        Ok(step)
    }

    /// Stream one step, classifying failures with `hooks` (Laravel Cloud reuses this).
    pub(crate) fn stream_step_with<G: FailoverErrors + Clone + Send + Sync + 'static>(
        hooks: Arc<G>,
        invocation_id: String,
        request: StepRequest,
    ) -> BoxStream<'static, Result<StepItem, Error>> {
        stream::stream_step(hooks, invocation_id, request)
    }
}

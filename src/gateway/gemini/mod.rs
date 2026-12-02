//! The Gemini Interactions API gateway (PHP's `Laravel\Ai\Gateway\Gemini\GeminiGateway`).
//!
//! Text generation and streaming are ported. Images, audio, transcription, embeddings,
//! classification, files and stores come with their tests.

mod attachments;
mod request;
mod response;
mod stream;

use std::sync::Arc;

use laravel::http::client::{PendingRequest, Response};
use laravel::stream::BoxStream;
use serde_json::Value;

use crate::gateway::http::{FailoverErrors, create_client, with_error_handling};
use crate::gateway::{StepRequest, StepResponse, TextGateway};
use crate::providers::Provider;
use crate::responses::RawResponse;
use crate::streaming::StepItem;
use crate::Error;

/// Talks to the Gemini Interactions API.
#[derive(Debug, Clone, Default)]
pub struct GeminiGateway;

impl FailoverErrors for GeminiGateway {
    /// PHP's `HandlesGeminiErrors::isInvalidApiKey()`.
    fn is_invalid_api_key(&self, response: &Response) -> bool {
        let body: Value = response.json().unwrap_or_default();
        // The Interactions API wraps its error body in a list.
        let error = body.pointer("/0/error").or_else(|| body.get("error")).cloned().unwrap_or_default();
        let message = error.get("message").and_then(Value::as_str).unwrap_or_default();
        match response.status().as_u16() {
            401 => true,
            400 => error
                .get("details")
                .and_then(Value::as_array)
                .is_some_and(|details| details.iter().any(|d| d.get("reason").and_then(Value::as_str) == Some("API_KEY_INVALID"))),
            403 => message.contains("unregistered callers") || message.contains("reported as leaked"),
            _ => false,
        }
    }
}

impl GeminiGateway {
    pub fn new() -> Self {
        Self
    }

    pub(crate) fn base_url(provider: &Provider) -> String {
        provider
            .config()
            .get("url")
            .and_then(Value::as_str)
            .unwrap_or("https://generativelanguage.googleapis.com/v1beta/")
            .trim_end_matches('/')
            .to_string()
    }

    pub(crate) fn client(provider: &Provider, timeout: Option<u64>) -> PendingRequest {
        let headers: Vec<(&str, String)> =
            provider.key().filter(|key| !key.is_empty()).map(|key| ("x-goog-api-key", key.to_string())).into_iter().collect();
        create_client(
            &Self::base_url(provider),
            &headers,
            provider.config().get("headers").and_then(Value::as_object),
            Some(timeout.unwrap_or(60)),
        )
    }
}

#[async_trait::async_trait]
impl TextGateway for GeminiGateway {
    async fn generate_text_step(&self, request: StepRequest) -> Result<StepResponse, Error> {
        let body = request::build_step_body(&request).await?;
        let http = Self::client(&request.provider, request.timeout).post("interactions").json(&body);
        let response = with_error_handling(self, request.provider.name(), http).await?;
        let data: Value = response.json().map_err(Error::Request)?;

        response::validate_text_response(&data)?;

        let structured = request.schema.as_ref().is_some_and(|s| !s.is_empty());
        let mut step = response::parse_text_response(&data, &request.provider, &request.model, structured, request::stores_interaction(&body));
        step.raw = Some(RawResponse::from(&response));
        Ok(step)
    }

    fn generate_stream_step(self: Arc<Self>, invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
        stream::stream_step(self, invocation_id, request)
    }
}

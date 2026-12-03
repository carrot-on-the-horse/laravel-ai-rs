//! The Open Responses gateway (PHP's `Laravel\Ai\Gateway\OpenResponses\OpenResponsesGateway`):
//! the OpenAI Responses API spoken by any server implementing the Open Responses spec.
//!
//! Differences from the OpenAI gateway: a required base URL, bearer auth only with a key,
//! responses are not stored unless `store` is enabled, provider options resolve by the provider
//! name, input messages carry `type: message`, provider-hosted files are rejected, text is
//! joined across message items, and stream errors are normalized.

mod attachments;
mod request;
mod response;
mod stream;

use std::sync::Arc;

use laravel::http::client::PendingRequest;
use laravel::stream::BoxStream;
use serde_json::{Map, Value};

use crate::gateway::http::{FailoverErrors, create_client, with_error_handling};
use crate::gateway::options::TextGenerationOptions;
use crate::gateway::{StepRequest, StepResponse, TextGateway};
use crate::providers::Provider;
use crate::responses::RawResponse;
use crate::streaming::StepItem;
use crate::Error;

/// Talks to an Open Responses server.
#[derive(Debug, Clone, Default)]
pub struct OpenResponsesGateway;

impl FailoverErrors for OpenResponsesGateway {}

impl OpenResponsesGateway {
    pub fn new() -> Self {
        Self
    }

    /// PHP's `CreatesOpenResponsesClient::baseUrl()`.
    pub(crate) fn base_url(provider: &Provider) -> Result<String, Error> {
        let url = provider.config().get("url").and_then(Value::as_str).map(str::trim).unwrap_or_default();
        if url.is_empty() {
            return Err(Error::invalid(format!("The [{}] open-responses provider requires a 'url' to be configured.", provider.name())));
        }
        Ok(url.trim_end_matches('/').to_string())
    }

    /// PHP's `CreatesOpenResponsesClient::client()`: bearer auth only when a key is set.
    pub(crate) fn client(provider: &Provider, timeout: Option<u64>) -> Result<PendingRequest, Error> {
        let key = provider.key().filter(|key| !key.trim().is_empty());
        let headers: Vec<(&str, String)> = key.map(|key| ("Authorization", format!("Bearer {key}"))).into_iter().collect();
        Ok(create_client(&Self::base_url(provider)?, &headers, provider.config().get("headers").and_then(Value::as_object), Some(timeout.unwrap_or(60))))
    }

    /// Responses are stored only when `store` is enabled, so by default each request carries
    /// the full conversation.
    pub(crate) fn is_stateless(provider: &Provider) -> bool {
        let store = match provider.config().get("store") {
            Some(Value::Bool(store)) => *store,
            Some(Value::String(store)) => matches!(store.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"),
            Some(Value::Number(n)) => n.as_f64() == Some(1.0),
            _ => false,
        };
        !store
    }

    /// The provider options set for this provider, by its configured name.
    pub(crate) fn provider_options(options: Option<&TextGenerationOptions>, provider: &Provider) -> Map<String, Value> {
        options.and_then(|o| o.provider_options(provider.name())).unwrap_or_default()
    }

    /// PHP's `extractText()`: the text of every output text part across the message items.
    pub fn extract_text(output: &[Value]) -> String {
        response::extract_text(output)
    }

    /// PHP's `extractFinishReason()`: the finish reason, ignoring trailing extension items.
    pub fn extract_finish_reason(data: &Value) -> crate::responses::data::FinishReason {
        response::extract_finish_reason(data)
    }

    /// PHP's `OpenResponsesProvider::defaultTextModel()`: the model must be configured or passed.
    pub(super) fn require_model(request: &StepRequest) -> Result<(), Error> {
        if request.model.is_empty() {
            return Err(Error::invalid(format!(
                "The [{}] open-responses provider requires a default text model. Set [models.text.default] in its configuration or pass a model explicitly.",
                request.provider.name()
            )));
        }
        Ok(())
    }
}

#[async_trait::async_trait]
impl TextGateway for OpenResponsesGateway {
    async fn generate_text_step(&self, request: StepRequest) -> Result<StepResponse, Error> {
        Self::generate_step_with(self, request).await
    }

    fn generate_stream_step(self: Arc<Self>, invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
        stream::stream_step(self, invocation_id, request)
    }
}

impl OpenResponsesGateway {
    /// One step, classifying failures with `hooks` (Laravel Cloud reuses this).
    pub(crate) async fn generate_step_with<G: FailoverErrors + Clone + Send + Sync + 'static>(hooks: &G, request: StepRequest) -> Result<StepResponse, Error> {
        Self::require_model(&request)?;
        let body = request::build_step_body(&request).await?;
        let http = Self::client(&request.provider, request.timeout)?.post("responses").json(&body);
        let response = with_error_handling(hooks, request.provider.name(), http).await?;
        let data: Value = response.json().unwrap_or(Value::Null);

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

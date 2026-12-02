//! The OpenAI Responses API gateway (PHP's `Laravel\Ai\Gateway\OpenAi\OpenAiGateway`).

mod attachments;
mod request;
mod response;
mod stream;

use std::sync::Arc;

use laravel::http::client::PendingRequest;
use laravel::stream::BoxStream;
use serde_json::Value;

use crate::gateway::http::{FailoverErrors, create_client, with_error_handling};
use crate::gateway::{StepRequest, StepResponse, TextGateway};
use crate::providers::Provider;
use crate::responses::RawResponse;
use crate::Error;
use crate::streaming::StepItem;

/// Talks to the OpenAI Responses API, or any API compatible with it.
#[derive(Debug, Clone, Default)]
pub struct OpenAiGateway;

impl FailoverErrors for OpenAiGateway {}

impl OpenAiGateway {
    pub fn new() -> Self {
        Self
    }

    /// The base URL of the OpenAI-compatible API.
    pub(crate) fn base_url(provider: &Provider) -> String {
        provider
            .config()
            .get("url")
            .and_then(Value::as_str)
            .unwrap_or("https://api.openai.com/v1")
            .trim_end_matches('/')
            .to_string()
    }

    pub(crate) fn client(provider: &Provider, timeout: Option<u64>) -> PendingRequest {
        create_client(
            &Self::base_url(provider),
            &[("Authorization", format!("Bearer {}", provider.key().unwrap_or_default()))],
            provider.config().get("headers").and_then(Value::as_object),
            Some(timeout.unwrap_or(60)),
        )
    }

    /// Whether responses are not stored, so each request carries the full conversation.
    pub(crate) fn is_stateless(provider: &Provider) -> bool {
        match provider.config().get("store") {
            Some(Value::Bool(store)) => !store,
            Some(Value::String(store)) => matches!(store.to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no" | ""),
            Some(Value::Number(n)) => n.as_f64() == Some(0.0),
            _ => false,
        }
    }
}

#[async_trait::async_trait]
impl TextGateway for OpenAiGateway {
    async fn generate_text_step(&self, request: StepRequest) -> Result<StepResponse, Error> {
        let body = request::build_step_body(&request).await?;
        let http = Self::client(&request.provider, request.timeout).post("responses").json(&body);
        let response = with_error_handling(self, request.provider.name(), http).await?;
        let data: Value = response.json().map_err(Error::Request)?;

        response::validate_text_response(&data)?;

        let has_schema = request.schema.as_ref().is_some_and(|s| !s.is_empty());
        let mut step = response::parse_text_response(&data, &request.provider, has_schema);
        step.raw = Some(RawResponse::from(&response));
        Ok(step)
    }

    fn generate_stream_step(self: Arc<Self>, invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
        stream::stream_step(self, invocation_id, request)
    }
}

#[async_trait::async_trait]
impl crate::embeddings::EmbeddingGateway for OpenAiGateway {
    /// PHP's `OpenAiGateway::generateEmbeddings()`.
    async fn generate_embeddings(
        &self,
        provider: &Provider,
        model: &str,
        inputs: &[crate::embeddings::EmbeddingInput],
        dimensions: u32,
        timeout: u64,
        provider_options: &serde_json::Map<String, Value>,
    ) -> Result<crate::embeddings::EmbeddingsResponse, Error> {
        let mut body = provider_options.clone();
        body.insert("model".into(), model.into());
        body.insert("input".into(), inputs.iter().filter_map(crate::embeddings::EmbeddingInput::as_text).collect::<Vec<_>>().into());
        body.insert("dimensions".into(), dimensions.into());

        let request = Self::client(provider, Some(timeout)).post("embeddings").json(&body);
        let response = crate::gateway::http::with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;

        let mut items: Vec<&Value> = data.get("data").and_then(Value::as_array).into_iter().flatten().collect();
        items.sort_by_key(|item| item.get("index").and_then(Value::as_u64).unwrap_or(0));
        let embeddings =
            items.iter().map(|item| item.get("embedding").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_f64).collect()).collect();

        Ok(crate::embeddings::EmbeddingsResponse::new(
            embeddings,
            crate::responses::data::Usage { input_tokens: data.pointer("/usage/prompt_tokens").and_then(Value::as_u64).unwrap_or(0), output_tokens: 0 },
            crate::responses::data::Meta::new(provider.name(), model),
        )
        .with_raw_response(&response))
    }
}

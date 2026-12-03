//! The Azure OpenAI gateway (PHP's `Laravel\Ai\Gateway\AzureOpenAi\AzureOpenAiGateway`): the
//! OpenAI Responses API served from an Azure resource's `/openai/v1` endpoint.

mod attachments;
mod files;
mod request;
mod response;
mod stream;
mod stores;

use std::sync::Arc;

use laravel::http::client::PendingRequest;
use laravel::stream::BoxStream;
use serde_json::{Map, Value};

use crate::gateway::http::{FailoverErrors, create_client, with_error_handling};
use crate::gateway::{StepRequest, StepResponse, TextGateway};
use crate::providers::Provider;
use crate::responses::RawResponse;
use crate::responses::data::{Meta, Usage};
use crate::streaming::StepItem;
use crate::Error;

/// Talks to the Azure OpenAI v1-compatible API.
#[derive(Debug, Clone, Default)]
pub struct AzureOpenAiGateway;

impl FailoverErrors for AzureOpenAiGateway {}

impl AzureOpenAiGateway {
    pub fn new() -> Self {
        Self
    }

    /// PHP's `CreatesAzureOpenAiClient::client()`.
    pub(crate) fn client(provider: &Provider, timeout: Option<u64>) -> PendingRequest {
        let base = provider.config().get("url").and_then(Value::as_str).unwrap_or_default().trim_end_matches('/');
        create_client(
            &format!("{base}/openai/v1"),
            &[("api-key", provider.key().unwrap_or_default().to_string())],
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
impl TextGateway for AzureOpenAiGateway {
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
impl crate::embeddings::EmbeddingGateway for AzureOpenAiGateway {
    /// PHP's `AzureOpenAiGateway::generateEmbeddings()`.
    async fn generate_embeddings(
        &self,
        provider: &Provider,
        model: &str,
        inputs: &[crate::embeddings::EmbeddingInput],
        dimensions: u32,
        timeout: u64,
        provider_options: &Map<String, Value>,
    ) -> Result<crate::embeddings::EmbeddingsResponse, Error> {
        let mut body = provider_options.clone();
        body.insert("model".into(), model.into());
        body.insert("input".into(), inputs.iter().filter_map(crate::embeddings::EmbeddingInput::as_text).collect::<Vec<_>>().into());
        body.insert("dimensions".into(), dimensions.into());

        let request = Self::client(provider, Some(timeout)).post("embeddings").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;

        let mut items: Vec<&Value> = data.get("data").and_then(Value::as_array).into_iter().flatten().collect();
        items.sort_by_key(|item| item.get("index").and_then(Value::as_u64).unwrap_or(0));
        let embeddings =
            items.iter().map(|item| item.get("embedding").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_f64).collect()).collect();

        Ok(crate::embeddings::EmbeddingsResponse::new(
            embeddings,
            Usage { input_tokens: data.pointer("/usage/prompt_tokens").and_then(Value::as_u64).unwrap_or(0), output_tokens: 0 },
            Meta::new(provider.name(), model),
        )
        .with_raw_response(&response))
    }
}

#[async_trait::async_trait]
impl crate::image::ImageGateway for AzureOpenAiGateway {
    /// PHP's `AzureOpenAiGateway::generateImage()`: generations only; Azure has no image edits.
    async fn generate_image(
        &self,
        provider: &Provider,
        model: &str,
        prompt: &str,
        attachments: &[crate::files::File],
        size: Option<&str>,
        quality: Option<&str>,
        timeout: Option<u64>,
        provider_options: &Map<String, Value>,
    ) -> Result<crate::image::ImageResponse, Error> {
        if !attachments.is_empty() {
            return Err(Error::Logic("Azure OpenAI does not support image editing.".into()));
        }

        let mut body = provider_options.clone();
        body.insert("model".into(), model.into());
        body.insert("prompt".into(), prompt.into());
        body.insert("moderation".into(), provider_options.get("moderation").filter(|m| !m.is_null()).cloned().unwrap_or_else(|| "low".into()));
        body.extend(provider.default_image_options(size, quality));

        let request = Self::client(provider, Some(timeout.unwrap_or(120))).post("images/generations").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;
        let images = data
            .get("data")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|image| crate::image::GeneratedImage::new(image.get("b64_json").and_then(Value::as_str).unwrap_or_default(), Some("image/png")))
            .collect();
        let usage = data.get("usage").cloned().unwrap_or_default();
        let number = |pointer: &str| usage.pointer(pointer).and_then(Value::as_u64);
        let usage = crate::image::ImageUsage {
            input_tokens: number("/input_tokens").unwrap_or(0),
            output_tokens: number("/output_tokens").unwrap_or(0),
            cache_read_input_tokens: number("/input_tokens_details/cached_tokens"),
            image_input_tokens: number("/input_tokens_details/image_tokens"),
            image_output_tokens: number("/output_tokens_details/image_tokens"),
            ..Default::default()
        };
        Ok(crate::image::ImageResponse::new(images, usage, Meta::new(provider.name(), model)).with_raw_response(&response))
    }
}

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

#[async_trait::async_trait]
impl crate::image::ImageGateway for OpenAiGateway {
    /// PHP's `OpenAiGateway::generateImage()`: a generation, or an edit when images are attached.
    async fn generate_image(
        &self,
        provider: &Provider,
        model: &str,
        prompt: &str,
        attachments: &[crate::files::File],
        size: Option<&str>,
        quality: Option<&str>,
        timeout: Option<u64>,
        provider_options: &serde_json::Map<String, Value>,
    ) -> Result<crate::image::ImageResponse, Error> {
        let mut options = provider_options.clone();
        let mask = options.remove("mask");
        if attachments.is_empty() && mask.as_ref().is_some_and(|m| !m.is_null()) {
            return Err(Error::invalid("An image mask can only be used when editing an attached image."));
        }
        let is_gpt_image = model.starts_with("gpt-image") || model.starts_with("chatgpt-image");

        let mut body = options.clone();
        body.insert("model".into(), model.into());
        body.insert("prompt".into(), prompt.into());
        body.extend(provider.default_image_options(size, quality));
        if is_gpt_image {
            body.insert("moderation".into(), options.get("moderation").cloned().unwrap_or_else(|| "low".into()));
        } else {
            body.insert("response_format".into(), "b64_json".into());
        }

        let mut request = Self::client(provider, Some(timeout.unwrap_or(120)));
        request = if attachments.is_empty() {
            request.post("images/generations").json(&body)
        } else {
            let field = if is_gpt_image { "image[]" } else { "image" };
            for attachment in attachments {
                let content = image_edit_content(attachment).await?;
                request = request.attach(field, laravel::http::client::Attachment::from_data(content, "image.png"));
            }
            if let Some(mask) = mask.filter(|m| !m.is_null()) {
                let mask = crate::files::File::from_value(&mask)?
                    .ok_or_else(|| Error::invalid(format!("Unsupported image attachment type [{mask}]")))?;
                request = request.attach("mask", laravel::http::client::Attachment::from_data(image_edit_content(&mask).await?, "mask.png"));
            }
            body.retain(|_, value| !value.is_null() && value.as_str() != Some(""));
            request.post("images/edits").form(&body)
        };

        let response = crate::gateway::http::with_error_handling(self, provider.name(), request).await?;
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
        Ok(crate::image::ImageResponse::new(images, usage, crate::responses::data::Meta::new(provider.name(), model)).with_raw_response(&response))
    }
}

/// PHP's `imageEditContent()`: the bytes of an image the edits endpoint can take.
async fn image_edit_content(image: &crate::files::File) -> Result<Vec<u8>, Error> {
    use crate::files::{FileKind, FileSource};
    match (&image.kind, &image.source) {
        (FileKind::Image, FileSource::Provider(_) | FileSource::S3 { .. }) | (FileKind::Document | FileKind::Audio | FileKind::Video, _) => {
            Err(Error::invalid(format!("Unsupported image attachment type [{:?} {:?}]", image.kind, image.source)))
        }
        _ => image.content().await,
    }
}

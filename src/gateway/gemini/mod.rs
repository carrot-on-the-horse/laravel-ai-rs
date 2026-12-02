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

#[async_trait::async_trait]
impl crate::embeddings::EmbeddingGateway for GeminiGateway {
    /// PHP's `GeminiGateway::generateEmbeddings()`: one `batchEmbedContents` request per call.
    async fn generate_embeddings(
        &self,
        provider: &Provider,
        model: &str,
        inputs: &[crate::embeddings::EmbeddingInput],
        dimensions: u32,
        timeout: u64,
        provider_options: &serde_json::Map<String, Value>,
    ) -> Result<crate::embeddings::EmbeddingsResponse, Error> {
        let model = model.strip_prefix("models/").unwrap_or(model);
        let mut options = provider_options.clone();
        options.remove("output_dimensionality");

        let mut requests = Vec::new();
        for input in inputs {
            let mut request = options.clone();
            request.insert("model".into(), format!("models/{model}").into());
            request.insert("content".into(), serde_json::json!({"parts": [map_embedding_input(input).await?]}));
            request.insert("outputDimensionality".into(), dimensions.into());
            requests.push(Value::Object(request));
        }

        let http = Self::client(provider, Some(timeout))
            .post(format!("models/{model}:batchEmbedContents"))
            .json(serde_json::json!({"requests": requests}));
        let response = with_error_handling(self, provider.name(), http).await?;
        let data: Value = response.json().map_err(Error::Request)?;

        let embeddings = data
            .get("embeddings")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|e| e.get("values").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_f64).collect())
            .collect();
        Ok(crate::embeddings::EmbeddingsResponse::new(
            embeddings,
            crate::responses::data::Usage {
                input_tokens: data.pointer("/usageMetadata/promptTokenCount").and_then(Value::as_u64).unwrap_or(0),
                output_tokens: 0,
            },
            crate::responses::data::Meta::new(provider.name(), model),
        )
        .with_raw_response(&response))
    }
}

/// PHP's `mapEmbeddingInput()`: the embeddings endpoint predates the Interactions API and
/// still takes content parts.
async fn map_embedding_input(input: &crate::embeddings::EmbeddingInput) -> Result<Value, Error> {
    let file = match input {
        crate::embeddings::EmbeddingInput::Text(text) => return Ok(serde_json::json!({"text": text})),
        crate::embeddings::EmbeddingInput::File(file) => file,
    };
    let block = attachments::map_attachment(file).await?;
    let mime = block.get("mime_type").filter(|m| !m.is_null()).cloned();
    let mut part = serde_json::Map::new();
    if let Some(mime) = mime {
        part.insert("mimeType".into(), mime);
    }
    Ok(match block.get("uri") {
        Some(uri) => {
            part.insert("fileUri".into(), uri.clone());
            serde_json::json!({"fileData": part})
        }
        None => {
            if let Some(data) = block.get("data").filter(|d| !d.is_null()) {
                part.insert("data".into(), data.clone());
            }
            serde_json::json!({"inlineData": part})
        }
    })
}

#[async_trait::async_trait]
impl crate::image::ImageGateway for GeminiGateway {
    /// PHP's `GeminiGateway::generateImage()`: an interaction asking for an image response.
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
        let mut input = vec![serde_json::json!({"type": "text", "text": prompt})];
        for attachment in attachments {
            input.push(attachments::map_attachment(attachment).await?);
        }

        let image_options = provider.default_image_options(size, quality);
        let mut response_format = provider_options.get("response_format").and_then(Value::as_object).cloned().unwrap_or_default();
        response_format.insert("type".into(), "image".into());
        response_format.extend(image_options);

        let mut body = serde_json::Map::new();
        body.insert("store".into(), false.into());
        body.extend(provider_options.clone());
        body.insert("model".into(), model.into());
        body.insert("input".into(), input.into());
        body.insert("response_format".into(), Value::Object(response_format));

        let http = Self::client(provider, Some(timeout.unwrap_or(120))).post("interactions").json(&body);
        let response = with_error_handling(self, provider.name(), http).await?;
        let data: Value = response.json().map_err(Error::Request)?;

        let images = output_blocks(&data, "image")
            .into_iter()
            .map(|block| {
                crate::image::GeneratedImage::new(
                    block.get("data").and_then(Value::as_str).unwrap_or_default(),
                    Some(block.get("mime_type").and_then(Value::as_str).unwrap_or("image/png")),
                )
            })
            .collect();
        let text = response::extract_usage(&data);
        let usage = data.get("usage").cloned().unwrap_or_default();
        let usage = crate::image::ImageUsage {
            input_tokens: text.input_tokens,
            output_tokens: text.output_tokens,
            cache_read_input_tokens: text.cache_read_input_tokens,
            cache_write_input_tokens: text.cache_write_input_tokens,
            reasoning_tokens: text.reasoning_tokens,
            image_input_tokens: modality_tokens(usage.get("input_tokens_by_modality"), "IMAGE"),
            image_output_tokens: modality_tokens(usage.get("output_tokens_by_modality"), "IMAGE"),
        };
        Ok(crate::image::ImageResponse::new(images, usage, crate::responses::data::Meta::new(provider.name(), model)).with_raw_response(&response))
    }
}

/// The content blocks of a type, with data, across every step of an interaction.
pub(crate) fn output_blocks(data: &Value, ty: &str) -> Vec<Value> {
    response::steps_of(data)
        .iter()
        .flat_map(|step| step.get("content").and_then(Value::as_array).cloned().unwrap_or_default())
        .filter(|block| block.get("type").and_then(Value::as_str) == Some(ty) && block.get("data").is_some_and(|d| !d.is_null()))
        .collect()
}

/// The token count Gemini reported for a modality.
pub(crate) fn modality_tokens(details: Option<&Value>, modality: &str) -> Option<u64> {
    details?
        .as_array()?
        .iter()
        .find(|d| d.get("modality").and_then(Value::as_str).is_some_and(|m| m.eq_ignore_ascii_case(modality)))
        .and_then(|d| d.get("tokens").and_then(Value::as_u64))
}

//! The xAI gateways (PHP's `Laravel\Ai\Gateway\Xai\XaiGateway` and `XaiImageGateway`): text
//! through the Responses API, and image generation.

mod request;

pub use request::map_tools;
mod response;
mod stream;

use std::sync::Arc;

use laravel::http::client::{PendingRequest, Response};
use laravel::stream::BoxStream;
use serde_json::{Map, Value};

use crate::gateway::http::{FailoverErrors, create_client, with_error_handling};
use crate::gateway::{StepRequest, StepResponse, TextGateway};
use crate::providers::Provider;
use crate::responses::RawResponse;
use crate::streaming::StepItem;
use crate::Error;

/// Talks to the xAI Responses API.
#[derive(Debug, Clone, Default)]
pub struct XaiGateway;

impl XaiGateway {
    pub fn new() -> Self {
        Self
    }

    pub(crate) fn client(provider: &Provider, timeout: Option<u64>) -> PendingRequest {
        let url = provider.config().get("url").and_then(Value::as_str).unwrap_or("https://api.x.ai/v1");
        create_client(
            url.trim_end_matches('/'),
            &[("Authorization", format!("Bearer {}", provider.key().unwrap_or_default()))],
            provider.config().get("headers").and_then(Value::as_object),
            Some(timeout.unwrap_or(60)),
        )
    }
}

/// PHP's `HandlesXaiErrors::isInvalidApiKey()`: a 401, or a 400 whose error says the key is wrong.
fn is_invalid_xai_api_key(response: &Response) -> bool {
    match response.status().as_u16() {
        401 => true,
        400 => {
            let body: Value = response.json().unwrap_or_default();
            body.get("error").and_then(Value::as_str).is_some_and(|error| error.starts_with("Incorrect API key"))
        }
        _ => false,
    }
}

impl FailoverErrors for XaiGateway {
    fn is_invalid_api_key(&self, response: &Response) -> bool {
        is_invalid_xai_api_key(response)
    }
}

#[async_trait::async_trait]
impl TextGateway for XaiGateway {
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

/// Generates images with xAI.
#[derive(Debug, Clone, Default)]
pub struct XaiImageGateway;

impl FailoverErrors for XaiImageGateway {
    fn is_invalid_api_key(&self, response: &Response) -> bool {
        is_invalid_xai_api_key(response)
    }
}

#[async_trait::async_trait]
impl crate::image::ImageGateway for XaiImageGateway {
    /// PHP's `XaiImageGateway::generateImage()`.
    async fn generate_image(
        &self,
        provider: &Provider,
        model: &str,
        prompt: &str,
        _attachments: &[crate::files::File],
        size: Option<&str>,
        quality: Option<&str>,
        timeout: Option<u64>,
        provider_options: &Map<String, Value>,
    ) -> Result<crate::image::ImageResponse, Error> {
        let mut body = provider_options.clone();
        if !model.is_empty() {
            body.insert("model".into(), model.into());
        }
        if !prompt.is_empty() {
            body.insert("prompt".into(), prompt.into());
        }
        body.insert("response_format".into(), "b64_json".into());
        body.extend(provider.default_image_options(size, quality));

        let request = XaiGateway::client(provider, Some(timeout.unwrap_or(120))).post("images/generations").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;
        let images = data
            .get("data")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|image| crate::image::GeneratedImage::new(image.get("b64_json").and_then(Value::as_str).unwrap_or_default(), Some("image/jpeg")))
            .collect();

        Ok(crate::image::ImageResponse::new(images, crate::image::ImageUsage::default(), crate::responses::data::Meta::new(provider.name(), model))
            .with_raw_response(&response))
    }
}

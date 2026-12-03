//! PHP's `OllamaGateway`: the Ollama Chat API and embeddings.

mod chat;
mod stream;

use std::sync::Arc;

use laravel::http::client::PendingRequest;
use laravel::stream::BoxStream;
use serde_json::{Map, Value};

use crate::embeddings::{EmbeddingGateway, EmbeddingInput, EmbeddingsResponse};
use crate::gateway::http::{FailoverErrors, create_client, with_error_handling};
use crate::gateway::{StepRequest, StepResponse, TextGateway};
use crate::providers::Provider;
use crate::responses::RawResponse;
use crate::responses::data::{Meta, Usage};
use crate::streaming::StepItem;
use crate::Error;

#[derive(Debug, Clone, Default)]
pub struct OllamaGateway;

impl FailoverErrors for OllamaGateway {}

impl OllamaGateway {
    pub fn new() -> Self {
        Self
    }

    /// PHP's `CreatesOllamaClient::client()`: the bearer token is only sent when a key is set.
    pub(crate) fn client(provider: &Provider, timeout: Option<u64>) -> PendingRequest {
        let url = provider.config().get("url").and_then(Value::as_str).unwrap_or("http://localhost:11434").trim_end_matches('/');
        let key = provider.key().unwrap_or_default();
        let headers: Vec<(&str, String)> = if key.is_empty() { Vec::new() } else { vec![("Authorization", format!("Bearer {key}"))] };
        create_client(url, &headers, provider.config().get("headers").and_then(Value::as_object), Some(timeout.unwrap_or(60)))
    }
}

/// PHP's `validateTextResponse()`, shared with embeddings: an empty body or an `error` fails.
fn validate(data: &Value) -> Result<(), Error> {
    let empty = data.as_object().is_none_or(Map::is_empty);
    if empty || data.get("error").is_some_and(|e| !e.is_null()) {
        let message = match data.get("error") {
            Some(Value::String(message)) => message.clone(),
            Some(Value::Null) | None => "Unknown Ollama error.".into(),
            Some(other) => other.to_string(),
        };
        return Err(Error::Ai(format!("Ollama Error: {message}")));
    }
    Ok(())
}

#[async_trait::async_trait]
impl TextGateway for OllamaGateway {
    async fn generate_text_step(&self, request: StepRequest) -> Result<StepResponse, Error> {
        let body = chat::build_body(&request, false).await?;
        let http = Self::client(&request.provider, request.timeout).post("api/chat").json(&body);
        let response = with_error_handling(self, request.provider.name(), http).await?;
        let data: Value = response.json().unwrap_or_default();

        validate(&data)?;

        let has_schema = request.schema.as_ref().is_some_and(|s| !s.is_empty());
        let mut step = chat::parse_text_response(&data, &request.provider, has_schema);
        step.raw = Some(RawResponse::from(&response));
        Ok(step)
    }

    fn generate_stream_step(self: Arc<Self>, invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
        stream::stream_step(self, invocation_id, request)
    }
}

#[async_trait::async_trait]
impl EmbeddingGateway for OllamaGateway {
    async fn generate_embeddings(
        &self,
        provider: &Provider,
        model: &str,
        inputs: &[EmbeddingInput],
        dimensions: u32,
        timeout: u64,
        provider_options: &Map<String, Value>,
    ) -> Result<EmbeddingsResponse, Error> {
        let mut body = provider_options.clone();
        body.insert("model".into(), model.into());
        body.insert("input".into(), inputs.iter().filter_map(EmbeddingInput::as_text).collect::<Vec<_>>().into());
        if dimensions > 0 {
            body.insert("dimensions".into(), dimensions.into());
        }

        let request = Self::client(provider, Some(timeout)).post("api/embed").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().unwrap_or_default();

        validate(&data)?;

        let embeddings = data
            .get("embeddings")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|embedding| embedding.as_array().into_iter().flatten().filter_map(Value::as_f64).collect())
            .collect();
        Ok(EmbeddingsResponse::new(
            embeddings,
            Usage { input_tokens: data.get("prompt_eval_count").and_then(Value::as_u64).unwrap_or(0), output_tokens: 0 },
            Meta::new(provider.name(), model),
        )
        .with_raw_response(&response))
    }
}

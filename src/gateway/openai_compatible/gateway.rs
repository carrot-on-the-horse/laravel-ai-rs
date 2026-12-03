//! PHP's `OpenAiCompatibleGateway`: Chat Completions, embeddings and transcription for any
//! server that speaks the OpenAI API, configured by its `url`.

use std::sync::Arc;

use laravel::http::client::PendingRequest;
use laravel::stream::BoxStream;
use serde_json::{Map, Value, json};

use super::chat::{self, ChatCompletions, string};
use crate::gateway::http::{FailoverErrors, create_client, with_error_handling};
use crate::gateway::{StepRequest, StepResponse, TextGateway};
use crate::providers::Provider;
use crate::responses::data::{Meta, Usage};
use crate::streaming::StepItem;
use crate::Error;

/// Talks to an OpenAI-compatible API.
#[derive(Debug, Clone, Default)]
pub struct OpenAiCompatibleGateway;

impl OpenAiCompatibleGateway {
    pub fn new() -> Self {
        Self
    }

    /// PHP's `CreatesOpenAiCompatibleClient::client()`: the configured URL, with a bearer token
    /// only when a key is configured.
    pub(crate) fn http(provider: &Provider, timeout: Option<u64>) -> Result<PendingRequest, Error> {
        let url = provider.config().get("url").and_then(Value::as_str).filter(|url| !url.trim().is_empty()).ok_or_else(|| {
            Error::invalid(format!("The [{}] openai-compatible provider requires a 'url' to be configured.", provider.name()))
        })?;
        let headers: Vec<(&str, String)> = match provider.key().filter(|key| !key.trim().is_empty()) {
            Some(key) => vec![("Authorization", format!("Bearer {key}"))],
            None => Vec::new(),
        };
        Ok(create_client(url.trim_end_matches('/'), &headers, provider.config().get("headers").and_then(Value::as_object), Some(timeout.unwrap_or(60))))
    }
}

/// The error PHP's provider throws when a model of the given kind is neither configured nor passed.
pub(crate) fn require_model(provider: &Provider, model: &str, kind: &str) -> Result<(), Error> {
    if !model.is_empty() {
        return Ok(());
    }
    Err(Error::invalid(format!(
        "The [{}] openai-compatible provider requires a default {kind} model. Set [models.{kind}.default] in its configuration or pass a model explicitly.",
        provider.name(),
    )))
}

impl FailoverErrors for OpenAiCompatibleGateway {}

#[async_trait::async_trait]
impl ChatCompletions for OpenAiCompatibleGateway {
    fn label(&self) -> &'static str {
        "OpenAiCompatible"
    }

    fn client(&self, provider: &Provider, timeout: Option<u64>) -> Result<PendingRequest, Error> {
        Self::http(provider, timeout)
    }

    async fn build_step_body(&self, request: &StepRequest) -> Result<Map<String, Value>, Error> {
        require_model(&request.provider, &request.model, "text")?;
        chat::build_step_body(self, request).await
    }

    /// The stream options configured on the instance, if any.
    fn stream_options(&self, provider: &Provider) -> Option<Value> {
        provider.config().get("stream_options").cloned()
    }
}

#[async_trait::async_trait]
impl TextGateway for OpenAiCompatibleGateway {
    async fn generate_text_step(&self, request: StepRequest) -> Result<StepResponse, Error> {
        chat::generate_text_step(self, request).await
    }

    fn generate_stream_step(self: Arc<Self>, invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
        chat::stream_step(self, invocation_id, request)
    }
}

#[async_trait::async_trait]
impl crate::embeddings::EmbeddingGateway for OpenAiCompatibleGateway {
    /// PHP's `OpenAiCompatibleGateway::generateEmbeddings()`: float vectors only.
    async fn generate_embeddings(
        &self,
        provider: &Provider,
        model: &str,
        inputs: &[crate::embeddings::EmbeddingInput],
        dimensions: u32,
        timeout: u64,
        provider_options: &Map<String, Value>,
    ) -> Result<crate::embeddings::EmbeddingsResponse, Error> {
        if provider_options.get("encoding_format").and_then(Value::as_str).is_some_and(|format| format != "float") {
            return Err(Error::invalid("This openai-compatible provider only supports float embedding responses."));
        }
        require_model(provider, model, "embeddings")?;

        let mut core = Map::new();
        core.insert("model".into(), model.into());
        core.insert("input".into(), inputs.iter().filter_map(crate::embeddings::EmbeddingInput::as_text).collect::<Vec<_>>().into());
        core.insert("dimensions".into(), if dimensions > 0 { dimensions.into() } else { Value::Null });
        let mut body = provider_options.clone();
        body.extend(chat::array_filter(core));

        let request = Self::http(provider, Some(timeout))?.post("embeddings").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().unwrap_or(Value::Null);

        self.validate_text_response(&data)?;

        Ok(crate::embeddings::EmbeddingsResponse::new(
            parse_embeddings(&data, inputs.len())?,
            Usage { input_tokens: data.pointer("/usage/prompt_tokens").and_then(Value::as_u64).unwrap_or(0), output_tokens: 0 },
            Meta::new(provider.name(), model),
        )
        .with_raw_response(&response))
    }
}

/// PHP's `parseEmbeddings()`: exactly one non-empty numeric vector per input.
fn parse_embeddings(data: &Value, expected: usize) -> Result<Vec<Vec<f64>>, Error> {
    let embeddings: Vec<&Value> =
        data.get("data").and_then(Value::as_array).into_iter().flatten().filter_map(|item| item.get("embedding")).collect();
    if embeddings.len() != expected {
        return Err(Error::Ai(
            "OpenAI-compatible Error: [invalid_response] The response did not contain the expected number of embeddings.".into(),
        ));
    }
    embeddings
        .into_iter()
        .map(|embedding| {
            let values: Option<Vec<f64>> = embedding.as_array().filter(|values| !values.is_empty()).and_then(|values| values.iter().map(numeric).collect());
            values.ok_or_else(|| Error::Ai("OpenAI-compatible Error: [invalid_response] The response contained an invalid embedding vector.".into()))
        })
        .collect()
}

/// PHP's `is_numeric()` and `floatval()`.
fn numeric(value: &Value) -> Option<f64> {
    match value {
        Value::Number(number) => number.as_f64(),
        Value::String(text) => text.trim().parse().ok(),
        _ => None,
    }
}

#[async_trait::async_trait]
impl crate::transcription::TranscriptionGateway for OpenAiCompatibleGateway {
    /// PHP's `OpenAiCompatibleGateway::generateTranscription()`.
    async fn generate_transcription(
        &self,
        provider: &Provider,
        model: &str,
        audio: &crate::files::File,
        language: Option<&str>,
        diarize: bool,
        timeout: u64,
        provider_options: &Map<String, Value>,
    ) -> Result<crate::transcription::TranscriptionResponse, Error> {
        use crate::transcription::{TranscriptionResponse, TranscriptionSegment, TranscriptionUsage};

        require_model(provider, model, "transcription")?;

        let mut core = Map::new();
        core.insert("model".into(), model.into());
        core.insert("language".into(), language.map_or(Value::Null, Value::from));
        core.insert("response_format".into(), json!(if diarize { "diarized_json" } else { "json" }));
        let fields = chat::form_fields(&chat::array_filter(core), provider_options);

        let response = chat::transcribe(self, provider, audio, timeout, fields).await?;
        let data: Value = response.json().unwrap_or_default();

        let segments = data
            .get("segments")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|segment| {
                let seconds = |key: &str| segment.get(key).and_then(Value::as_f64).unwrap_or(0.0);
                TranscriptionSegment::new(string(segment.get("text")), string(segment.get("speaker")), seconds("start"), seconds("end"))
            })
            .collect();
        let tokens = |primary: &str, fallback: &str| {
            data.pointer(primary).filter(|v| !v.is_null()).or_else(|| data.pointer(fallback)).and_then(Value::as_u64).unwrap_or(0)
        };
        let usage = TranscriptionUsage {
            input_tokens: tokens("/usage/input_tokens", "/usage/prompt_tokens"),
            output_tokens: tokens("/usage/output_tokens", "/usage/completion_tokens"),
            audio_seconds: data.pointer("/usage/seconds").filter(|v| !v.is_null()).or_else(|| data.get("duration")).and_then(Value::as_f64),
            ..Default::default()
        };

        Ok(TranscriptionResponse::new(string(data.get("text")), segments, usage, Meta::new(provider.name(), model)).with_raw_response(&response))
    }
}

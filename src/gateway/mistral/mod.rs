//! PHP's `MistralGateway`: chat completions, embeddings, text to speech and transcription.

mod attachments;
mod chat;
mod stream;

use std::sync::Arc;

use laravel::http::client::PendingRequest;
use laravel::stream::BoxStream;
use serde_json::{Map, Value, json};

use crate::audio::{AudioGateway, AudioResponse, DEFAULT_FEMALE, DEFAULT_MALE};
use crate::embeddings::{EmbeddingGateway, EmbeddingInput, EmbeddingsResponse};
use crate::files::File;
use crate::gateway::http::{FailoverErrors, create_client, with_error_handling};
use crate::gateway::{StepRequest, StepResponse, TextGateway};
use crate::providers::Provider;
use crate::responses::RawResponse;
use crate::responses::data::{Meta, Usage};
use crate::streaming::StepItem;
use crate::transcription::{TranscriptionGateway, TranscriptionResponse, TranscriptionSegment, TranscriptionUsage};
use crate::Error;

#[derive(Debug, Clone, Default)]
pub struct MistralGateway;

impl FailoverErrors for MistralGateway {}

impl MistralGateway {
    pub fn new() -> Self {
        Self
    }

    pub(crate) fn client(provider: &Provider, timeout: Option<u64>) -> PendingRequest {
        let url = provider.config().get("url").and_then(Value::as_str).unwrap_or("https://api.mistral.ai/v1").trim_end_matches('/');
        create_client(
            url,
            &[("Authorization", format!("Bearer {}", provider.key().unwrap_or_default()))],
            provider.config().get("headers").and_then(Value::as_object),
            Some(timeout.unwrap_or(60)),
        )
    }
}

#[async_trait::async_trait]
impl TextGateway for MistralGateway {
    async fn generate_text_step(&self, request: StepRequest) -> Result<StepResponse, Error> {
        let body = chat::build_body(&request).await?;
        let http = Self::client(&request.provider, request.timeout).post("chat/completions").json(&body);
        let response = with_error_handling(self, request.provider.name(), http).await?;
        let data: Value = response.json().map_err(Error::Request)?;

        chat::validate_text_response(&data)?;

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
impl AudioGateway for MistralGateway {
    async fn generate_audio(
        &self,
        provider: &Provider,
        model: &str,
        text: &str,
        voice: &str,
        _instructions: Option<&str>,
        timeout: u64,
        provider_options: &Map<String, Value>,
    ) -> Result<AudioResponse, Error> {
        let voice = match voice {
            DEFAULT_MALE => "en_paul_neutral",
            DEFAULT_FEMALE => "gb_jane_neutral",
            voice => voice,
        };

        let mut body = provider_options.clone();
        body.insert("model".into(), model.into());
        body.insert("input".into(), text.into());
        body.insert("voice_id".into(), voice.into());
        body.insert("response_format".into(), "mp3".into());

        let request = Self::client(provider, Some(timeout)).post("audio/speech").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().unwrap_or_default();

        let audio = data.get("audio_data").and_then(Value::as_str).filter(|audio| !audio.is_empty());
        let Some(audio) = audio else {
            return Err(Error::Runtime("No audio data received from Mistral API.".into()));
        };

        Ok(AudioResponse::new(audio, Usage::default(), Meta::new(provider.name(), model), Some("audio/mpeg")))
    }
}

#[async_trait::async_trait]
impl EmbeddingGateway for MistralGateway {
    async fn generate_embeddings(
        &self,
        provider: &Provider,
        model: &str,
        inputs: &[EmbeddingInput],
        _dimensions: u32,
        timeout: u64,
        provider_options: &Map<String, Value>,
    ) -> Result<EmbeddingsResponse, Error> {
        let mut body = provider_options.clone();
        body.insert("model".into(), model.into());
        body.insert("input".into(), inputs.iter().filter_map(EmbeddingInput::as_text).collect::<Vec<_>>().into());

        let request = Self::client(provider, Some(timeout)).post("embeddings").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;

        let embeddings = data
            .get("data")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|item| item.get("embedding").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_f64).collect())
            .collect();
        Ok(EmbeddingsResponse::new(
            embeddings,
            Usage { input_tokens: data.pointer("/usage/prompt_tokens").and_then(Value::as_u64).unwrap_or(0), output_tokens: 0 },
            Meta::new(provider.name(), model),
        )
        .with_raw_response(&response))
    }
}

#[async_trait::async_trait]
impl TranscriptionGateway for MistralGateway {
    async fn generate_transcription(
        &self,
        provider: &Provider,
        model: &str,
        audio: &File,
        language: Option<&str>,
        diarize: bool,
        timeout: u64,
        provider_options: &Map<String, Value>,
    ) -> Result<TranscriptionResponse, Error> {
        let mut params = provider_options.clone();
        params.insert("model".into(), model.into());
        if diarize {
            params.insert("diarize".into(), true.into());
            params.insert("timestamp_granularities".into(), json!(["segment"]));
        } else if let Some(language) = language.filter(|l| !l.is_empty()) {
            params.insert("language".into(), language.into());
        }

        let mime = audio.resolve_mime_type().await;
        let mut attachment =
            laravel::http::client::Attachment::from_data(audio.content().await?, crate::transcription::audio_filename(audio, mime.as_deref()));
        if let Some(mime) = audio.mime_type() {
            attachment = attachment.mime(mime);
        }
        let request = Self::client(provider, Some(timeout)).attach("file", attachment).post("audio/transcriptions").form(multipart_params(&params));
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;

        let segments = data
            .get("segments")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|segment| {
                let text = |key: &str| segment.get(key).and_then(Value::as_str).unwrap_or_default().to_string();
                let seconds = |key: &str| segment.get(key).and_then(Value::as_f64).unwrap_or(0.0);
                TranscriptionSegment::new(text("text"), text("speaker_id"), seconds("start"), seconds("end"))
            })
            .collect();
        let usage = TranscriptionUsage {
            input_tokens: data.pointer("/usage/prompt_tokens").and_then(Value::as_u64).unwrap_or(0),
            output_tokens: data.pointer("/usage/completion_tokens").and_then(Value::as_u64).unwrap_or(0),
            audio_seconds: data.pointer("/usage/prompt_audio_seconds").and_then(Value::as_f64),
            ..Default::default()
        };

        Ok(TranscriptionResponse::new(
            data.get("text").and_then(Value::as_str).unwrap_or_default(),
            segments,
            usage,
            Meta::new(provider.name(), model),
        )
        .with_raw_response(&response))
    }
}

/// PHP's `multipartParams()`: one part per value, with arrays sent as repeated parts.
fn multipart_params(params: &Map<String, Value>) -> Vec<(String, String)> {
    let mut parts = Vec::new();
    for (name, value) in params {
        let items = match value {
            Value::Array(items) => items.clone(),
            other => vec![other.clone()],
        };
        for item in items {
            let contents = match item {
                Value::Null => continue,
                Value::String(text) => text,
                Value::Bool(flag) => if flag { "1" } else { "" }.to_string(),
                other => other.to_string(),
            };
            parts.push((name.clone(), contents));
        }
    }
    parts
}

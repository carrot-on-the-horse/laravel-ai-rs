//! PHP's `ElevenLabsGateway`: text to speech and speech to text.

use serde_json::{Map, Value};

use crate::audio::{AudioGateway, AudioResponse, DEFAULT_FEMALE, DEFAULT_MALE};
use crate::files::File;
use crate::gateway::http::{FailoverErrors, create_client, with_error_handling};
use crate::providers::Provider;
use crate::responses::data::{Meta, Usage};
use crate::transcription::{TranscriptionGateway, TranscriptionResponse, TranscriptionSegment, TranscriptionUsage};
use crate::Error;

#[derive(Debug, Clone, Default)]
pub struct ElevenLabsGateway;

impl FailoverErrors for ElevenLabsGateway {}

impl ElevenLabsGateway {
    fn client(provider: &Provider, timeout: u64) -> laravel::http::client::PendingRequest {
        let url = provider.config().get("url").and_then(Value::as_str).unwrap_or("https://api.elevenlabs.io/v1").trim_end_matches('/');
        let headers: Vec<(&str, String)> =
            provider.key().filter(|key| !key.is_empty()).map(|key| ("xi-api-key", key.to_string())).into_iter().collect();
        create_client(url, &headers, provider.config().get("headers").and_then(Value::as_object), Some(timeout))
    }
}

/// PHP's `splitQueryOptions()`: the options ElevenLabs takes in the query string, with booleans
/// spelled out, and the rest for the body.
fn split_query_options(provider_options: &Map<String, Value>, query_options: &[&str]) -> (Vec<(String, String)>, Map<String, Value>) {
    let mut query = Vec::new();
    let mut body = Map::new();
    for (name, value) in provider_options {
        if query_options.contains(&name.as_str()) {
            let value = match value {
                Value::Bool(flag) => flag.to_string(),
                Value::String(text) => text.clone(),
                Value::Null => String::new(),
                other => other.to_string(),
            };
            query.push((name.clone(), value));
        } else {
            body.insert(name.clone(), value.clone());
        }
    }
    (query, body)
}

/// A multipart form field's text, as PHP sends a scalar; null leaves the field out.
fn form_value(value: &Value) -> Option<String> {
    match value {
        Value::Null => None,
        Value::String(text) => Some(text.clone()),
        Value::Bool(flag) => Some(if *flag { "1" } else { "0" }.into()),
        Value::Number(number) => Some(number.to_string()),
        other => Some(other.to_string()),
    }
}

#[async_trait::async_trait]
impl AudioGateway for ElevenLabsGateway {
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
            DEFAULT_MALE => "onwK4e9ZLuTAKqWW03F9",
            DEFAULT_FEMALE => "XrExE9yKIg1WjnnlVkGX",
            voice => voice,
        };

        let (query, mut body) = split_query_options(provider_options, &["output_format", "enable_logging", "optimize_streaming_latency"]);
        body.insert("model_id".into(), model.into());
        body.insert("text".into(), text.into());

        let request = Self::client(provider, timeout).query(&query).post(format!("text-to-speech/{voice}")).json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;

        use base64::Engine;
        let mime = response.header("Content-Type").filter(|mime| !mime.is_empty()).unwrap_or("audio/mpeg").to_string();
        Ok(AudioResponse::new(
            base64::engine::general_purpose::STANDARD.encode(response.bytes()),
            Usage::default(),
            Meta::new(provider.name(), model),
            Some(&mime),
        )
        .with_raw_response(&response))
    }
}

#[async_trait::async_trait]
impl TranscriptionGateway for ElevenLabsGateway {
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
        let (query, body) = split_query_options(provider_options, &["enable_logging"]);

        let mut fields: Vec<(String, String)> = body.iter().filter_map(|(name, value)| Some((name.clone(), form_value(value)?))).collect();
        let mut core = vec![("model_id", model.to_string())];
        if let Some(language) = language.filter(|l| !l.is_empty()) {
            core.push(("language_code", language.to_string()));
        }
        core.push(("diarize", diarize.to_string()));
        for (name, value) in core {
            fields.retain(|(existing, _)| existing != name);
            fields.push((name.to_string(), value));
        }

        let mut attachment = laravel::http::client::Attachment::from_data(audio.content().await?, "file");
        if let Some(mime) = audio.mime_type() {
            attachment = attachment.mime(mime);
        }
        let request = Self::client(provider, timeout).query(&query).attach("file", attachment).post("speech-to-text").form(&fields);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;

        let segments = if diarize { data.get("words").and_then(Value::as_array).cloned().unwrap_or_default() } else { Vec::new() };
        let segments = segments
            .iter()
            .filter(|segment| segment.get("type").and_then(Value::as_str) == Some("word"))
            .map(|segment| {
                let text = |key: &str| segment.get(key).and_then(Value::as_str).unwrap_or_default().to_string();
                let seconds = |key: &str| segment.get(key).and_then(Value::as_f64).unwrap_or(0.0);
                TranscriptionSegment::new(text("text"), text("speaker_id"), seconds("start"), seconds("end"))
            })
            .collect();

        Ok(TranscriptionResponse::new(
            data.get("text").and_then(Value::as_str).unwrap_or_default(),
            segments,
            TranscriptionUsage { audio_seconds: data.get("audio_duration_secs").and_then(Value::as_f64), ..Default::default() },
            Meta::new(provider.name(), model),
        )
        .with_raw_response(&response))
    }
}

//! The Gemini Interactions API gateway (PHP's `Laravel\Ai\Gateway\Gemini\GeminiGateway`).
//!
//! Text generation and streaming are ported. Images, audio, transcription, embeddings,
//! classification, files and stores come with their tests.

mod attachments;
pub(crate) mod classification;
mod files;
mod stores;
mod request;

pub use request::map_tools;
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

#[async_trait::async_trait]
impl crate::audio::AudioGateway for GeminiGateway {
    /// PHP's `GeminiGateway::generateAudio()`: an interaction asking for audio, wrapped as WAV.
    async fn generate_audio(
        &self,
        provider: &Provider,
        model: &str,
        text: &str,
        voice: &str,
        instructions: Option<&str>,
        timeout: u64,
        provider_options: &serde_json::Map<String, Value>,
    ) -> Result<crate::audio::AudioResponse, Error> {
        let voice = match voice {
            crate::audio::DEFAULT_FEMALE => "Kore",
            crate::audio::DEFAULT_MALE => "Puck",
            name => name,
        };
        let input = match instructions.map(str::trim).filter(|i| !i.is_empty()) {
            Some(instructions) => format!("{instructions}\n\n{text}"),
            None => text.to_string(),
        };
        let mut generation_config = provider_options.get("generation_config").cloned().unwrap_or_else(|| Value::Object(Default::default()));
        crate::support::replace_recursive(&mut generation_config, serde_json::json!({"speech_config": [{"voice": voice}]}));

        let mut body = serde_json::Map::new();
        body.insert("store".into(), false.into());
        body.extend(provider_options.clone());
        body.insert("model".into(), model.into());
        body.insert("input".into(), input.into());
        body.insert("response_format".into(), serde_json::json!({"type": "audio"}));
        body.insert("generation_config".into(), generation_config);

        let http = Self::client(provider, Some(timeout)).post("interactions").json(&body);
        let response = with_error_handling(self, provider.name(), http).await?;
        let data: Value = response.json().map_err(Error::Request)?;

        let audio = output_blocks(&data, "audio").into_iter().next().unwrap_or_default();
        let encoded = audio.get("data").and_then(Value::as_str).filter(|d| !d.is_empty());
        let Some(encoded) = encoded else {
            return Err(Error::Runtime("No audio data received from Gemini API.".into()));
        };
        use base64::Engine;
        let engine = base64::engine::general_purpose::STANDARD;
        let pcm = engine.decode(encoded).map_err(|_| Error::Runtime("Gemini returned invalid audio data.".into()))?;
        let sample_rate = audio.get("sample_rate").and_then(Value::as_u64).unwrap_or(24000) as u32;
        let channels = audio.get("channels").and_then(Value::as_u64).unwrap_or(1) as u16;

        let text_usage = response::extract_usage(&data);
        let usage = crate::responses::data::Usage { input_tokens: text_usage.input_tokens, output_tokens: text_usage.output_tokens };

        Ok(crate::audio::AudioResponse::new(
            engine.encode(crate::audio::pcm_to_wav(&pcm, sample_rate, channels)),
            usage,
            crate::responses::data::Meta::new(provider.name(), model),
            Some("audio/wav"),
        )
        .with_raw_response(&response))
    }
}

#[async_trait::async_trait]
impl crate::transcription::TranscriptionGateway for GeminiGateway {
    /// PHP's `GeminiGateway::generateTranscription()`. Only the transcribe models take a
    /// transcription config; other models are asked in prose.
    async fn generate_transcription(
        &self,
        provider: &Provider,
        model: &str,
        audio: &crate::files::File,
        language: Option<&str>,
        diarize: bool,
        timeout: u64,
        provider_options: &serde_json::Map<String, Value>,
    ) -> Result<crate::transcription::TranscriptionResponse, Error> {
        use base64::Engine;
        let audio_block = serde_json::json!({
            "type": "audio",
            "mime_type": audio.resolve_mime_type().await.unwrap_or_else(|| "audio/mp3".into()),
            "data": base64::engine::general_purpose::STANDARD.encode(audio.content().await?),
        });
        if model.contains("transcribe") {
            self.transcribe_with_config(provider, model, audio_block, language, diarize, timeout, provider_options).await
        } else {
            self.transcribe_with_prompt(provider, model, audio_block, language, diarize, timeout, provider_options).await
        }
    }
}

const TIMESTAMP_PROMPT: &str = "Return the full transcript and a list of segments. Use MM:SS or HH:MM:SS timestamps, with optional fractional seconds, for start_time and end_time.";

impl GeminiGateway {
    #[allow(clippy::too_many_arguments)]
    async fn transcribe_with_config(
        &self,
        provider: &Provider,
        model: &str,
        audio_block: Value,
        language: Option<&str>,
        diarize: bool,
        timeout: u64,
        provider_options: &serde_json::Map<String, Value>,
    ) -> Result<crate::transcription::TranscriptionResponse, Error> {
        use crate::transcription::{TranscriptionResponse, TranscriptionUsage};

        let mut transcription_config = serde_json::Map::new();
        if let Some(language) = language {
            transcription_config.insert("language_codes".into(), serde_json::json!([language]));
        }
        if diarize {
            transcription_config.insert(
                "mode".into(),
                serde_json::json!({"type": "verbatim", "diarization_mode": "speaker", "timestamp_granularities": ["word"]}),
            );
        }
        let mut generation_config = provider_options.get("generation_config").cloned().unwrap_or_else(|| Value::Object(Default::default()));
        if !transcription_config.is_empty() {
            crate::support::replace_recursive(&mut generation_config, serde_json::json!({"transcription_config": transcription_config}));
        }

        let mut body = serde_json::Map::new();
        body.insert("store".into(), false.into());
        body.extend(provider_options.clone());
        body.insert("model".into(), model.into());
        body.insert("input".into(), Value::Array(vec![audio_block]));
        if generation_config.as_object().is_some_and(|c| !c.is_empty()) {
            body.insert("generation_config".into(), generation_config);
        } else {
            body.remove("generation_config");
        }

        let http = Self::client(provider, Some(timeout)).post("interactions").json(&body);
        let response = with_error_handling(self, provider.name(), http).await?;
        let data: Value = response.json().map_err(Error::Request)?;
        let steps = response::steps_of(&data);

        Ok(TranscriptionResponse::new(
            response::extract_text(&steps).trim(),
            speaker_segments(&steps),
            TranscriptionUsage::from_text(response::extract_usage(&data), None),
            crate::responses::data::Meta::new(provider.name(), model),
        )
        .with_raw_response(&response))
    }

    #[allow(clippy::too_many_arguments)]
    async fn transcribe_with_prompt(
        &self,
        provider: &Provider,
        model: &str,
        audio_block: Value,
        language: Option<&str>,
        diarize: bool,
        timeout: u64,
        provider_options: &serde_json::Map<String, Value>,
    ) -> Result<crate::transcription::TranscriptionResponse, Error> {
        use crate::transcription::{TranscriptionResponse, TranscriptionSegment, TranscriptionUsage, timestamp_to_seconds};

        let prompt = match (diarize, language) {
            (true, Some(language)) => format!("Transcribe this audio with timestamps in {language}. {TIMESTAMP_PROMPT}"),
            (true, None) => format!("Transcribe this audio with timestamps. {TIMESTAMP_PROMPT}"),
            (false, Some(language)) => format!("Transcribe this audio. Output only the transcription in {language}."),
            (false, None) => "Transcribe this audio. Output only the transcription text.".to_string(),
        };

        let mut body = serde_json::Map::new();
        body.insert("store".into(), false.into());
        body.extend(provider_options.clone());
        body.insert("model".into(), model.into());
        body.insert("input".into(), serde_json::json!([{"type": "text", "text": prompt}, audio_block]));
        if diarize {
            body.insert(
                "response_format".into(),
                serde_json::json!({
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "transcript": {"type": "string"},
                            "segments": {
                                "type": "array",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "text": {"type": "string"},
                                        "start_time": {"type": "string"},
                                        "end_time": {"type": "string"},
                                    },
                                    "required": ["text", "start_time", "end_time"],
                                },
                            },
                        },
                        "required": ["transcript", "segments"],
                    },
                }),
            );
        }

        let http = Self::client(provider, Some(timeout)).post("interactions").json(&body);
        let response = with_error_handling(self, provider.name(), http).await?;
        let payload: Value = response.json().map_err(Error::Request)?;
        let text = response::extract_text(&response::steps_of(&payload));

        let (text, segments) = if diarize {
            let data: Value = serde_json::from_str(if text.is_empty() { "{}" } else { &text }).unwrap_or_default();
            let segments = data
                .get("segments")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .map(|segment| {
                    let field = |key: &str, default: &str| segment.get(key).and_then(Value::as_str).unwrap_or(default).to_string();
                    TranscriptionSegment::new(
                        field("text", ""),
                        "",
                        timestamp_to_seconds(&field("start_time", "0:00")),
                        timestamp_to_seconds(&field("end_time", "0:00")),
                    )
                })
                .collect();
            (data.get("transcript").and_then(Value::as_str).unwrap_or_default().to_string(), segments)
        } else {
            (text, Vec::new())
        };

        Ok(TranscriptionResponse::new(
            text.trim(),
            segments,
            TranscriptionUsage::from_text(response::extract_usage(&payload), None),
            crate::responses::data::Meta::new(provider.name(), model),
        )
        .with_raw_response(&response))
    }
}

/// Groups Gemini's word annotations into one segment per speaker turn.
fn speaker_segments(steps: &[Value]) -> Vec<crate::transcription::TranscriptionSegment> {
    use crate::transcription::{TranscriptionSegment, timestamp_to_seconds};
    let offset = |word: &Value, key: &str| timestamp_to_seconds(word.get(key).and_then(Value::as_str).unwrap_or_default().trim_end_matches('s'));
    let words = steps
        .iter()
        .flat_map(|step| step.get("content").and_then(Value::as_array).cloned().unwrap_or_default())
        .flat_map(|block| block.get("annotations").and_then(Value::as_array).cloned().unwrap_or_default())
        .filter(|annotation| annotation.get("type").and_then(Value::as_str) == Some("word_info"));

    let mut segments: Vec<TranscriptionSegment> = Vec::new();
    for word in words {
        let text = word.get("text").map(response::scalar).unwrap_or_default();
        let speaker = word.get("speaker").map(response::scalar).unwrap_or_default();
        match segments.last_mut() {
            Some(last) if last.speaker == speaker => {
                last.text = format!("{} {text}", last.text).trim().to_string();
                last.end_seconds = offset(&word, "end_offset");
            }
            _ => segments.push(TranscriptionSegment::new(text, speaker, offset(&word, "start_offset"), offset(&word, "end_offset"))),
        }
    }
    segments
}

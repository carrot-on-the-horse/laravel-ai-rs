//! The OpenRouter gateway (PHP's `Laravel\Ai\Gateway\OpenRouter`): Chat Completions with
//! OpenRouter's server tools, reasoning details and citations, plus images, speech,
//! transcription, embeddings, reranking, files and the decisions API.

mod attachments;
mod classification;
mod files;
mod stream;

use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::http::client::PendingRequest;
use laravel::stream::BoxStream;
use serde_json::{Map, Value, json};

use crate::files::File;
use crate::gateway::http::{FailoverErrors, create_client, with_error_handling};
use crate::gateway::openai_compatible::chat::{
    self, ChatCompletions, array_filter, choice, insert_sampling, insert_tools, message, model, parse_tool_calls, string,
};
use crate::gateway::{StepRequest, StepResponse, TextGateway, decode_structured_output};
use crate::lab::Lab;
use crate::messages::AssistantMessage;
use crate::provider_tools::ProviderTool;
use crate::providers::Provider;
use crate::responses::data::{FinishReason, Meta, TextUsage, UrlCitation, Usage};
use crate::streaming::StepItem;
use crate::Error;

pub use classification::OpenRouterClassificationGateway;
pub use files::OpenRouterFileGateway;

const DEFAULT_URL: &str = "https://openrouter.ai/api/v1";

/// Talks to the OpenRouter API.
#[derive(Debug, Clone, Default)]
pub struct OpenRouterGateway;

impl OpenRouterGateway {
    pub fn new() -> Self {
        Self
    }
}

/// PHP's `CreatesOpenRouterClient::baseUrl()`.
pub(crate) fn base_url(provider: &Provider) -> String {
    provider.config().get("url").and_then(Value::as_str).unwrap_or(DEFAULT_URL).trim_end_matches('/').to_string()
}

/// PHP's `CreatesOpenRouterClient::client()`: a bearer token and the optional attribution headers.
pub(crate) fn client(provider: &Provider, base_url: &str, timeout: Option<u64>) -> PendingRequest {
    let config = provider.config();
    let mut headers = vec![("Authorization", format!("Bearer {}", provider.key().unwrap_or_default()))];
    for (key, header) in [("http_referer", "HTTP-Referer"), ("x_title", "X-OpenRouter-Title")] {
        if let Some(value) = config.get(key).and_then(Value::as_str).filter(|v| !v.is_empty()) {
            headers.push((header, value.to_string()));
        }
    }
    create_client(base_url, &headers, config.get("headers").and_then(Value::as_object), Some(timeout.unwrap_or(60)))
}

impl FailoverErrors for OpenRouterGateway {}

/// PHP's `ParsesTextResponses::validateTextResponse()`: errors OpenRouter reports in a
/// successful response, with rate limits and overloads told apart by their code.
pub(crate) fn validate_response<G: FailoverErrors>(gateway: &G, data: &Value) -> Result<(), Error> {
    let empty = match data {
        Value::Object(map) => map.is_empty(),
        Value::Array(items) => items.is_empty(),
        Value::Null => true,
        _ => false,
    };
    if !empty && data.get("error").is_none_or(Value::is_null) {
        return Ok(());
    }
    let present = |pointer: &str| data.pointer(pointer).filter(|v| !v.is_null());
    let kind = present("/error/type").or_else(|| present("/error/code")).map_or_else(|| "unknown".to_string(), |v| string(Some(v)));
    let text = present("/error/message").map_or_else(|| "Unknown OpenRouter error.".to_string(), |v| string(Some(v)));
    let message = format!("OpenRouter Error: [{kind}] {text}");

    match data.pointer("/error/code").and_then(Value::as_u64) {
        Some(429) => Err(Error::RateLimited(message)),
        Some(code) if gateway.overloaded_status_codes().iter().any(|c| u64::from(*c) == code) => Err(Error::ProviderOverloaded(message)),
        _ => Err(Error::Ai(message)),
    }
}

/// PHP's `extractCitations()`: the URL citations among the annotations.
pub(crate) fn citations(annotations: Option<&Value>) -> Vec<UrlCitation> {
    annotations
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|annotation| annotation.get("type").and_then(Value::as_str) == Some("url_citation"))
        .map(|annotation| {
            let citation = annotation.get("url_citation").cloned().unwrap_or_default();
            let index = |key: &str| citation.get(key).and_then(|v| v.as_u64().or_else(|| v.as_f64().map(|f| f as u64)));
            UrlCitation {
                url: string(citation.get("url")),
                title: citation.get("title").and_then(Value::as_str).map(str::to_string),
                start_index: index("start_index"),
                end_index: index("end_index"),
            }
        })
        .collect()
}

/// `(string) ($detail['text'] ?? $detail['summary'] ?? '')`.
pub(crate) fn detail_text(detail: &Value) -> String {
    let text = detail.get("text").filter(|v| !v.is_null()).or_else(|| detail.get("summary").filter(|v| !v.is_null()));
    string(text)
}

/// PHP's `extractFinishReason()`, which leaves `stop` as it is even when tools were called.
pub(crate) fn finish_reason(reason: &str) -> FinishReason {
    match reason {
        "stop" => FinishReason::Stop,
        "tool_calls" => FinishReason::ToolCalls,
        "length" => FinishReason::Length,
        "content_filter" => FinishReason::ContentFilter,
        _ => FinishReason::Unknown,
    }
}

/// PHP's `extractUsage()`, with the cache write tokens OpenRouter reports.
pub(crate) fn usage(data: &Value) -> TextUsage {
    let usage = data.get("usage").cloned().unwrap_or_default();
    TextUsage {
        input_tokens: usage.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0),
        output_tokens: usage.get("completion_tokens").and_then(Value::as_u64).unwrap_or(0),
        cache_read_input_tokens: usage.pointer("/prompt_tokens_details/cached_tokens").and_then(Value::as_u64),
        cache_write_input_tokens: usage.pointer("/prompt_tokens_details/cache_write_tokens").and_then(Value::as_u64),
        reasoning_tokens: usage.pointer("/completion_tokens_details/reasoning_tokens").and_then(Value::as_u64),
    }
}

/// PHP's `applyPromptCacheBreakpoints()`: the requested cache breakpoint on the system message.
fn apply_prompt_cache_breakpoints(body: &mut Map<String, Value>, request: &StepRequest) {
    let Some(cache) = request.options.as_ref().and_then(|o| o.cache_instructions.as_ref()) else { return };
    let Some(system) = body.get_mut("messages").and_then(|m| m.get_mut(0)).filter(|m| m.get("role").and_then(Value::as_str) == Some("system")) else {
        return;
    };
    let mut content = match system.get("content") {
        Some(Value::String(text)) => json!([{"type": "text", "text": text}]),
        Some(other) => other.clone(),
        None => json!([]),
    };
    let mut control = Map::new();
    control.insert("type".into(), "ephemeral".into());
    if let Some(ttl) = cache.ttl.as_ref().filter(|t| !t.is_empty()) {
        control.insert("ttl".into(), ttl.clone().into());
    }
    if let Some(last) = content.as_array_mut().and_then(|parts| parts.last_mut()).and_then(Value::as_object_mut) {
        last.insert("cache_control".into(), Value::Object(control));
    }
    system["content"] = content;
}

/// PHP's `serverToolOptions()`: the tool's limits, then its OpenRouter options.
fn server_tool_options(max: Option<u32>, allowed_domains: &[String], extra: Map<String, Value>, options: Map<String, Value>) -> Map<String, Value> {
    let mut parameters = Map::new();
    parameters.insert("max_uses".into(), max.map_or(Value::Null, Value::from));
    parameters.insert("allowed_domains".into(), json!(allowed_domains));
    parameters.extend(extra);
    let mut parameters = array_filter(parameters);
    // PHP's `+`: the mapped keys win.
    for (key, value) in options {
        parameters.entry(key).or_insert(value);
    }
    let mut definition = Map::new();
    if !parameters.is_empty() {
        definition.insert("parameters".into(), Value::Object(parameters));
    }
    definition
}

#[async_trait::async_trait]
impl ChatCompletions for OpenRouterGateway {
    fn label(&self) -> &'static str {
        "OpenRouter"
    }

    fn client(&self, provider: &Provider, timeout: Option<u64>) -> Result<PendingRequest, Error> {
        Ok(client(provider, &base_url(provider), timeout))
    }

    /// PHP's `BuildsTextRequests::buildTextRequestBody()`.
    async fn build_step_body(&self, request: &StepRequest) -> Result<Map<String, Value>, Error> {
        let provider = &request.provider;
        let options = request.options.as_ref();

        let mut body = Map::new();
        body.insert("model".into(), request.model.clone().into());
        body.insert(
            "messages".into(),
            Value::Array(chat::map_messages(self, &request.messages, request.instructions.as_deref(), provider).await?),
        );
        insert_tools(self, request, &mut body)?;

        if let Some(schema) = request.schema.as_ref().filter(|s| !s.is_empty()) {
            let strict = options.and_then(|o| o.agent.as_ref()).is_some_and(|a| a.strict());
            body.insert("response_format".into(), chat::json_schema_response_format(schema, strict));
        }
        if let Some(max_tokens) = options.and_then(|o| o.max_tokens) {
            body.insert("max_tokens".into(), max_tokens.into());
        }
        insert_sampling(request, &mut body);
        body.extend(options.and_then(|o| o.provider_options(provider.driver())).unwrap_or_default());

        apply_prompt_cache_breakpoints(&mut body, request);
        Ok(body)
    }

    fn map_provider_tool(&self, tool: ProviderTool<'_>, _provider: &Provider) -> Result<Value, Error> {
        let options = tool.provider_options(Lab::OpenRouter.as_str());
        let (kind, parameters) = match tool {
            ProviderTool::WebFetch(fetch) => ("openrouter:web_fetch", server_tool_options(fetch.max_fetches, &fetch.allowed_domains, Map::new(), options)),
            ProviderTool::WebSearch(search) => {
                let mut extra = Map::new();
                if search.has_location() {
                    let mut location = Map::new();
                    location.insert("type".into(), "approximate".into());
                    for (key, value) in [("city", &search.city), ("region", &search.region), ("country", &search.country)] {
                        location.insert(key.into(), value.clone().map_or(Value::Null, Value::from));
                    }
                    extra.insert("user_location".into(), Value::Object(array_filter(location)));
                }
                ("openrouter:web_search", server_tool_options(search.max_searches, &search.allowed_domains, extra, options))
            }
            _ => return Err(Error::Runtime(format!("OpenRouter does not support [{}] provider tools.", tool.name()))),
        };
        let mut definition = Map::new();
        definition.insert("type".into(), kind.into());
        definition.extend(parameters);
        Ok(Value::Object(definition))
    }

    fn supports_strict_tools(&self) -> bool {
        true
    }

    /// PHP's `MapsMessages::mapAssistantMessage()`: the reasoning details replayed with the
    /// tool calls they produced.
    fn map_reasoning_replay(&self, message: &AssistantMessage) -> Map<String, Value> {
        let mut replay = Map::new();
        if !message.replay_blocks.is_empty() {
            replay.insert("reasoning_details".into(), Value::Array(message.replay_blocks.clone()));
        }
        replay
    }

    async fn map_attachments(&self, attachments: &[File], _provider: &Provider) -> Result<Vec<Value>, Error> {
        attachments::map_attachments(attachments).await
    }

    fn validate_text_response(&self, data: &Value) -> Result<(), Error> {
        validate_response(self, data)
    }

    /// PHP's `ParsesTextResponses::parseTextResponse()`.
    fn parse_text_response(&self, data: &Value, provider: &Provider, structured: bool) -> StepResponse {
        let message = message(data);
        let text = string(message.get("content"));
        let mut meta = Meta::new(provider.name(), model(data));
        meta.citations = citations(message.get("annotations"));

        let details: Vec<Value> = message.get("reasoning_details").and_then(Value::as_array).cloned().unwrap_or_default();
        let reasoning = match message.get("reasoning").map(|r| string(Some(r))).filter(|r| !r.trim().is_empty()) {
            Some(reasoning) => reasoning,
            None => {
                let texts: Vec<String> = details.iter().map(detail_text).collect();
                crate::gateway::text_loop::join_reasoning(texts.iter().map(String::as_str))
            }
        };

        StepResponse {
            structured: structured.then(|| decode_structured_output(Some(&text))),
            replay_blocks: details,
            reasoning,
            ..StepResponse::new(
                text,
                parse_tool_calls(message),
                finish_reason(choice(data).get("finish_reason").and_then(Value::as_str).unwrap_or_default()),
                usage(data),
                meta,
            )
        }
    }

    fn extract_usage(&self, data: &Value) -> TextUsage {
        usage(data)
    }
}

#[async_trait::async_trait]
impl TextGateway for OpenRouterGateway {
    async fn generate_text_step(&self, request: StepRequest) -> Result<StepResponse, Error> {
        chat::generate_text_step(self, request).await
    }

    fn generate_stream_step(self: Arc<Self>, invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
        stream::stream_step(self, invocation_id, request)
    }
}

#[async_trait::async_trait]
impl crate::image::ImageGateway for OpenRouterGateway {
    /// PHP's `OpenRouterGateway::generateImage()`: the `images` endpoint.
    async fn generate_image(
        &self,
        provider: &Provider,
        model: &str,
        prompt: &str,
        attachments: &[File],
        size: Option<&str>,
        quality: Option<&str>,
        timeout: Option<u64>,
        provider_options: &Map<String, Value>,
    ) -> Result<crate::image::ImageResponse, Error> {
        use crate::image::{GeneratedImage, ImageResponse, ImageUsage};

        let mut body = provider_options.clone();
        let image_config = body.shift_remove("image_config").unwrap_or_default();
        let mut config = Map::new();
        config.insert("aspect_ratio".into(), image_config.get("aspect_ratio").cloned().unwrap_or_default());
        config.insert("resolution".into(), image_config.get("image_size").cloned().unwrap_or_default());
        body.extend(array_filter(config));

        let mut core = Map::new();
        core.insert("model".into(), model.into());
        core.insert("prompt".into(), prompt.into());
        core.extend(provider.default_image_options(size, quality));
        core.insert("input_references".into(), Value::Array(attachments::map_attachments(attachments).await?));
        body.extend(array_filter(core));

        let request = ChatCompletions::client(self, provider, Some(timeout.unwrap_or(120)))?.post("images").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().unwrap_or_default();

        let images = data
            .get("data")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|image| {
                GeneratedImage::new(string(image.get("b64_json")), Some(image.get("media_type").and_then(Value::as_str).unwrap_or("image/png")))
            })
            .collect();
        let tokens = |key: &str| data.pointer(&format!("/usage/{key}")).and_then(Value::as_u64).unwrap_or(0);
        let usage = ImageUsage { input_tokens: tokens("prompt_tokens"), output_tokens: tokens("completion_tokens"), ..Default::default() };

        Ok(ImageResponse::new(images, usage, Meta::new(provider.name(), model)).with_raw_response(&response))
    }
}

/// Whether the model is one of Gemini's speech models, which only speak PCM.
fn is_gemini_tts_model(model: &str) -> bool {
    model.contains("gemini") && model.contains("tts")
}

#[async_trait::async_trait]
impl crate::audio::AudioGateway for OpenRouterGateway {
    /// PHP's `OpenRouterGateway::generateAudio()`: `audio/speech`.
    async fn generate_audio(
        &self,
        provider: &Provider,
        model: &str,
        text: &str,
        voice: &str,
        instructions: Option<&str>,
        timeout: u64,
        provider_options: &Map<String, Value>,
    ) -> Result<crate::audio::AudioResponse, Error> {
        let gemini = is_gemini_tts_model(model);
        let voice = match (voice, gemini) {
            (crate::audio::DEFAULT_MALE, true) => "Puck",
            (crate::audio::DEFAULT_FEMALE, true) => "Kore",
            (crate::audio::DEFAULT_MALE, false) => "ash",
            (crate::audio::DEFAULT_FEMALE, false) => "alloy",
            (voice, _) => voice,
        };
        let (format, mime) = if gemini { ("pcm", "audio/pcm") } else { ("mp3", "audio/mpeg") };

        let mut body = Map::new();
        body.insert("speed".into(), 1.0.into());
        body.extend(provider_options.clone());
        let mut core = Map::new();
        core.insert("model".into(), model.into());
        core.insert("input".into(), text.into());
        core.insert("voice".into(), voice.into());
        core.insert("response_format".into(), format.into());
        core.insert("instructions".into(), instructions.map_or(Value::Null, Value::from));
        body.extend(array_filter(core));

        let request = ChatCompletions::client(self, provider, Some(timeout))?.post("audio/speech").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;

        Ok(crate::audio::AudioResponse::new(STANDARD.encode(response.bytes()), Usage::default(), Meta::new(provider.name(), model), Some(mime))
            .with_raw_response(&response))
    }
}

/// PHP's `audioFormat()`: OpenRouter's `input_audio.format` for a mime type.
pub(crate) fn audio_format(mime: &str) -> Result<&'static str, Error> {
    Ok(match mime {
        "audio/webm" => "webm",
        "audio/ogg" | "audio/ogg; codecs=opus" => "ogg",
        "audio/wav" | "audio/x-wav" => "wav",
        "audio/mp4" | "audio/m4a" | "audio/x-m4a" => "m4a",
        "audio/flac" | "audio/x-flac" => "flac",
        "audio/aac" => "aac",
        "audio/aiff" | "audio/x-aiff" => "aiff",
        "audio/mpeg" | "audio/mp3" => "mp3",
        _ => {
            return Err(Error::invalid(format!(
                "Unsupported audio MIME type [{mime}] for OpenRouter. Supported types: audio/wav, audio/mp3, audio/mpeg, audio/flac, audio/m4a, audio/mp4, audio/ogg, audio/webm, audio/aac, audio/aiff."
            )));
        }
    })
}

#[async_trait::async_trait]
impl crate::transcription::TranscriptionGateway for OpenRouterGateway {
    /// PHP's `OpenRouterGateway::generateTranscription()`: base64 audio in a JSON body.
    async fn generate_transcription(
        &self,
        provider: &Provider,
        model: &str,
        audio: &File,
        language: Option<&str>,
        diarize: bool,
        timeout: u64,
        provider_options: &Map<String, Value>,
    ) -> Result<crate::transcription::TranscriptionResponse, Error> {
        use crate::transcription::{TranscriptionResponse, TranscriptionUsage};

        if diarize {
            return Err(Error::Logic(
                "OpenRouter does not support diarized transcription. Use the ElevenLabs, Mistral, or Gemini provider for diarization.".into(),
            ));
        }

        let mut mime = audio.resolve_mime_type().await.unwrap_or_default();
        let mut content = audio.content().await?;
        if mime == "audio/pcm" {
            content = crate::audio::pcm_to_wav(&content, 24000, 1);
            mime = "audio/wav".into();
        }
        let format = audio_format(&mime)?;

        let mut body = provider_options.clone();
        let mut core = Map::new();
        core.insert("model".into(), model.into());
        core.insert("input_audio".into(), json!({"data": STANDARD.encode(&content), "format": format}));
        core.insert("language".into(), language.map_or(Value::Null, Value::from));
        body.extend(array_filter(core));

        let request = ChatCompletions::client(self, provider, Some(timeout))?.post("audio/transcriptions").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().unwrap_or_default();

        let usage = TranscriptionUsage {
            input_tokens: data.pointer("/usage/input_tokens").and_then(Value::as_u64).unwrap_or(0),
            output_tokens: data.pointer("/usage/output_tokens").and_then(Value::as_u64).unwrap_or(0),
            audio_seconds: data.pointer("/usage/seconds").and_then(Value::as_f64),
            ..Default::default()
        };
        Ok(TranscriptionResponse::new(string(data.get("text")), Vec::new(), usage, Meta::new(provider.name(), model)).with_raw_response(&response))
    }
}

#[async_trait::async_trait]
impl crate::embeddings::EmbeddingGateway for OpenRouterGateway {
    /// PHP's `OpenRouterGateway::generateEmbeddings()`.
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

        let request = ChatCompletions::client(self, provider, Some(timeout))?.post("embeddings").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().unwrap_or_default();

        validate_response(self, &data)?;

        let embeddings = data
            .get("data")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|item| item.get("embedding").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_f64).collect())
            .collect();
        Ok(crate::embeddings::EmbeddingsResponse::new(
            embeddings,
            Usage { input_tokens: data.pointer("/usage/prompt_tokens").and_then(Value::as_u64).unwrap_or(0), output_tokens: 0 },
            Meta::new(provider.name(), model),
        )
        .with_raw_response(&response))
    }
}

#[async_trait::async_trait]
impl crate::reranking::RerankingGateway for OpenRouterGateway {
    /// PHP's `OpenRouterGateway::rerank()`.
    async fn rerank(
        &self,
        provider: &Provider,
        model: &str,
        documents: &[String],
        query: &str,
        limit: Option<usize>,
        timeout: u64,
        provider_options: &Map<String, Value>,
    ) -> Result<crate::reranking::RerankingResponse, Error> {
        let body = crate::reranking::rerank_body(model, query, documents, "top_n", limit, provider_options);
        let request = ChatCompletions::client(self, provider, Some(timeout))?.post("rerank").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().unwrap_or_default();

        validate_response(self, &data)?;

        Ok(crate::reranking::RerankingResponse::new(
            crate::reranking::ranked_documents(data.get("results"), documents),
            crate::reranking::RerankingUsage {
                input_tokens: data.pointer("/usage/total_tokens").and_then(Value::as_u64).unwrap_or(0),
                search_units: data.pointer("/usage/search_units").and_then(Value::as_f64),
            },
            Meta::new(provider.name(), model),
        )
        .with_raw_response(&response))
    }
}

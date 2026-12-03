//! The Groq gateway (PHP's `Laravel\Ai\Gateway\Groq\GroqGateway`): Chat Completions with
//! Groq's built-in tools, plus Whisper transcription.

use std::sync::Arc;

use laravel::http::client::PendingRequest;
use laravel::stream::BoxStream;
use serde_json::{Map, Value, json};

use crate::gateway::http::{FailoverErrors, create_client};
use crate::gateway::openai_compatible::chat::{
    self, ChatCompletions, choice, extract_finish_reason, insert_sampling, insert_tools, message, model, parse_tool_calls, string,
};
use crate::gateway::openai_compatible::chat_stream::StreamStyle;
use crate::gateway::{StepRequest, StepResponse, TextGateway, decode_structured_output};
use crate::lab::Lab;
use crate::provider_tools::ProviderTool;
use crate::providers::Provider;
use crate::responses::data::Meta;
use crate::streaming::StepItem;
use crate::Error;

/// Talks to the Groq Chat Completions and audio APIs.
#[derive(Debug, Clone, Default)]
pub struct GroqGateway;

impl GroqGateway {
    pub fn new() -> Self {
        Self
    }

    fn http(provider: &Provider, timeout: Option<u64>) -> PendingRequest {
        let url = provider.config().get("url").and_then(Value::as_str).unwrap_or("https://api.groq.com/openai/v1");
        create_client(
            url.trim_end_matches('/'),
            &[("Authorization", format!("Bearer {}", provider.key().unwrap_or_default()))],
            provider.config().get("headers").and_then(Value::as_object),
            Some(timeout.unwrap_or(60)),
        )
    }
}

impl FailoverErrors for GroqGateway {
    /// The status codes Groq documents as transient: 498 is "flex tier capacity exceeded".
    fn overloaded_status_codes(&self) -> &[u16] {
        &[498, 502, 503]
    }
}

#[async_trait::async_trait]
impl ChatCompletions for GroqGateway {
    fn label(&self) -> &'static str {
        "Groq"
    }

    fn client(&self, provider: &Provider, timeout: Option<u64>) -> Result<PendingRequest, Error> {
        Ok(Self::http(provider, timeout))
    }

    /// Groq rejects a JSON schema response format alongside tools, so the schema then goes in
    /// the instructions instead.
    async fn build_step_body(&self, request: &StepRequest) -> Result<Map<String, Value>, Error> {
        let provider = &request.provider;
        let options = request.options.as_ref();
        let schema = request.schema.as_ref().filter(|s| !s.is_empty());

        let mut body = Map::new();
        body.insert("model".into(), request.model.clone().into());
        insert_tools(self, request, &mut body)?;
        let inline_schema = schema.filter(|_| body.contains_key("tools"));

        let instructions = match inline_schema {
            Some(schema) => chat::compose_instructions(request.instructions.as_deref(), Some(schema)),
            None => request.instructions.clone(),
        };
        body.insert("messages".into(), Value::Array(chat::map_messages(self, &request.messages, instructions.as_deref(), provider).await?));

        if let (Some(schema), None) = (schema, inline_schema) {
            let strict = options.and_then(|o| o.agent.as_ref()).is_some_and(|a| a.strict());
            body.insert("response_format".into(), chat::json_schema_response_format(schema, strict));
        }
        if let Some(max_tokens) = options.and_then(|o| o.max_tokens) {
            body.insert("max_completion_tokens".into(), max_tokens.into());
        }
        insert_sampling(request, &mut body);
        body.extend(options.and_then(|o| o.provider_options(provider.driver())).unwrap_or_default());
        Ok(body)
    }

    /// Code execution runs in Groq's code interpreter, and web search in its browser search.
    fn map_provider_tool(&self, tool: ProviderTool<'_>, _provider: &Provider) -> Result<Value, Error> {
        let kind = match tool {
            ProviderTool::CodeExecution(_) => "code_interpreter",
            ProviderTool::WebSearch(_) => "browser_search",
            _ => return Err(Error::Runtime(format!("Groq does not support [{}] provider tools.", tool.name()))),
        };
        let mut definition = Map::new();
        definition.insert("type".into(), kind.into());
        definition.extend(tool.provider_options(Lab::Groq.as_str()));
        Ok(Value::Object(definition))
    }

    fn validate_text_response(&self, data: &Value) -> Result<(), Error> {
        chat::validate_response(data, "Groq", "Unknown Groq error.")
    }

    fn parse_text_response(&self, data: &Value, provider: &Provider, structured: bool) -> StepResponse {
        let message = message(data);
        let text = string(message.get("content"));

        StepResponse {
            structured: structured.then(|| decode_structured_output(Some(&text))),
            reasoning: string(message.get("reasoning")),
            ..StepResponse::new(
                text,
                parse_tool_calls(message),
                extract_finish_reason(choice(data)),
                self.extract_usage(data),
                Meta::new(provider.name(), model(data)),
            )
        }
    }

    fn stream_style(&self) -> StreamStyle {
        StreamStyle {
            reasoning_fields: &["reasoning"],
            end_reasoning_first: false,
            tool_call_finish_reasons: &["tool_calls"],
            tool_calls_finish: false,
            replay_reasoning: None,
            executed_tools: true,
        }
    }
}

#[async_trait::async_trait]
impl TextGateway for GroqGateway {
    async fn generate_text_step(&self, request: StepRequest) -> Result<StepResponse, Error> {
        chat::generate_text_step(self, request).await
    }

    fn generate_stream_step(self: Arc<Self>, invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
        chat::stream_step(self, invocation_id, request)
    }
}

#[async_trait::async_trait]
impl crate::transcription::TranscriptionGateway for GroqGateway {
    /// PHP's `GroqGateway::generateTranscription()`: Whisper, asking for verbose JSON so the
    /// audio duration comes back.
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

        if diarize {
            return Err(Error::Logic(
                "Groq does not support diarized transcription. Use the ElevenLabs, Mistral, or Gemini provider for diarization.".into(),
            ));
        }

        let response_format = provider_options.get("response_format").filter(|f| !f.is_null()).cloned().unwrap_or_else(|| json!("verbose_json"));
        let mut core = Map::new();
        core.insert("model".into(), model.into());
        core.insert("language".into(), language.map_or(Value::Null, Value::from));
        core.insert("response_format".into(), response_format);
        let fields = chat::form_fields(provider_options, &chat::array_filter(core));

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

        Ok(TranscriptionResponse::new(
            string(data.get("text")),
            segments,
            TranscriptionUsage { audio_seconds: data.get("duration").and_then(Value::as_f64), ..Default::default() },
            Meta::new(provider.name(), model),
        )
        .with_raw_response(&response))
    }
}

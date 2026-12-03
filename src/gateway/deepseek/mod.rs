//! The DeepSeek gateway (PHP's `Laravel\Ai\Gateway\DeepSeek\DeepSeekGateway`): Chat
//! Completions with DeepSeek's reasoning, usage and structured output conventions.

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
use crate::messages::AssistantMessage;
use crate::providers::Provider;
use crate::responses::data::{Meta, TextUsage};
use crate::streaming::StepItem;
use crate::Error;

/// Talks to the DeepSeek Chat Completions API.
#[derive(Debug, Clone, Default)]
pub struct DeepSeekGateway;

impl DeepSeekGateway {
    pub fn new() -> Self {
        Self
    }
}

impl FailoverErrors for DeepSeekGateway {}

#[async_trait::async_trait]
impl ChatCompletions for DeepSeekGateway {
    fn label(&self) -> &'static str {
        "DeepSeek"
    }

    fn client(&self, provider: &Provider, timeout: Option<u64>) -> Result<PendingRequest, Error> {
        let url = provider.config().get("url").and_then(Value::as_str).unwrap_or("https://api.deepseek.com/v1");
        Ok(create_client(
            url.trim_end_matches('/'),
            &[("Authorization", format!("Bearer {}", provider.key().unwrap_or_default()))],
            provider.config().get("headers").and_then(Value::as_object),
            Some(timeout.unwrap_or(60)),
        ))
    }

    /// DeepSeek describes the schema in the instructions and asks for a JSON object.
    async fn build_step_body(&self, request: &StepRequest) -> Result<Map<String, Value>, Error> {
        let provider = &request.provider;
        let options = request.options.as_ref();
        let schema = request.schema.as_ref().filter(|s| !s.is_empty());
        let instructions = chat::compose_instructions(request.instructions.as_deref(), schema);

        let mut body = Map::new();
        body.insert("model".into(), request.model.clone().into());
        body.insert("messages".into(), Value::Array(chat::map_messages(self, &request.messages, instructions.as_deref(), provider).await?));
        insert_tools(self, request, &mut body)?;
        if schema.is_some() {
            body.insert("response_format".into(), json!({"type": "json_object"}));
        }
        if let Some(max_tokens) = options.and_then(|o| o.max_tokens) {
            body.insert("max_completion_tokens".into(), max_tokens.into());
        }
        insert_sampling(request, &mut body);
        body.extend(options.and_then(|o| o.provider_options(provider.driver())).unwrap_or_default());
        Ok(body)
    }

    /// DeepSeek's thinking mode requires the reasoning of a tool call turn, even when empty.
    fn map_reasoning_replay(&self, message: &AssistantMessage) -> Map<String, Value> {
        let replay = chat::reasoning_replay(message);
        if !replay.is_empty() {
            return replay;
        }
        let mut replay = Map::new();
        replay.insert("reasoning_content".into(), "".into());
        replay
    }

    fn validate_text_response(&self, data: &Value) -> Result<(), Error> {
        chat::validate_response(data, "DeepSeek", "Unknown DeepSeek error.")
    }

    fn parse_text_response(&self, data: &Value, provider: &Provider, structured: bool) -> StepResponse {
        let message = message(data);
        let text = string(message.get("content"));
        let reasoning = string(message.get("reasoning_content"));

        StepResponse {
            structured: structured.then(|| decode_structured_output(Some(&text))),
            replay_blocks: if reasoning.trim().is_empty() {
                Vec::new()
            } else {
                vec![json!({"type": "reasoning", "reasoning_content": reasoning})]
            },
            reasoning,
            ..StepResponse::new(
                text,
                parse_tool_calls(message),
                extract_finish_reason(choice(data)),
                self.extract_usage(data),
                Meta::new(provider.name(), model(data)),
            )
        }
    }

    fn extract_usage(&self, data: &Value) -> TextUsage {
        let usage = data.get("usage").cloned().unwrap_or_default();
        TextUsage {
            input_tokens: usage.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0),
            output_tokens: usage.get("completion_tokens").and_then(Value::as_u64).unwrap_or(0),
            cache_read_input_tokens: usage.get("prompt_cache_hit_tokens").and_then(Value::as_u64),
            cache_write_input_tokens: None,
            reasoning_tokens: usage.pointer("/completion_tokens_details/reasoning_tokens").and_then(Value::as_u64),
        }
    }

    fn stream_style(&self) -> StreamStyle {
        StreamStyle {
            reasoning_fields: &["reasoning_content"],
            end_reasoning_first: true,
            tool_call_finish_reasons: &["tool_calls"],
            tool_calls_finish: false,
            replay_reasoning: Some(true),
            executed_tools: false,
        }
    }
}

#[async_trait::async_trait]
impl TextGateway for DeepSeekGateway {
    async fn generate_text_step(&self, request: StepRequest) -> Result<StepResponse, Error> {
        chat::generate_text_step(self, request).await
    }

    fn generate_stream_step(self: Arc<Self>, invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
        chat::stream_step(self, invocation_id, request)
    }
}

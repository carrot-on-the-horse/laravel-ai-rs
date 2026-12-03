//! Chat Completions requests and responses for Mistral (PHP's `MapsChatCompletionMessages`,
//! `MapsChatCompletionTools`, and Mistral's `BuildsTextRequests` and `ParsesTextResponses`).

use std::sync::Arc;

use serde_json::{Map, Value, json};

use super::attachments::map_attachment;
use crate::gateway::text_loop::join_reasoning;
use crate::gateway::{StepRequest, StepResponse, decode_structured_output};
use crate::messages::{AssistantMessage, Message};
use crate::object_schema::ObjectSchema;
use crate::providers::Provider;
use crate::responses::data::{FinishReason, Meta, TextUsage, ToolCall};
use crate::tool::Tool;
use crate::tool_choice::ToolChoice;
use crate::Error;

/// PHP's `buildTextRequestBody()`.
pub(super) async fn build_body(request: &StepRequest) -> Result<Map<String, Value>, Error> {
    let mut body = Map::new();
    body.insert("model".into(), request.model.clone().into());
    body.insert("messages".into(), Value::Array(map_messages(&request.messages, request.instructions.as_deref()).await?));
    apply_text_options(body, request)
}

fn apply_text_options(mut body: Map<String, Value>, request: &StepRequest) -> Result<Map<String, Value>, Error> {
    let provider = &request.provider;
    let options = request.options.as_ref();

    if !request.tools.is_empty() {
        let tools = map_tools(&request.tools)?;
        if !tools.is_empty() {
            let choice = options.and_then(|o| o.tool_choice.as_ref()).map_or_else(|| "auto".into(), map_tool_choice);
            body.insert("tool_choice".into(), choice);
            body.insert("tools".into(), Value::Array(tools));
        }
    }

    if let Some(schema) = request.schema.as_ref().filter(|s| !s.is_empty()) {
        let strict = options.and_then(|o| o.agent.as_ref()).is_some_and(|a| a.strict());
        let schema = ObjectSchema::new(schema.iter().cloned()).strict(strict);
        let mut definition = schema.to_schema();
        if let Some(map) = definition.as_object_mut() {
            map.shift_remove("name");
        }
        body.insert(
            "response_format".into(),
            json!({"type": "json_schema", "json_schema": {"name": schema.name(), "schema": definition, "strict": strict}}),
        );
    }

    if let Some(max_tokens) = options.and_then(|o| o.max_tokens) {
        body.insert("max_tokens".into(), max_tokens.into());
    }
    if let Some(temperature) = options.and_then(|o| o.temperature) {
        body.insert("temperature".into(), temperature.into());
    }
    if let Some(top_p) = options.and_then(|o| o.top_p) {
        body.insert("top_p".into(), top_p.into());
    }
    if let Some(provider_options) = options.and_then(|o| o.provider_options(provider.driver())) {
        body.extend(provider_options);
    }
    Ok(body)
}

/// PHP's `mapMessagesToChat()`.
async fn map_messages(messages: &[Message], instructions: Option<&str>) -> Result<Vec<Value>, Error> {
    let mut chat = Vec::new();
    if let Some(instructions) = instructions.filter(|i| !i.trim().is_empty()) {
        chat.push(json!({"role": "system", "content": instructions}));
    }
    for message in messages {
        match message {
            Message::User(message) if message.attachments.is_empty() => chat.push(json!({"role": "user", "content": message.content})),
            Message::User(message) => {
                let mut content = vec![json!({"type": "text", "text": message.content})];
                for attachment in &message.attachments {
                    content.push(map_attachment(attachment).await?);
                }
                chat.push(json!({"role": "user", "content": content}));
            }
            Message::Assistant(message) => chat.push(map_assistant_message(message)),
            Message::ToolResult(message) => {
                for result in &message.tool_results {
                    chat.push(json!({
                        "role": "tool",
                        "tool_call_id": result.result_id.clone().unwrap_or_else(|| result.id.clone()),
                        "content": result.text(),
                    }));
                }
            }
        }
    }
    Ok(chat)
}

fn map_assistant_message(message: &AssistantMessage) -> Value {
    let mut mapped = Map::new();
    mapped.insert("role".into(), "assistant".into());
    if !message.content.trim().is_empty() {
        mapped.insert("content".into(), message.content.clone().into());
    }
    if !message.tool_calls.is_empty() {
        let calls: Vec<Value> = message
            .tool_calls
            .iter()
            .map(|call| {
                json!({
                    "id": call.result_id.clone().unwrap_or_else(|| call.id.clone()),
                    "type": "function",
                    "function": {"name": call.name, "arguments": Value::Object(call.arguments.clone()).to_string()},
                })
            })
            .collect();
        mapped.insert("tool_calls".into(), Value::Array(calls));
        // PHP's `mapReasoningReplay()`: a reasoning replay block's fields ride on the message.
        if let Some(Value::Object(block)) = message.replay_blocks.iter().find(|b| b.get("type").and_then(Value::as_str) == Some("reasoning")) {
            mapped.extend(block.iter().filter(|(key, _)| *key != "type").map(|(k, v)| (k.clone(), v.clone())));
        }
    }
    Value::Object(mapped)
}

/// PHP's `mapTools()`: function tools only; Mistral has no provider tools.
fn map_tools(tools: &[Arc<dyn Tool>]) -> Result<Vec<Value>, Error> {
    tools
        .iter()
        .map(|tool| match tool.provider_tool() {
            Some(provider_tool) => Err(Error::Runtime(format!("Mistral does not support [{}] provider tools.", provider_tool.name()))),
            None => Ok(map_tool(tool.as_ref())),
        })
        .collect()
}

fn map_tool(tool: &dyn Tool) -> Value {
    let schema = tool.schema();
    let schema = if schema.is_empty() { Value::Object(Map::new()) } else { ObjectSchema::new(schema).to_schema() };
    let mut function = json!({
        "name": tool.name(),
        "description": tool.description(),
        "parameters": {
            "type": "object",
            "properties": schema.get("properties").cloned().unwrap_or_else(|| json!({})),
            "required": schema.get("required").cloned().unwrap_or_else(|| json!([])),
            "additionalProperties": false,
        },
    });
    if tool.strict() {
        function["strict"] = true.into();
    }
    json!({"type": "function", "function": function})
}

fn map_tool_choice(choice: &ToolChoice) -> Value {
    match choice.tool_name.as_deref() {
        Some(name) if choice.mode == ToolChoice::TOOL => json!({"type": "function", "function": {"name": name}}),
        _ => choice.mode.clone().into(),
    }
}

/// PHP's `validateTextResponse()`.
pub(super) fn validate_text_response(data: &Value) -> Result<(), Error> {
    let empty = data.as_object().is_none_or(Map::is_empty);
    if empty || data.get("error").is_some_and(|e| !e.is_null()) || data.get("object").and_then(Value::as_str) == Some("error") {
        return Err(Error::Ai(format!(
            "Mistral Error: [{}] {}",
            data.pointer("/error/type").and_then(Value::as_str).unwrap_or("unknown"),
            data.pointer("/error/message").and_then(Value::as_str).unwrap_or("Unknown Mistral error."),
        )));
    }
    Ok(())
}

/// PHP's `parseTextResponse()`.
pub(super) fn parse_text_response(data: &Value, provider: &Provider, structured: bool) -> StepResponse {
    let choice = data.pointer("/choices/0").cloned().unwrap_or_default();
    let message = choice.get("message").cloned().unwrap_or_default();
    let content = message.get("content").cloned().unwrap_or_default();
    let text = content_text(&content);

    let tool_calls = message
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|call| {
            let id = call.get("id").and_then(Value::as_str).unwrap_or_default();
            let arguments = call.pointer("/function/arguments").and_then(Value::as_str).unwrap_or("{}");
            let mut tool_call = ToolCall::new(id, call.pointer("/function/name").and_then(Value::as_str).unwrap_or_default(), decode_arguments(arguments));
            tool_call.result_id = call.get("id").and_then(Value::as_str).map(str::to_string);
            tool_call
        })
        .collect();

    StepResponse {
        structured: structured.then(|| decode_structured_output(Some(&text))),
        reasoning: thinking(&content, true),
        ..StepResponse::new(
            text,
            tool_calls,
            finish_reason(choice.get("finish_reason").and_then(Value::as_str).unwrap_or_default()),
            extract_usage(data),
            Meta::new(provider.name(), data.get("model").and_then(Value::as_str).unwrap_or_default()),
        )
    }
}

/// Tool call arguments decoded to an object, or empty when they are not one.
pub(super) fn decode_arguments(arguments: &str) -> Map<String, Value> {
    serde_json::from_str::<Value>(if arguments.is_empty() { "{}" } else { arguments }).ok().and_then(|v| v.as_object().cloned()).unwrap_or_default()
}

/// PHP's `extractContentText()`: a string, or the text of each chunk joined.
pub(super) fn content_text(content: &Value) -> String {
    match content {
        Value::Array(chunks) => chunks
            .iter()
            .map(|chunk| match chunk {
                Value::Object(map) => map.get("text").map(scalar_text).unwrap_or_default(),
                other => scalar_text(other),
            })
            .collect(),
        other => scalar_text(other),
    }
}

fn scalar_text(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::String(text) => text.clone(),
        Value::Bool(flag) => if *flag { "1".into() } else { String::new() },
        other => other.to_string(),
    }
}

/// The text of each thinking chunk: joined into reasoning blocks for a whole response
/// (PHP's `extractReasoning()`), or concatenated for a stream delta (`extractStreamedThinking()`).
pub(super) fn thinking(content: &Value, as_blocks: bool) -> String {
    let Value::Array(chunks) = content else { return String::new() };
    let texts: Vec<String> = chunks
        .iter()
        .filter(|chunk| chunk.get("type").and_then(Value::as_str) == Some("thinking"))
        .map(|chunk| content_text(chunk.get("thinking").unwrap_or(&Value::Array(Vec::new()))))
        .collect();
    if as_blocks { join_reasoning(texts.iter().map(String::as_str)) } else { texts.concat() }
}

/// PHP's `extractUsage()`.
pub(super) fn extract_usage(data: &Value) -> TextUsage {
    let n = |pointer: &str| data.pointer(pointer).and_then(Value::as_u64);
    TextUsage {
        input_tokens: n("/usage/prompt_tokens").unwrap_or(0),
        output_tokens: n("/usage/completion_tokens").unwrap_or(0),
        cache_read_input_tokens: n("/usage/prompt_tokens_details/cached_tokens"),
        ..Default::default()
    }
}

/// PHP's `extractFinishReason()`.
pub(super) fn finish_reason(reason: &str) -> FinishReason {
    match reason {
        "stop" => FinishReason::Stop,
        "tool_calls" => FinishReason::ToolCalls,
        "length" | "model_length" => FinishReason::Length,
        "content_filter" => FinishReason::ContentFilter,
        "error" => FinishReason::Error,
        _ => FinishReason::Unknown,
    }
}

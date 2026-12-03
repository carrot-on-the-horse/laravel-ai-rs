//! Ollama Chat API requests and responses (PHP's Ollama `BuildsTextRequests`, `MapsMessages`,
//! `MapsAttachments`, `MapsTools` and `ParsesTextResponses`).

use std::sync::Arc;

use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::files::{File, FileKind, FileSource};
use crate::gateway::{StepRequest, StepResponse, decode_structured_output};
use crate::messages::Message;
use crate::object_schema::ObjectSchema;
use crate::providers::Provider;
use crate::responses::data::{FinishReason, Meta, TextUsage, ToolCall};
use crate::tool::Tool;
use crate::Error;

/// The client mime types an uploaded file is sent as an image for (PHP's `isImage()`).
const IMAGE_MIME_TYPES: [&str; 4] = ["image/jpeg", "image/png", "image/gif", "image/webp"];

/// Provider options that belong at the body's root rather than inside `options`.
const TOP_LEVEL_KEYS: [&str; 5] = ["format", "keep_alive", "think", "logprobs", "top_logprobs"];

/// PHP's `buildTextRequestBody()`.
pub(super) async fn build_body(request: &StepRequest, stream: bool) -> Result<Map<String, Value>, Error> {
    let schema = request.schema.as_ref().filter(|s| !s.is_empty());
    let instructions = compose_instructions(request.instructions.as_deref(), schema.map(|s| ObjectSchema::new(s.iter().cloned()).to_schema()));

    let mut body = Map::new();
    body.insert("model".into(), request.model.clone().into());
    body.insert("messages".into(), Value::Array(map_messages(&request.messages, instructions.as_deref()).await?));
    body.insert("stream".into(), stream.into());

    if !request.tools.is_empty() {
        let tools = map_tools(&request.tools)?;
        if !tools.is_empty() {
            body.insert("tools".into(), Value::Array(tools));
        }
    }

    if let Some(schema) = schema {
        body.insert("format".into(), ObjectSchema::new(schema.iter().cloned()).to_schema());
    }

    let options = request.options.as_ref();
    let mut ollama_options = Map::new();
    if let Some(temperature) = options.and_then(|o| o.temperature) {
        ollama_options.insert("temperature".into(), temperature.into());
    }
    if let Some(top_p) = options.and_then(|o| o.top_p) {
        ollama_options.insert("top_p".into(), top_p.into());
    }
    if let Some(max_tokens) = options.and_then(|o| o.max_tokens) {
        ollama_options.insert("num_predict".into(), max_tokens.into());
    }

    let mut provider_options = options.and_then(|o| o.provider_options(request.provider.driver())).unwrap_or_default();
    for key in TOP_LEVEL_KEYS {
        if let Some(value) = provider_options.shift_remove(key) {
            // A schema-driven format already on the body wins.
            body.entry(key).or_insert(value);
        }
    }
    ollama_options.extend(provider_options);
    if !ollama_options.is_empty() {
        body.insert("options".into(), Value::Object(ollama_options));
    }

    Ok(body)
}

/// PHP's `ComposesSchemaInstructions::composeInstructions()`.
fn compose_instructions(instructions: Option<&str>, schema: Option<Value>) -> Option<String> {
    let Some(schema) = schema else { return instructions.map(str::to_string) };
    let schema_instruction = format!(
        "You MUST respond EXCLUSIVELY with a JSON object that strictly adheres to the following schema. Do NOT explain or add other content. Validate your response against this schema:\n{}",
        pretty_json(&schema),
    );
    match instructions.filter(|i| !i.trim().is_empty()) {
        Some(instructions) => Some(format!("{instructions}\n\n{schema_instruction}")),
        None => Some(schema_instruction),
    }
}

/// JSON with PHP's `JSON_PRETTY_PRINT` four-space indentation.
fn pretty_json(value: &Value) -> String {
    let mut out = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut out, serde_json::ser::PrettyFormatter::with_indent(b"    "));
    value.serialize(&mut serializer).expect("a JSON value serializes");
    String::from_utf8(out).unwrap_or_default()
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
                let mut images = Vec::new();
                for attachment in &message.attachments {
                    images.push(Value::String(map_attachment(attachment).await?));
                }
                chat.push(json!({"role": "user", "content": message.content, "images": images}));
            }
            Message::Assistant(message) => {
                let mut mapped = json!({"role": "assistant", "content": message.content});
                if !message.tool_calls.is_empty() {
                    // Message history tool calls carry only the `function` object, with no `type`.
                    let calls: Vec<Value> = message
                        .tool_calls
                        .iter()
                        .map(|call| json!({"function": {"name": call.name, "arguments": Value::Object(call.arguments.clone())}}))
                        .collect();
                    mapped["tool_calls"] = Value::Array(calls);
                }
                chat.push(mapped);
            }
            Message::ToolResult(message) => {
                for result in &message.tool_results {
                    chat.push(json!({"role": "tool", "tool_name": result.name, "content": result.text()}));
                }
            }
        }
    }
    Ok(chat)
}

/// PHP's `mapAttachments()`: each image as a bare base64 string.
async fn map_attachment(file: &File) -> Result<String, Error> {
    if let FileSource::Local { upload: Some(upload), .. } = &file.source {
        if IMAGE_MIME_TYPES.contains(&upload.client_content_type().unwrap_or_default()) {
            return file.base64().await;
        }
        return Err(document_error());
    }
    match (file.kind, &file.source) {
        (FileKind::Image, FileSource::Base64(data)) => Ok(data.clone()),
        (FileKind::Image, FileSource::Local { .. } | FileSource::Stored { .. }) => file.base64().await,
        (FileKind::Image, FileSource::Remote(_)) => {
            Err(Error::invalid("Ollama does not support remote image URLs. Use a local or base64 image instead."))
        }
        _ => Err(document_error()),
    }
}

fn document_error() -> Error {
    Error::invalid("Ollama does not support document attachments. Only image attachments are supported.")
}

/// PHP's `mapTools()`: function tools only; Ollama has no provider tools.
fn map_tools(tools: &[Arc<dyn Tool>]) -> Result<Vec<Value>, Error> {
    tools
        .iter()
        .map(|tool| match tool.provider_tool() {
            Some(provider_tool) => Err(Error::Runtime(format!("Ollama does not support [{}] provider tools.", provider_tool.name()))),
            None => Ok(map_tool(tool.as_ref())),
        })
        .collect()
}

fn map_tool(tool: &dyn Tool) -> Value {
    let schema = tool.schema();
    let schema = if schema.is_empty() { Value::Object(Map::new()) } else { ObjectSchema::new(schema).to_schema() };
    json!({
        "type": "function",
        "function": {
            "name": tool.name(),
            "description": tool.description(),
            "parameters": {
                "type": "object",
                "properties": schema.get("properties").cloned().unwrap_or_else(|| json!({})),
                "required": schema.get("required").cloned().unwrap_or_else(|| json!([])),
            },
        },
    })
}

/// PHP's `parseTextResponse()`.
pub(super) fn parse_text_response(data: &Value, provider: &Provider, structured: bool) -> StepResponse {
    let message = data.get("message").cloned().unwrap_or_default();
    let text = message.get("content").and_then(Value::as_str).unwrap_or_default().to_string();
    let tool_calls: Vec<ToolCall> = message.get("tool_calls").and_then(Value::as_array).into_iter().flatten().map(map_tool_call).collect();
    let finish_reason = if tool_calls.is_empty() { finish_reason(data) } else { FinishReason::ToolCalls };

    StepResponse {
        structured: structured.then(|| decode_structured_output(Some(&text))),
        reasoning: message.get("thinking").and_then(Value::as_str).unwrap_or_default().to_string(),
        ..StepResponse::new(
            text,
            tool_calls,
            finish_reason,
            extract_usage(data),
            Meta::new(provider.name(), data.get("model").and_then(Value::as_str).unwrap_or_default()),
        )
    }
}

/// PHP's `mapToolCall()`: a call without an id gets a generated one, and no result id.
pub(super) fn map_tool_call(call: &Value) -> ToolCall {
    let result_id = call.get("id").and_then(Value::as_str).map(str::to_string);
    let arguments = match call.pointer("/function/arguments") {
        Some(Value::Object(arguments)) => arguments.clone(),
        Some(Value::String(arguments)) => serde_json::from_str::<Value>(arguments).ok().and_then(|v| v.as_object().cloned()).unwrap_or_default(),
        _ => Map::new(),
    };
    let mut tool_call = ToolCall::new(
        result_id.clone().unwrap_or_else(crate::support::uuid),
        call.pointer("/function/name").and_then(Value::as_str).unwrap_or_default(),
        arguments,
    );
    tool_call.result_id = result_id;
    tool_call
}

/// PHP's `extractUsage()`.
pub(super) fn extract_usage(data: &Value) -> TextUsage {
    let n = |key: &str| data.get(key).and_then(Value::as_u64);
    TextUsage {
        input_tokens: n("prompt_eval_count").unwrap_or(0),
        output_tokens: n("eval_count").unwrap_or(0),
        cache_read_input_tokens: n("prompt_eval_cached_count"),
        ..Default::default()
    }
}

/// PHP's `extractFinishReason()`.
pub(super) fn finish_reason(data: &Value) -> FinishReason {
    match data.get("done_reason").and_then(Value::as_str).unwrap_or_default() {
        "stop" => FinishReason::Stop,
        "tool_calls" => FinishReason::ToolCalls,
        "length" => FinishReason::Length,
        _ => FinishReason::Unknown,
    }
}

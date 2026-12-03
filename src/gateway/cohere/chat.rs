//! Cohere Chat API v2 requests and responses (PHP's Cohere `BuildsTextRequests` and
//! `ParsesTextResponses`, with the OpenAI-compatible `MapsChatCompletionMessages`,
//! `MapsChatCompletionTools` and `MapsAttachments` it shares).

use std::sync::Arc;

use serde::Serialize;
use serde_json::{Map, Value, json};

use crate::files::{File, FileKind, FileSource};
use crate::gateway::text_loop::join_reasoning;
use crate::gateway::{StepRequest, StepResponse, decode_structured_output};
use crate::messages::{AssistantMessage, Message};
use crate::object_schema::ObjectSchema;
use crate::providers::Provider;
use crate::responses::data::{FinishReason, Meta, TextUsage, ToolCall};
use crate::tool::Tool;
use crate::tool_choice::ToolChoice;
use crate::Error;

/// The client mime types an uploaded file is sent as an image for (PHP's `isImage()`).
const IMAGE_MIME_TYPES: [&str; 4] = ["image/jpeg", "image/png", "image/gif", "image/webp"];

/// PHP's `buildTextRequestBody()`.
pub(super) async fn build_body(request: &StepRequest) -> Result<Map<String, Value>, Error> {
    let options = request.options.as_ref();
    let mut body = Map::new();
    body.insert("model".into(), request.model.clone().into());

    if !request.tools.is_empty() {
        let mut tools = map_tools(&request.tools)?;
        if !tools.is_empty() {
            let choice = options.and_then(|o| o.tool_choice.as_ref());

            // Cohere cannot force a specific tool, so a named tool choice only offers that tool and requires a call.
            if let Some(choice) = choice.filter(|c| c.mode == ToolChoice::TOOL) {
                let name = choice.tool_name.clone().unwrap_or_default();
                tools.retain(|tool| tool.pointer("/function/name").and_then(Value::as_str) == Some(name.as_str()));
                if tools.is_empty() {
                    return Err(Error::invalid(format!("Tool choice [{name}] does not match any of the available tools.")));
                }
            }

            body.insert("tools".into(), Value::Array(tools));

            if let Some(mapped) = choice.and_then(map_tool_choice) {
                body.insert("tool_choice".into(), mapped.into());
            }
        }
    }

    let schema = request.schema.as_ref().filter(|s| !s.is_empty());
    let inline_schema = body.contains_key("tools") && schema.is_some();

    let instructions = match schema {
        Some(schema) if inline_schema => compose_instructions(request.instructions.as_deref(), &ObjectSchema::new(schema.iter().cloned()).to_schema()),
        _ => request.instructions.clone(),
    };
    body.insert("messages".into(), Value::Array(map_messages(&request.messages, instructions.as_deref()).await?));

    if let Some(schema) = schema.filter(|_| !inline_schema) {
        let mut definition = ObjectSchema::new(schema.iter().cloned()).to_schema();
        if let Some(map) = definition.as_object_mut() {
            map.shift_remove("name");
        }
        body.insert("response_format".into(), json!({"type": "json_object", "json_schema": definition}));
    }

    if let Some(max_tokens) = options.and_then(|o| o.max_tokens) {
        body.insert("max_tokens".into(), max_tokens.into());
    }
    if let Some(temperature) = options.and_then(|o| o.temperature) {
        body.insert("temperature".into(), temperature.into());
    }
    if let Some(top_p) = options.and_then(|o| o.top_p) {
        body.insert("p".into(), top_p.into());
    }
    if let Some(provider_options) = options.and_then(|o| o.provider_options(request.provider.driver())) {
        body.extend(provider_options);
    }
    Ok(body)
}

/// PHP's `mapCohereToolChoice()`.
fn map_tool_choice(choice: &ToolChoice) -> Option<&'static str> {
    match choice.mode.as_str() {
        ToolChoice::NONE => Some("NONE"),
        ToolChoice::REQUIRED | ToolChoice::TOOL => Some("REQUIRED"),
        _ => None,
    }
}

/// PHP's `ComposesSchemaInstructions::composeInstructions()`.
fn compose_instructions(instructions: Option<&str>, schema: &Value) -> Option<String> {
    let mut out = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut out, serde_json::ser::PrettyFormatter::with_indent(b"    "));
    schema.serialize(&mut serializer).expect("a JSON value serializes");
    let schema_instruction = format!(
        "You MUST respond EXCLUSIVELY with a JSON object that strictly adheres to the following schema. Do NOT explain or add other content. Validate your response against this schema:\n{}",
        String::from_utf8(out).unwrap_or_default(),
    );
    match instructions.filter(|i| !i.trim().is_empty()) {
        Some(instructions) => Some(format!("{instructions}\n\n{schema_instruction}")),
        None => Some(schema_instruction),
    }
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

/// PHP's OpenAI-compatible `mapAttachments()`: images only, as `image_url` parts.
async fn map_attachment(file: &File) -> Result<Value, Error> {
    let image = |url: String| json!({"type": "image_url", "image_url": {"url": url}});

    if let FileSource::Local { upload: Some(upload), .. } = &file.source {
        let mime = upload.client_content_type().unwrap_or_default().to_string();
        if IMAGE_MIME_TYPES.contains(&mime.as_str()) {
            return Ok(image(format!("data:{mime};base64,{}", file.base64().await?)));
        }
        return Err(document_error());
    }

    match (file.kind, &file.source) {
        (FileKind::Image, FileSource::Base64(data)) => Ok(image(format!("data:{};base64,{data}", file.declared_mime_type().unwrap_or_default()))),
        (FileKind::Image, FileSource::Remote(url)) => Ok(image(url.clone())),
        (FileKind::Image, FileSource::Local { .. } | FileSource::Stored { .. }) => {
            let mime = file.resolve_mime_type().await.unwrap_or_else(|| "image/png".into());
            Ok(image(format!("data:{mime};base64,{}", file.base64().await?)))
        }
        _ => Err(document_error()),
    }
}

fn document_error() -> Error {
    Error::invalid("Cohere does not support document attachments. Only image attachments are supported.")
}

/// PHP's `mapTools()`: function tools only; Cohere has no provider tools or strict flag.
fn map_tools(tools: &[Arc<dyn Tool>]) -> Result<Vec<Value>, Error> {
    tools
        .iter()
        .map(|tool| match tool.provider_tool() {
            Some(provider_tool) => Err(Error::Runtime(format!("Cohere does not support [{}] provider tools.", provider_tool.name()))),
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
                "additionalProperties": false,
            },
        },
    })
}

/// PHP's `validateTextResponse()`: the response must carry a message object.
pub(super) fn validate_text_response(data: &Value) -> Result<(), Error> {
    if data.get("message").is_some_and(Value::is_object) {
        return Ok(());
    }
    let message = data.get("message").and_then(Value::as_str).unwrap_or("Unknown Cohere error.");
    Err(Error::Ai(format!("Cohere Error: {message}")))
}

/// PHP's `parseTextResponse()`.
pub(super) fn parse_text_response(data: &Value, provider: &Provider, model: &str, structured: bool) -> StepResponse {
    let message = data.get("message").cloned().unwrap_or_default();
    let blocks: Vec<Value> = message.get("content").and_then(Value::as_array).cloned().unwrap_or_default();
    let of_type = |ty: &str, key: &str| -> Vec<String> {
        blocks
            .iter()
            .filter(|block| block.get("type").and_then(Value::as_str) == Some(ty))
            .map(|block| block.get(key).and_then(Value::as_str).unwrap_or_default().to_string())
            .collect()
    };
    let text = of_type("text", "text").concat();
    let reasoning = join_reasoning(of_type("thinking", "thinking").iter().map(String::as_str));

    let tool_calls = message
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|call| {
            let id = call.get("id").and_then(Value::as_str);
            let mut tool_call = ToolCall::new(
                id.unwrap_or_default(),
                call.pointer("/function/name").and_then(Value::as_str).unwrap_or_default(),
                decode_arguments(call.pointer("/function/arguments").and_then(Value::as_str).unwrap_or_default()),
            );
            tool_call.result_id = id.map(str::to_string);
            tool_call
        })
        .collect();

    StepResponse {
        structured: structured.then(|| decode_structured_output(Some(&text))),
        reasoning,
        ..StepResponse::new(
            text,
            tool_calls,
            finish_reason(data.get("finish_reason").and_then(Value::as_str)),
            extract_usage(data.get("usage").unwrap_or(&Value::Null)),
            Meta::new(provider.name(), model),
        )
    }
}

/// Tool call arguments decoded to an object, or empty when they are blank or not one.
pub(super) fn decode_arguments(arguments: &str) -> Map<String, Value> {
    serde_json::from_str::<Value>(if arguments.is_empty() { "{}" } else { arguments }).ok().and_then(|v| v.as_object().cloned()).unwrap_or_default()
}

/// PHP's `extractUsage()`.
pub(super) fn extract_usage(usage: &Value) -> TextUsage {
    let n = |pointer: &str| usage.pointer(pointer).and_then(Value::as_u64);
    TextUsage {
        input_tokens: n("/tokens/input_tokens").unwrap_or(0),
        output_tokens: n("/tokens/output_tokens").unwrap_or(0),
        cache_read_input_tokens: n("/cached_tokens"),
        ..Default::default()
    }
}

/// PHP's `extractFinishReason()`.
pub(super) fn finish_reason(reason: Option<&str>) -> FinishReason {
    match reason {
        Some("COMPLETE" | "STOP_SEQUENCE") => FinishReason::Stop,
        Some("TOOL_CALL") => FinishReason::ToolCalls,
        Some("MAX_TOKENS") => FinishReason::Length,
        Some("ERROR" | "TIMEOUT") => FinishReason::Error,
        _ => FinishReason::Unknown,
    }
}

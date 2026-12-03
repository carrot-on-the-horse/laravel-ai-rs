//! The Chat Completions API that OpenAI-compatible gateways share (PHP's
//! `OpenAiCompatible\Concerns\PerformsChatCompletionSteps`, `MapsChatCompletionMessages`,
//! `MapsChatCompletionTools`, `BuildsTextRequests`, `ParsesTextResponses` and `MapsAttachments`).
//!
//! A gateway implements [`ChatCompletions`] and overrides the hooks its provider differs on,
//! as the PHP gateways override the trait methods they mix in.

use std::sync::Arc;

use laravel::http::client::PendingRequest;
use laravel::stream::{BoxStream, StreamExt, TryStreamExt, try_stream};
use serde_json::{Map, Value, json};

use super::chat_stream::{ChatStream, StreamStyle};
use crate::files::{File, FileKind, FileSource};
use crate::gateway::http::{FailoverErrors, with_error_handling, with_error_handling_streamed};
use crate::gateway::{SchemaProperties, StepRequest, StepResponse, decode_structured_output};
use crate::messages::{AssistantMessage, Message};
use crate::object_schema::ObjectSchema;
use crate::provider_tools::ProviderTool;
use crate::providers::Provider;
use crate::responses::RawResponse;
use crate::responses::data::{FinishReason, Meta, TextUsage, ToolCall};
use crate::streaming::StepItem;
use crate::streaming::sse::json_events;
use crate::tool::Tool;
use crate::tool_choice::ToolChoice;
use crate::Error;

/// A gateway that speaks the Chat Completions API. The defaults are the generic
/// OpenAI-compatible behaviour.
#[async_trait::async_trait]
pub(crate) trait ChatCompletions: FailoverErrors + Clone + Send + Sync + 'static {
    /// `Str::of(class_basename($this))->before('Gateway')`, for error messages.
    fn label(&self) -> &'static str;

    /// An HTTP client for the provider's API.
    fn client(&self, provider: &Provider, timeout: Option<u64>) -> Result<PendingRequest, Error>;

    /// PHP's `buildStepBody()`.
    async fn build_step_body(&self, request: &StepRequest) -> Result<Map<String, Value>, Error> {
        build_step_body(self, request).await
    }

    /// PHP's `mapProviderTool()`.
    fn map_provider_tool(&self, tool: ProviderTool<'_>, _provider: &Provider) -> Result<Value, Error> {
        Err(Error::Runtime(format!("{} does not support [{}] provider tools.", self.label(), tool.name())))
    }

    /// Whether the provider honors the "strict" flag on function definitions.
    fn supports_strict_tools(&self) -> bool {
        false
    }

    /// PHP's `mapReasoningReplay()`: the reasoning of a tool call turn, under the field the
    /// server returned it in.
    fn map_reasoning_replay(&self, message: &AssistantMessage) -> Map<String, Value> {
        reasoning_replay(message)
    }

    /// PHP's `mapAttachments()`: the attachments as content parts.
    async fn map_attachments(&self, attachments: &[File], _provider: &Provider) -> Result<Vec<Value>, Error> {
        let mut parts = Vec::new();
        for attachment in attachments {
            parts.push(image_part(self.label(), attachment).await?);
        }
        Ok(parts)
    }

    /// PHP's `validateTextResponse()`.
    fn validate_text_response(&self, data: &Value) -> Result<(), Error> {
        validate_response(data, "OpenAI-compatible", "Unknown error.")
    }

    /// PHP's `parseTextResponse()`.
    fn parse_text_response(&self, data: &Value, provider: &Provider, structured: bool) -> StepResponse {
        let message = message(data);
        let tool_calls = parse_tool_calls(message);
        let finish_reason = extract_finish_reason(choice(data));
        let field = if message.get("reasoning_content").is_some_and(|r| !r.is_null()) { "reasoning_content" } else { "reasoning" };
        let reasoning = string(message.get(field));
        let text = string(message.get("content"));

        StepResponse {
            structured: structured.then(|| decode_structured_output(Some(&text))),
            replay_blocks: if reasoning.is_empty() { Vec::new() } else { vec![json!({"type": "reasoning", field: reasoning})] },
            reasoning,
            ..StepResponse::new(
                text,
                tool_calls.clone(),
                if !tool_calls.is_empty() && finish_reason == FinishReason::Stop { FinishReason::ToolCalls } else { finish_reason },
                self.extract_usage(data),
                Meta::new(provider.name(), model(data)),
            )
        }
    }

    /// PHP's `extractUsage()`.
    fn extract_usage(&self, data: &Value) -> TextUsage {
        let usage = data.get("usage").cloned().unwrap_or_default();
        TextUsage {
            input_tokens: usage.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0),
            output_tokens: usage.get("completion_tokens").and_then(Value::as_u64).unwrap_or(0),
            cache_read_input_tokens: usage.pointer("/prompt_tokens_details/cached_tokens").and_then(Value::as_u64),
            cache_write_input_tokens: None,
            reasoning_tokens: usage.pointer("/completion_tokens_details/reasoning_tokens").and_then(Value::as_u64),
        }
    }

    /// PHP's `streamOptions()`: the stream options sent with a streaming request.
    fn stream_options(&self, _provider: &Provider) -> Option<Value> {
        Some(json!({"include_usage": true}))
    }

    /// How the provider's stream differs from the generic one (PHP's `processTextStream()`).
    fn stream_style(&self) -> StreamStyle {
        StreamStyle::default()
    }
}

/// PHP's `generateTextStep()`.
pub(crate) async fn generate_text_step<G: ChatCompletions>(gateway: &G, request: StepRequest) -> Result<StepResponse, Error> {
    let body = gateway.build_step_body(&request).await?;
    let http = gateway.client(&request.provider, request.timeout)?.post("chat/completions").json(&body);
    let response = with_error_handling(gateway, request.provider.name(), http).await?;
    let data: Value = response.json().unwrap_or(Value::Null);

    gateway.validate_text_response(&data)?;

    let structured = request.schema.as_ref().is_some_and(|s| !s.is_empty());
    let mut step = gateway.parse_text_response(&data, &request.provider, structured);
    step.raw = Some(RawResponse::from(&response));
    Ok(step)
}

/// PHP's `generateStreamStep()`.
pub(crate) fn stream_step<G: ChatCompletions>(gateway: Arc<G>, invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
    try_stream! {
        let provider = request.provider.clone();
        let mut body = gateway.build_step_body(&request).await?;
        body.insert("stream".into(), true.into());
        if let Some(options) = gateway.stream_options(&provider).filter(filled) {
            body.insert("stream_options".into(), options);
        }
        let http = gateway.client(&provider, request.timeout)?.post("chat/completions").json(&body);
        let response = with_error_handling_streamed(gateway.as_ref(), provider.name(), http).await?;

        let mut stream = ChatStream::new(gateway.clone(), invocation_id, provider, request.model.clone());
        let mut data = json_events(response);
        while let Some(chunk) = data.try_next().await? {
            let (events, done) = stream.handle(&chunk);
            for event in events {
                yield StepItem::Event(event);
            }
            if done {
                break;
            }
        }
        let (events, response) = stream.finish();
        for event in events {
            yield StepItem::Event(event);
        }
        yield StepItem::Finished(response);
    }
    .boxed()
}

/// The generic `buildStepBody()`: provider options are keyed by the provider's name.
pub(crate) async fn build_step_body<G: ChatCompletions>(gateway: &G, request: &StepRequest) -> Result<Map<String, Value>, Error> {
    let provider = &request.provider;
    let options = request.options.as_ref();
    let mut body = Map::new();
    body.insert("model".into(), request.model.clone().into());

    insert_tools(gateway, request, &mut body)?;

    body.insert(
        "messages".into(),
        Value::Array(map_messages(gateway, &request.messages, request.instructions.as_deref(), provider).await?),
    );

    if let Some(schema) = request.schema.as_ref().filter(|s| !s.is_empty()) {
        let strict = options.and_then(|o| o.agent.as_ref()).is_some_and(|a| a.strict());
        body.insert("response_format".into(), json_schema_response_format(schema, strict));
    }

    if let Some(max_tokens) = options.and_then(|o| o.max_tokens) {
        body.insert("max_tokens".into(), max_tokens.into());
    }
    insert_sampling(request, &mut body);

    body.extend(options.and_then(|o| o.provider_options(provider.name())).unwrap_or_default());
    Ok(body)
}

/// The `tool_choice` and `tools` of a request with tools.
pub(crate) fn insert_tools<G: ChatCompletions>(gateway: &G, request: &StepRequest, body: &mut Map<String, Value>) -> Result<(), Error> {
    if request.tools.is_empty() {
        return Ok(());
    }
    let tools = map_tools(gateway, &request.tools, &request.provider)?;
    if !tools.is_empty() {
        let choice = match request.options.as_ref().and_then(|o| o.tool_choice.as_ref()) {
            Some(choice) => map_tool_choice(choice),
            None => "auto".into(),
        };
        body.insert("tool_choice".into(), choice);
        body.insert("tools".into(), Value::Array(tools));
    }
    Ok(())
}

/// The `temperature` and `top_p` a request sets.
pub(crate) fn insert_sampling(request: &StepRequest, body: &mut Map<String, Value>) {
    let options = request.options.as_ref();
    if let Some(temperature) = options.and_then(|o| o.temperature) {
        body.insert("temperature".into(), temperature.into());
    }
    if let Some(top_p) = options.and_then(|o| o.top_p) {
        body.insert("top_p".into(), top_p.into());
    }
}

/// PHP's `buildResponseFormat()` for a JSON schema.
pub(crate) fn json_schema_response_format(schema: &SchemaProperties, strict: bool) -> Value {
    let mut schema = ObjectSchema::new(schema.iter().cloned()).strict(strict).to_schema();
    let name = schema.as_object_mut().and_then(|s| s.shift_remove("name")).unwrap_or_else(|| "schema_definition".into());
    json!({"type": "json_schema", "json_schema": {"name": name, "schema": schema, "strict": strict}})
}

/// PHP's `ComposesSchemaInstructions::composeInstructions()`: the instructions, followed by
/// an instruction to answer with JSON matching the schema.
pub(crate) fn compose_instructions(instructions: Option<&str>, schema: Option<&SchemaProperties>) -> Option<String> {
    let Some(schema) = schema.filter(|s| !s.is_empty()) else {
        return instructions.map(str::to_string);
    };
    let schema = ObjectSchema::new(schema.iter().cloned()).to_schema();
    let instruction = format!(
        "You MUST respond EXCLUSIVELY with a JSON object that strictly adheres to the following schema. Do NOT explain or add other content. Validate your response against this schema:\n{}",
        pretty_json(&schema),
    );
    Some(match instructions.filter(|i| !i.trim().is_empty()) {
        Some(instructions) => format!("{instructions}\n\n{instruction}"),
        None => instruction,
    })
}

/// `json_encode($value, JSON_PRETTY_PRINT | JSON_UNESCAPED_UNICODE)`.
fn pretty_json(value: &Value) -> String {
    use serde::Serialize;
    let mut out = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut out, serde_json::ser::PrettyFormatter::with_indent(b"    "));
    value.serialize(&mut serializer).expect("JSON values serialize");
    // Slashes only appear inside strings, which PHP escapes by default.
    String::from_utf8(out).expect("JSON is UTF-8").replace('/', "\\/")
}

/// PHP's `mapTools()`.
pub(crate) fn map_tools<G: ChatCompletions>(gateway: &G, tools: &[Arc<dyn Tool>], provider: &Provider) -> Result<Vec<Value>, Error> {
    tools
        .iter()
        .map(|tool| match tool.provider_tool() {
            Some(provider_tool) => gateway.map_provider_tool(provider_tool, provider),
            None => Ok(map_tool(tool.as_ref(), tool.strict() && gateway.supports_strict_tools())),
        })
        .collect()
}

/// PHP's `mapTool()`: a function definition.
pub(crate) fn map_tool(tool: &dyn Tool, strict: bool) -> Value {
    let schema = tool.schema();
    let schema = if schema.is_empty() { Value::Object(Map::new()) } else { ObjectSchema::new(schema).to_schema() };
    let mut definition = json!({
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
    });
    if strict {
        definition["function"]["strict"] = true.into();
    }
    definition
}

/// PHP's `mapToolChoice()`.
pub(crate) fn map_tool_choice(choice: &ToolChoice) -> Value {
    match choice.tool_name.as_deref() {
        Some(name) if choice.mode == ToolChoice::TOOL => json!({"type": "function", "function": {"name": name}}),
        _ => choice.mode.clone().into(),
    }
}

/// PHP's `mapMessagesToChat()`.
pub(crate) async fn map_messages<G: ChatCompletions>(
    gateway: &G,
    messages: &[Message],
    instructions: Option<&str>,
    provider: &Provider,
) -> Result<Vec<Value>, Error> {
    let mut chat = Vec::new();
    if let Some(instructions) = instructions.filter(|i| !i.trim().is_empty()) {
        chat.push(json!({"role": "system", "content": instructions}));
    }

    for message in messages {
        match message {
            Message::User(message) if message.attachments.is_empty() => chat.push(json!({"role": "user", "content": message.content})),
            Message::User(message) => {
                let mut content = vec![json!({"type": "text", "text": message.content})];
                content.extend(gateway.map_attachments(&message.attachments, provider).await?);
                chat.push(json!({"role": "user", "content": content}));
            }
            Message::Assistant(message) => {
                let mut mapped = Map::new();
                mapped.insert("role".into(), "assistant".into());
                if !message.content.trim().is_empty() {
                    mapped.insert("content".into(), message.content.clone().into());
                }
                if !message.tool_calls.is_empty() {
                    mapped.insert("tool_calls".into(), message.tool_calls.iter().map(serialize_tool_call).collect());
                    mapped.extend(gateway.map_reasoning_replay(message));
                }
                chat.push(Value::Object(mapped));
            }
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

/// The generic `mapReasoningReplay()`: the first reasoning replay block, without its type.
pub(crate) fn reasoning_replay(message: &AssistantMessage) -> Map<String, Value> {
    let Some(Value::Object(block)) = message.replay_blocks.iter().find(|b| b.get("type").and_then(Value::as_str) == Some("reasoning")) else {
        return Map::new();
    };
    let mut block = block.clone();
    block.shift_remove("type");
    block
}

/// PHP's `serializeToolCallToChat()`.
fn serialize_tool_call(call: &ToolCall) -> Value {
    json!({
        "id": call.result_id.clone().unwrap_or_else(|| call.id.clone()),
        "type": "function",
        "function": {"name": call.name, "arguments": Value::Object(call.arguments.clone()).to_string()},
    })
}

/// An image attachment as an `image_url` part; other attachments are refused.
pub(crate) async fn image_part(label: &str, file: &File) -> Result<Value, Error> {
    let url = match (file.kind, &file.source) {
        (FileKind::Image, FileSource::Base64(data)) => format!("data:{};base64,{data}", file.declared_mime_type().unwrap_or_default()),
        (FileKind::Image, FileSource::Remote(url)) => url.clone(),
        (FileKind::Image, FileSource::Local { .. } | FileSource::Stored { .. }) => {
            let mime = file.resolve_mime_type().await.unwrap_or_else(|| "image/png".into());
            format!("data:{mime};base64,{}", file.base64().await?)
        }
        _ => return Err(Error::invalid(format!("{label} does not support document attachments. Only image attachments are supported."))),
    };
    Ok(json!({"type": "image_url", "image_url": {"url": url}}))
}

/// PHP's `validateTextResponse()`: reject an empty body or one that reports an error.
pub(crate) fn validate_response(data: &Value, label: &str, unknown: &str) -> Result<(), Error> {
    let empty = match data {
        Value::Object(map) => map.is_empty(),
        Value::Array(items) => items.is_empty(),
        Value::Null => true,
        _ => false,
    };
    if empty || data.get("error").is_some_and(|e| !e.is_null()) {
        let text = |pointer: &str| data.pointer(pointer).and_then(Value::as_str);
        return Err(Error::Ai(format!(
            "{label} Error: [{}] {}",
            text("/error/type").unwrap_or("unknown"),
            text("/error/message").unwrap_or(unknown),
        )));
    }
    Ok(())
}

/// `$data['choices'][0]`.
pub(crate) fn choice(data: &Value) -> &Value {
    data.pointer("/choices/0").unwrap_or(&Value::Null)
}

/// `$data['choices'][0]['message']`.
pub(crate) fn message(data: &Value) -> &Value {
    choice(data).get("message").unwrap_or(&Value::Null)
}

/// `$data['model'] ?? ''`.
pub(crate) fn model(data: &Value) -> String {
    string(data.get("model"))
}

/// PHP's `(string) ($value ?? '')`.
pub(crate) fn string(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(Value::Bool(flag)) => if *flag { "1".into() } else { String::new() },
        Some(other) => other.to_string(),
    }
}

/// The tool calls on a response message.
pub(crate) fn parse_tool_calls(message: &Value) -> Vec<ToolCall> {
    message
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|call| {
            let id = string(call.get("id"));
            let arguments = call.pointer("/function/arguments").and_then(Value::as_str).unwrap_or("{}");
            let mut tool_call = ToolCall::new(id.clone(), string(call.pointer("/function/name")), decode_arguments(arguments));
            tool_call.result_id = call.get("id").filter(|v| !v.is_null()).map(|_| id);
            tool_call
        })
        .collect()
}

/// `json_decode($arguments, true) ?? []`.
pub(crate) fn decode_arguments(arguments: &str) -> Map<String, Value> {
    serde_json::from_str::<Value>(arguments).ok().and_then(|v| v.as_object().cloned()).unwrap_or_default()
}

/// PHP's `extractFinishReason()`.
pub(crate) fn extract_finish_reason(choice: &Value) -> FinishReason {
    match choice.get("finish_reason").and_then(Value::as_str).unwrap_or_default() {
        "stop" => FinishReason::Stop,
        "tool_calls" => FinishReason::ToolCalls,
        "length" => FinishReason::Length,
        "content_filter" => FinishReason::ContentFilter,
        _ => FinishReason::Unknown,
    }
}

/// PHP's `filled()` for a decoded JSON value.
pub(crate) fn filled(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::String(text) => !text.trim().is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
        _ => true,
    }
}

/// PHP's `array_filter()`: the entries that are not null, false, zero or empty.
pub(crate) fn array_filter(map: Map<String, Value>) -> Map<String, Value> {
    map.into_iter()
        .filter(|(_, value)| match value {
            Value::Null => false,
            Value::Bool(flag) => *flag,
            Value::String(text) => !text.is_empty() && text != "0",
            Value::Number(number) => number.as_f64() != Some(0.0),
            Value::Array(items) => !items.is_empty(),
            Value::Object(map) => !map.is_empty(),
        })
        .collect()
}

/// PHP's `array_merge($base, $overrides)` as multipart form fields; null values are left out.
pub(crate) fn form_fields(base: &Map<String, Value>, overrides: &Map<String, Value>) -> Vec<(String, String)> {
    let mut merged = base.clone();
    merged.extend(overrides.clone());
    merged.into_iter().filter_map(|(name, value)| Some((name, form_value(&value)?))).collect()
}

/// A multipart form field's text, as PHP sends a scalar.
fn form_value(value: &Value) -> Option<String> {
    match value {
        Value::Null => None,
        Value::String(text) => Some(text.clone()),
        Value::Bool(flag) => Some(if *flag { "1" } else { "0" }.into()),
        Value::Number(number) => Some(number.to_string()),
        other => Some(other.to_string()),
    }
}

/// Post the audio and form fields to `audio/transcriptions` as a multipart request.
pub(crate) async fn transcribe<G: ChatCompletions>(
    gateway: &G,
    provider: &Provider,
    audio: &File,
    timeout: u64,
    fields: Vec<(String, String)>,
) -> Result<laravel::http::client::Response, Error> {
    let mime = audio.resolve_mime_type().await;
    let mut attachment = laravel::http::client::Attachment::from_data(audio.content().await?, crate::transcription::audio_filename(audio, mime.as_deref()));
    if let Some(mime) = &mime {
        attachment = attachment.mime(mime.clone());
    }
    let request = gateway.client(provider, Some(timeout))?.attach("file", attachment).post("audio/transcriptions").form(&fields);
    with_error_handling(gateway, provider.name(), request).await
}

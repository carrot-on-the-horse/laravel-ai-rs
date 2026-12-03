//! Stream events built the way PHP's tests construct them, and the parts a protocol writes.

use std::sync::Mutex;

use laravel::foundation::Application;
use laravel::stream::{StreamExt, iter};
use laravel_ai_rs::Error;
use laravel_ai_rs::approvals::PendingApproval;
use laravel_ai_rs::responses::data::{self, Meta, TextUsage, UrlCitation};
use laravel_ai_rs::streaming::events::{self, *};
use laravel_ai_rs::streaming::{StreamProtocol, StreamableAgentResponse};
use serde_json::{Map, Value};

pub fn now() -> i64 {
    laravel_ai_rs::streaming::events::now()
}

pub fn stream_start(id: &str, provider: &str, model: &str) -> StreamEvent {
    StreamStart { id: id.into(), invocation_id: None, provider: provider.into(), model: model.into(), metadata: None, timestamp: now() }.into()
}

pub fn stream_end(id: &str, reason: &str, usage: TextUsage) -> StreamEvent {
    StreamEnd { id: id.into(), invocation_id: None, reason: reason.into(), usage, steps: Vec::new(), timestamp: now() }.into()
}

pub fn text_start(id: &str, message_id: &str) -> StreamEvent {
    TextStart { id: id.into(), invocation_id: None, message_id: message_id.into(), timestamp: now() }.into()
}

pub fn text_delta(id: &str, message_id: &str, delta: &str) -> StreamEvent {
    TextDelta { id: id.into(), invocation_id: None, message_id: message_id.into(), delta: delta.into(), timestamp: now() }.into()
}

pub fn text_end(id: &str, message_id: &str) -> StreamEvent {
    TextEnd { id: id.into(), invocation_id: None, message_id: message_id.into(), timestamp: now() }.into()
}

pub fn reasoning_start(id: &str, reasoning_id: &str) -> StreamEvent {
    ReasoningStart { id: id.into(), invocation_id: None, reasoning_id: reasoning_id.into(), timestamp: now() }.into()
}

pub fn reasoning_delta(id: &str, reasoning_id: &str, delta: &str) -> StreamEvent {
    ReasoningDelta { id: id.into(), invocation_id: None, reasoning_id: reasoning_id.into(), delta: delta.into(), summary: None, timestamp: now() }
        .into()
}

pub fn reasoning_end(id: &str, reasoning_id: &str) -> StreamEvent {
    ReasoningEnd { id: id.into(), invocation_id: None, reasoning_id: reasoning_id.into(), summary: None, timestamp: now() }.into()
}

pub fn tool_input_start(id: &str, tool_id: &str, tool_name: &str) -> StreamEvent {
    ToolInputStart { id: id.into(), invocation_id: None, tool_id: tool_id.into(), tool_name: tool_name.into(), timestamp: now() }.into()
}

pub fn tool_input_delta(id: &str, tool_id: &str, delta: &str) -> StreamEvent {
    ToolInputDelta { id: id.into(), invocation_id: None, tool_id: tool_id.into(), delta: delta.into(), timestamp: now() }.into()
}

pub fn tool_input_error(id: &str, tool_id: &str, tool_name: &str, input: &str, error: &str) -> StreamEvent {
    ToolInputError {
        id: id.into(),
        invocation_id: None,
        tool_id: tool_id.into(),
        tool_name: tool_name.into(),
        input: input.into(),
        error: error.into(),
        timestamp: now(),
    }
    .into()
}

pub fn args(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}

pub fn tool_call(id: &str, call_id: &str, name: &str, arguments: Value) -> StreamEvent {
    ToolCall { id: id.into(), invocation_id: None, tool_call: data::ToolCall::new(call_id, name, args(arguments)), timestamp: now() }.into()
}

/// `new ToolResult($id, new Data\ToolResult(...), $successful, $error, ...)`.
pub fn tool_result(id: &str, result: data::ToolResult, successful: bool, error: Option<&str>) -> StreamEvent {
    ToolResult {
        id: id.into(),
        invocation_id: None,
        tool_result: result,
        successful,
        error: error.map(str::to_string),
        denied: false,
        preliminary: false,
        timestamp: now(),
    }
    .into()
}

pub fn denied(event: StreamEvent) -> StreamEvent {
    match event {
        StreamEvent::ToolResult(mut e) => {
            e.denied = true;
            e.into()
        }
        other => other,
    }
}

pub fn preliminary(event: StreamEvent) -> StreamEvent {
    match event {
        StreamEvent::ToolResult(mut e) => {
            e.preliminary = true;
            e.into()
        }
        other => other,
    }
}

pub fn result(call_id: &str, name: &str, arguments: Value, result: impl Into<Value>) -> data::ToolResult {
    data::ToolResult::new(call_id, name, args(arguments), result)
}

pub fn approval_request(id: &str, approvals: Vec<PendingApproval>) -> StreamEvent {
    ToolApprovalRequest { id: id.into(), invocation_id: None, pending_approvals: approvals, steps: Vec::new(), timestamp: now() }.into()
}

pub fn citation(id: &str, message_id: &str, url: &str, title: Option<&str>) -> StreamEvent {
    let citation = UrlCitation { url: url.into(), title: title.map(str::to_string), start_index: None, end_index: None };
    Citation { id: id.into(), invocation_id: None, message_id: message_id.into(), citation, timestamp: now() }.into()
}

pub fn error(id: &str, kind: &str, message: &str) -> StreamEvent {
    events::Error {
        id: id.into(),
        invocation_id: None,
        kind: kind.into(),
        message: message.into(),
        recoverable: false,
        metadata: None,
        usage: None,
        timestamp: now(),
    }
    .into()
}

pub fn provider_tool_event(id: &str, item_id: &str, kind: &str, data: Value, status: &str, provider: &str) -> StreamEvent {
    ProviderToolEvent {
        id: id.into(),
        invocation_id: None,
        item_id: item_id.into(),
        kind: kind.into(),
        data,
        status: status.into(),
        provider: provider.into(),
        timestamp: now(),
    }
    .into()
}

pub fn usage(input: u64, output: u64) -> TextUsage {
    TextUsage::new(input, output)
}

/// `new StreamableAgentResponse('invocation-1', $stream, new Meta('anthropic', 'claude-sonnet-4-6'))`.
pub fn response(items: Vec<Result<StreamEvent, laravel_ai_rs::Error>>) -> StreamableAgentResponse {
    StreamableAgentResponse::new("invocation-1", iter(items).boxed(), Meta::new("anthropic", "claude-sonnet-4-6"))
}

pub fn ok(events: Vec<StreamEvent>) -> Vec<Result<StreamEvent, laravel_ai_rs::Error>> {
    events.into_iter().map(Ok).collect()
}

/// The parts a response writes, `[DONE]` as `{"type": "done"}`.
pub async fn parts_of(response: &mut StreamableAgentResponse) -> Vec<Value> {
    response
        .frames()
        .collect::<Vec<String>>()
        .await
        .concat()
        .split("\n\n")
        .filter(|frame| !frame.trim().is_empty())
        .map(|frame| {
            let payload = frame.trim_start_matches("data: ");
            if payload == "[DONE]" { serde_json::json!({"type": "done"}) } else { serde_json::from_str(payload).unwrap() }
        })
        .collect()
}

pub async fn protocol_parts(items: Vec<Result<StreamEvent, laravel_ai_rs::Error>>, protocol: impl StreamProtocol) -> Vec<Value> {
    parts_of(&mut response(items).using_protocol(protocol)).await
}

pub fn types(parts: &[Value]) -> Vec<&str> {
    parts.iter().map(|p| p["type"].as_str().unwrap_or_default()).collect()
}

/// Every error the test applications reported, as text (PHP's `Exceptions::fake()`). Tests
/// share it, so each looks for its own error's message.
pub static REPORTED: Mutex<Vec<String>> = Mutex::new(Vec::new());

pub fn reported(message: &str) -> bool {
    REPORTED.lock().unwrap().iter().any(|reported| reported.contains(message))
}

/// An application that records the errors it reports.
pub fn app() -> Application {
    super::configure()
        .with_errors(|errors, _| {
            errors.report_all(|error| REPORTED.lock().unwrap().push(error.to_string()));
        })
        .create()
}

pub fn runtime(message: &str) -> Error {
    Error::Runtime(message.into())
}

/// PHP's `new ConversationMessage([...])`: a stored message from its attributes.
pub fn stored(attributes: Value) -> laravel_ai_rs::conversations::StoredMessage {
    let list = |key: &str| attributes.get(key).and_then(Value::as_array).cloned().unwrap_or_default();
    let object = |key: &str| attributes.get(key).and_then(Value::as_object).cloned().unwrap_or_default();
    laravel_ai_rs::conversations::StoredMessage {
        id: attributes["id"].as_str().unwrap_or_default().into(),
        role: attributes["role"].as_str().unwrap_or_default().into(),
        content: attributes["content"].as_str().unwrap_or_default().into(),
        created_at: None,
        usage: object("usage"),
        meta: object("meta"),
        steps: list("steps"),
        status: Default::default(),
        attachments: list("attachments"),
    }
}

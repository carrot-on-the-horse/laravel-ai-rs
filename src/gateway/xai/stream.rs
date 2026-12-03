//! Streaming xAI Responses API steps (PHP's xAI `HandlesTextStreaming`).

use std::sync::Arc;

use laravel::stream::{BoxStream, StreamExt, TryStreamExt, try_stream};
use serde_json::{Map, Value};

use super::XaiGateway;
use super::response::{extract_citations, extract_finish_reason, extract_provider_tool_calls, extract_usage, output_items, parse_arguments};
use crate::gateway::http::with_error_handling_streamed;
use crate::gateway::{StepRequest, StepResponse};
use crate::providers::Provider;
use crate::responses::data::{Meta, TextUsage, ToolCall};
use crate::streaming::events::{self, event_id, now};
use crate::streaming::sse::json_events;
use crate::streaming::{StepItem, StreamEvent};
use crate::Error;

/// A function call whose arguments are still arriving.
struct PendingCall {
    id: Option<String>,
    call_id: Option<String>,
    name: Option<String>,
    arguments: String,
    reasoning: Option<(Value, Value)>,
}

pub(super) fn stream_step(gateway: Arc<XaiGateway>, invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
    try_stream! {
        let mut body = super::request::build_step_body(&request).await?;
        body.insert("stream".into(), true.into());
        let provider = request.provider.clone();
        let http = XaiGateway::client(&provider, request.timeout).post("responses").json(&body);
        let response = with_error_handling_streamed(gateway.as_ref(), provider.name(), http).await?;

        let mut processor = Processor::new(invocation_id, provider, request.model.clone());
        let mut data = json_events(response);
        while let Some(event) = data.try_next().await? {
            let (events, done) = processor.handle(&event);
            for event in events {
                yield StepItem::Event(event);
            }
            if done {
                break;
            }
        }
        yield StepItem::Finished(processor.finish());
    }
    .boxed()
}

struct Processor {
    invocation_id: String,
    provider: Arc<Provider>,
    model: String,
    message_id: String,
    response_id: Option<String>,
    reasoning_id: String,
    stream_start_emitted: bool,
    text_start_emitted: bool,
    current_text: String,
    tool_calls: Vec<ToolCall>,
    pending_calls: Vec<(i64, PendingCall)>,
    reasoning_items: Vec<(Value, Value)>,
    last_text_message_id: Option<String>,
    usage: Option<TextUsage>,
    response_data: Value,
    failed: bool,
}

impl Processor {
    fn new(invocation_id: String, provider: Arc<Provider>, model: String) -> Self {
        Self {
            invocation_id,
            provider,
            model,
            message_id: event_id(),
            response_id: None,
            reasoning_id: String::new(),
            stream_start_emitted: false,
            text_start_emitted: false,
            current_text: String::new(),
            tool_calls: Vec::new(),
            pending_calls: Vec::new(),
            reasoning_items: Vec::new(),
            last_text_message_id: None,
            usage: None,
            response_data: Value::Object(Map::new()),
            failed: false,
        }
    }

    fn inv(&self) -> Option<String> {
        Some(self.invocation_id.clone())
    }

    /// Handle one SSE payload: the events it produces, and whether the stream has ended.
    fn handle(&mut self, data: &Value) -> (Vec<StreamEvent>, bool) {
        let kind = data.get("type").and_then(Value::as_str).unwrap_or_default();
        let mut out: Vec<StreamEvent> = Vec::new();

        if kind == "error" {
            out.push(
                events::Error {
                    id: event_id(),
                    invocation_id: self.inv(),
                    kind: data.pointer("/error/code").and_then(Value::as_str).unwrap_or("unknown_error").to_string(),
                    message: data.pointer("/error/message").and_then(Value::as_str).unwrap_or("Unknown error").to_string(),
                    recoverable: false,
                    metadata: None,
                    usage: None,
                    timestamp: now(),
                }
                .into(),
            );
            self.failed = true;
            return (out, true);
        }

        if kind == "response.created" && !self.stream_start_emitted {
            self.stream_start_emitted = true;
            self.response_id = data.pointer("/response/id").and_then(Value::as_str).map(str::to_string);
            out.push(
                events::StreamStart {
                    id: event_id(),
                    invocation_id: self.inv(),
                    provider: self.provider.name().to_string(),
                    model: data.pointer("/response/model").and_then(Value::as_str).unwrap_or(&self.model).to_string(),
                    metadata: None,
                    timestamp: now(),
                }
                .into(),
            );
            return (out, false);
        }

        if kind == "response.output_text.delta" {
            let delta = match data.get("delta") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Null) | None => String::new(),
                Some(other) => other.to_string(),
            };
            if !delta.is_empty() {
                if !self.text_start_emitted {
                    self.text_start_emitted = true;
                    out.push(events::TextStart { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), timestamp: now() }.into());
                }
                self.current_text.push_str(&delta);
                out.push(events::TextDelta { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), delta, timestamp: now() }.into());
            }
            return (out, false);
        }

        if kind == "response.output_text.done" && self.text_start_emitted {
            out.push(events::TextEnd { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), timestamp: now() }.into());
            self.last_text_message_id = Some(std::mem::replace(&mut self.message_id, event_id()));
            self.text_start_emitted = false;
            return (out, false);
        }

        if kind == "response.reasoning_summary_text.delta" || kind == "response.reasoning_text.delta" {
            let delta = match data.get("delta") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Null) | None => String::new(),
                Some(other) => other.to_string(),
            };
            if !delta.is_empty() {
                if self.reasoning_id.is_empty() {
                    self.reasoning_id = event_id();
                    out.push(events::ReasoningStart { id: event_id(), invocation_id: self.inv(), reasoning_id: self.reasoning_id.clone(), timestamp: now() }.into());
                }
                out.push(
                    events::ReasoningDelta { id: event_id(), invocation_id: self.inv(), reasoning_id: self.reasoning_id.clone(), delta, summary: None, timestamp: now() }
                        .into(),
                );
            }
            return (out, false);
        }

        let item = data.get("item").cloned().unwrap_or_default();
        let item_type = item.get("type").and_then(Value::as_str).unwrap_or_default();

        if kind == "response.output_item.done" && item_type == "reasoning" {
            self.reasoning_items.push((item.get("id").cloned().unwrap_or_default(), item.get("summary").cloned().unwrap_or_else(|| Value::Array(vec![]))));
            if !self.reasoning_id.is_empty() {
                out.push(
                    events::ReasoningEnd {
                        id: event_id(),
                        invocation_id: self.inv(),
                        reasoning_id: std::mem::take(&mut self.reasoning_id),
                        summary: None,
                        timestamp: now(),
                    }
                    .into(),
                );
            }
            return (out, false);
        }

        if kind == "response.output_item.done" && item_type != "function_call" && item_type.ends_with("_call") {
            let item_id = item.get("id").and_then(Value::as_str).unwrap_or_default().to_string();
            out.push(self.provider_tool_event(&item_id, item_type, item.clone(), "completed"));
            return (out, false);
        }

        if let Some((tool_type, status)) = provider_tool_status(kind) {
            out.push(self.provider_tool_event(data.get("item_id").and_then(Value::as_str).unwrap_or_default(), &tool_type, data.clone(), &status));
            return (out, false);
        }

        if item_type == "function_call" && kind == "response.output_item.added" {
            let index = data.get("output_index").and_then(Value::as_i64).unwrap_or(self.pending_calls.len() as i64);
            let call = PendingCall {
                id: item.get("id").and_then(Value::as_str).map(str::to_string),
                call_id: item.get("call_id").and_then(Value::as_str).map(str::to_string),
                name: item.get("name").and_then(Value::as_str).map(str::to_string),
                arguments: String::new(),
                reasoning: self.reasoning_items.last().cloned(),
            };
            if let (Some(id), Some(name)) = (call.id.as_ref().filter(|s| !s.is_empty()), call.name.as_ref().filter(|s| !s.is_empty())) {
                out.push(events::ToolInputStart { id: event_id(), invocation_id: self.inv(), tool_id: id.clone(), tool_name: name.clone(), timestamp: now() }.into());
            }
            self.pending_calls.retain(|(i, _)| *i != index);
            self.pending_calls.push((index, call));
            return (out, false);
        }

        if kind == "response.function_call_arguments.delta" {
            let item_id = data.get("item_id").and_then(Value::as_str);
            let invocation_id = self.inv();
            if let Some((_, call)) = self.pending_calls.iter_mut().find(|(_, c)| c.id.as_deref() == item_id) {
                let delta = data.get("delta").and_then(Value::as_str).unwrap_or_default();
                call.arguments.push_str(delta);
                if let (false, Some(id), Some(_)) = (delta.is_empty(), call.id.as_ref().filter(|s| !s.is_empty()), call.name.as_ref().filter(|s| !s.is_empty())) {
                    out.push(events::ToolInputDelta { id: event_id(), invocation_id, tool_id: id.clone(), delta: delta.to_string(), timestamp: now() }.into());
                }
            }
            return (out, false);
        }

        if kind == "response.function_call_arguments.done" {
            let item_id = data.get("item_id").and_then(Value::as_str);
            if let Some((_, call)) = self.pending_calls.iter_mut().find(|(_, c)| c.id.as_deref() == item_id) {
                let arguments = data.get("arguments").and_then(Value::as_str).unwrap_or_default();
                if !arguments.is_empty() {
                    call.arguments = arguments.to_string();
                }
                let tool_call = ToolCall {
                    id: call.id.clone().unwrap_or_default(),
                    name: call.name.clone().unwrap_or_default(),
                    arguments: parse_arguments(&call.arguments),
                    result_id: call.call_id.clone(),
                    reasoning_id: call.reasoning.as_ref().and_then(|(id, _)| id.as_str()).map(str::to_string),
                    reasoning_summary: call.reasoning.as_ref().map(|(_, summary)| summary.clone()),
                    reasoning_encrypted_content: None,
                    thought_signature: None,
                };
                self.tool_calls.push(tool_call.clone());
                out.push(events::ToolCall { id: event_id(), invocation_id: self.inv(), tool_call, timestamp: now() }.into());
            }
            return (out, false);
        }

        if kind == "response.completed" {
            let response = data.get("response").cloned().unwrap_or_else(|| Value::Object(Map::new()));
            if let Some(id) = response.get("id").and_then(Value::as_str) {
                self.response_id = Some(id.to_string());
            }
            self.usage = Some(extract_usage(&response));
            let message_id = self.last_text_message_id.clone().unwrap_or_else(|| self.message_id.clone());
            for citation in extract_citations(output_items(&response)) {
                out.push(events::Citation { id: event_id(), invocation_id: self.inv(), message_id: message_id.clone(), citation, timestamp: now() }.into());
            }
            self.response_data = response;
        }

        (out, false)
    }

    fn provider_tool_event(&self, item_id: &str, kind: &str, data: Value, status: &str) -> StreamEvent {
        events::ProviderToolEvent {
            id: event_id(),
            invocation_id: self.inv(),
            item_id: item_id.to_string(),
            kind: kind.to_string(),
            data,
            status: status.to_string(),
            provider: self.provider.name().to_string(),
            timestamp: now(),
        }
        .into()
    }

    /// The step's response, or `None` when the stream reported an error.
    fn finish(self) -> Option<StepResponse> {
        if self.failed {
            return None;
        }
        let data = self.response_data;
        let model = data.get("model").and_then(Value::as_str).unwrap_or(&self.model).to_string();
        Some(StepResponse {
            continuation_token: self.response_id,
            provider_tool_calls: extract_provider_tool_calls(output_items(&data)),
            ..StepResponse::new(
                self.current_text,
                self.tool_calls,
                extract_finish_reason(&data),
                self.usage.unwrap_or_default(),
                Meta::new(self.provider.name(), model),
            )
        })
    }
}

/// `^response\.([a-z_]+_call)(_code)?\.(.+)$`: a hosted tool's progress event, as the tool
/// type and its status (prefixed `code_` for code events).
fn provider_tool_status(kind: &str) -> Option<(String, String)> {
    let rest = kind.strip_prefix("response.")?;
    let (head, tail) = rest.split_once('.')?;
    if tail.is_empty() || !head.bytes().all(|b| b.is_ascii_lowercase() || b == b'_') {
        return None;
    }
    if let Some(tool) = head.strip_suffix("_code").filter(|t| t.ends_with("_call") && t.len() > "_call".len()) {
        return Some((tool.to_string(), format!("code_{tail}")));
    }
    (head.ends_with("_call") && head.len() > "_call".len()).then(|| (head.to_string(), tail.to_string()))
}

//! Streaming Open Responses steps (OpenAI's `HandlesTextGeneration::processTextStream()` with
//! `OpenResponsesGateway`'s event normalization).

use std::sync::Arc;

use laravel::stream::{BoxStream, StreamExt, TryStreamExt, try_stream};
use serde_json::{Map, Value};

use super::OpenResponsesGateway;
use super::response::{extract_finish_reason, extract_provider_tool_calls, extract_reasoning, extract_usage};
use crate::gateway::http::{FailoverErrors, with_error_handling_streamed};
use crate::gateway::{StepRequest, StepResponse};
use crate::providers::Provider;
use crate::responses::data::{Meta, ToolCall, UrlCitation};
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
    reasoning: Option<Value>,
}

/// Stream one step, classifying failures with `gateway`'s hooks (Laravel Cloud reuses this).
pub(crate) fn stream_step<G: FailoverErrors + Clone + Send + Sync + 'static>(
    gateway: Arc<G>,
    invocation_id: String,
    request: StepRequest,
) -> BoxStream<'static, Result<StepItem, Error>> {
    try_stream! {
        OpenResponsesGateway::require_model(&request)?;
        let mut body = super::request::build_step_body(&request).await?;
        body.insert("stream".into(), true.into());
        let provider = request.provider.clone();
        let http = OpenResponsesGateway::client(&provider, request.timeout)?.post("responses").json(&body);
        let response = with_error_handling_streamed(gateway.as_ref(), provider.name(), http).await?;

        let mut processor = Processor::new(invocation_id, provider, request.model.clone());
        let mut data = json_events(response);
        while let Some(event) = data.try_next().await? {
            let (events, done) = processor.handle(&normalize(event));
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
    response_id: String,
    reasoning_id: String,
    stream_start_emitted: bool,
    text_start_emitted: bool,
    current_text: String,
    tool_calls: Vec<ToolCall>,
    pending_calls: Vec<(i64, PendingCall)>,
    reasoning_items: Vec<Value>,
    response_data: Option<Value>,
    failed: bool,
    streamed_reasoning: bool,
}

impl Processor {
    fn new(invocation_id: String, provider: Arc<Provider>, model: String) -> Self {
        Self {
            invocation_id,
            provider,
            model,
            message_id: event_id(),
            response_id: String::new(),
            reasoning_id: String::new(),
            stream_start_emitted: false,
            text_start_emitted: false,
            current_text: String::new(),
            tool_calls: Vec::new(),
            pending_calls: Vec::new(),
            reasoning_items: Vec::new(),
            response_data: None,
            failed: false,
            streamed_reasoning: false,
        }
    }

    fn inv(&self) -> Option<String> {
        Some(self.invocation_id.clone())
    }

    /// Handle one SSE payload: the events it produces, and whether the stream has ended.
    fn handle(&mut self, data: &Value) -> (Vec<StreamEvent>, bool) {
        let kind = data.get("type").and_then(Value::as_str).unwrap_or_default();
        let mut out: Vec<StreamEvent> = Vec::new();

        if kind == "error" || kind == "response.failed" {
            let error = data.pointer("/response/error").or_else(|| data.get("error")).filter(|e| !e.is_null()).unwrap_or(data);
            let usage = data.pointer("/response/usage").filter(|u| !u.is_null()).map(|_| extract_usage(&data["response"]));
            out.push(
                events::Error {
                    id: event_id(),
                    invocation_id: self.inv(),
                    kind: error.get("code").and_then(Value::as_str).unwrap_or("unknown_error").to_string(),
                    message: error.get("message").and_then(Value::as_str).unwrap_or("Unknown error").to_string(),
                    recoverable: false,
                    metadata: None,
                    usage,
                    timestamp: now(),
                }
                .into(),
            );
            self.failed = true;
            return (out, true);
        }

        if kind == "response.created" && !self.stream_start_emitted {
            self.stream_start_emitted = true;
            self.response_id = data.pointer("/response/id").and_then(Value::as_str).unwrap_or_default().to_string();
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
            self.current_text.push_str(&delta);
            if !delta.is_empty() {
                if !self.text_start_emitted {
                    self.text_start_emitted = true;
                    out.push(events::TextStart { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), timestamp: now() }.into());
                }
                out.push(events::TextDelta { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), delta, timestamp: now() }.into());
            }
            return (out, false);
        }

        if kind == "response.output_text.annotation.added" {
            let annotation = data.get("annotation").cloned().unwrap_or_default();
            if annotation.get("type").and_then(Value::as_str) == Some("url_citation") {
                out.push(
                    events::Citation {
                        id: event_id(),
                        invocation_id: self.inv(),
                        message_id: self.message_id.clone(),
                        citation: UrlCitation {
                            url: annotation.get("url").and_then(Value::as_str).unwrap_or_default().to_string(),
                            title: annotation.get("title").and_then(Value::as_str).map(str::to_string),
                            start_index: annotation.get("start_index").and_then(Value::as_u64),
                            end_index: annotation.get("end_index").and_then(Value::as_u64),
                        },
                        timestamp: now(),
                    }
                    .into(),
                );
            }
            return (out, false);
        }

        if kind == "response.output_text.done" && self.text_start_emitted {
            out.push(events::TextEnd { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), timestamp: now() }.into());
            self.text_start_emitted = false;
            self.message_id = event_id();
            return (out, false);
        }

        if kind == "response.reasoning_summary_text.delta" || kind == "response.reasoning_text.delta" {
            let delta = data.get("delta").and_then(Value::as_str).unwrap_or_default().to_string();
            if !delta.is_empty() {
                self.streamed_reasoning = true;
                if self.reasoning_id.is_empty() {
                    self.reasoning_id = event_id();
                    out.push(events::ReasoningStart { id: event_id(), invocation_id: self.inv(), reasoning_id: self.reasoning_id.clone(), timestamp: now() }.into());
                }
                out.push(
                    events::ReasoningDelta {
                        id: event_id(),
                        invocation_id: self.inv(),
                        reasoning_id: self.reasoning_id.clone(),
                        delta,
                        summary: None,
                        timestamp: now(),
                    }
                    .into(),
                );
            }
            return (out, false);
        }

        let item = data.get("item").cloned().unwrap_or_default();
        let item_type = item.get("type").and_then(Value::as_str).unwrap_or_default();

        if kind == "response.output_item.done" && item_type == "reasoning" {
            let mut reasoning = Map::new();
            reasoning.insert("id".into(), item.get("id").cloned().unwrap_or_default());
            reasoning.insert("summary".into(), item.get("summary").cloned().unwrap_or_else(|| Value::Array(vec![])));
            reasoning.insert("encrypted_content".into(), item.get("encrypted_content").cloned().unwrap_or_default());
            self.reasoning_items.push(Value::Object(reasoning));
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
            out.push(self.provider_tool_event(item.get("id").and_then(Value::as_str).unwrap_or_default(), item_type, item.clone(), "completed"));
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
                let parsed = serde_json::from_str::<Value>(if call.arguments.is_empty() { "{}" } else { &call.arguments })
                    .ok()
                    .and_then(|v| v.as_object().cloned())
                    .unwrap_or_default();
                let reasoning = call.reasoning.as_ref();
                let tool_call = ToolCall {
                    id: call.id.clone().unwrap_or_default(),
                    name: call.name.clone().unwrap_or_default(),
                    arguments: parsed,
                    result_id: call.call_id.clone(),
                    reasoning_id: reasoning.and_then(|r| r.get("id")).and_then(Value::as_str).map(str::to_string),
                    reasoning_summary: reasoning.and_then(|r| r.get("summary")).cloned(),
                    reasoning_encrypted_content: reasoning.and_then(|r| r.get("encrypted_content")).and_then(Value::as_str).map(str::to_string),
                    thought_signature: None,
                };
                self.tool_calls.push(tool_call.clone());
                out.push(events::ToolCall { id: event_id(), invocation_id: self.inv(), tool_call, timestamp: now() }.into());
            }
            return (out, false);
        }

        if kind == "response.completed" || kind == "response.incomplete" {
            let response = data.get("response").cloned().unwrap_or_else(|| Value::Object(Map::new()));
            if let Some(id) = response.get("id").and_then(Value::as_str) {
                self.response_id = id.to_string();
            }
            self.response_data = Some(response);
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

    /// The step's response, or `None` when the stream failed or ended without completing.
    fn finish(self) -> Option<StepResponse> {
        if self.failed {
            return None;
        }
        let data = self.response_data?;
        let output = data.get("output").and_then(Value::as_array).cloned().unwrap_or_default();
        let model = data.get("model").and_then(Value::as_str).unwrap_or(&self.model).to_string();
        // The completed response's reasoning, only when no reasoning deltas were streamed.
        let reasoning = if self.streamed_reasoning { String::new() } else { extract_reasoning(&output) };
        Some(StepResponse {
            continuation_token: Some(self.response_id),
            reasoning,
            replay_blocks: output.iter().filter(|item| item.is_object()).cloned().collect(),
            provider_tool_calls: extract_provider_tool_calls(&output),
            ..StepResponse::new(
                self.current_text,
                self.tool_calls,
                extract_finish_reason(&data),
                extract_usage(&data),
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

/// PHP's `OpenResponsesGateway::parseServerSentEvents()`: Open Responses events in the shapes the
/// OpenAI stream handling expects.
fn normalize(mut data: Value) -> Value {
    let kind = data.get("type").and_then(Value::as_str).unwrap_or_default().to_string();
    if kind == "response.reasoning.delta" {
        data["type"] = "response.reasoning_text.delta".into();
    }
    if kind == "error" || kind == "response.failed" {
        let error = data.pointer("/response/error").filter(|e| !e.is_null()).or_else(|| data.get("error")).cloned().unwrap_or_default();
        let filled = |key: &str| error.get(key).and_then(Value::as_str).filter(|v| !v.is_empty()).map(str::to_string);
        let code = filled("code").or_else(|| filled("type")).unwrap_or_else(|| "unknown_error".into());
        let message = filled("message").unwrap_or_else(|| "Unknown error".into());
        return serde_json::json!({"type": kind, "error": {"code": code, "message": message}});
    }
    data
}

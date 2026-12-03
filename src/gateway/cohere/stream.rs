//! Streaming Cohere Chat API steps (PHP's Cohere `HandlesTextStreaming::processTextStream()`).

use std::sync::Arc;

use laravel::stream::{BoxStream, StreamExt, TryStreamExt, try_stream};
use serde_json::Value;

use super::chat::{build_body, decode_arguments, extract_usage, finish_reason};
use super::CohereGateway;
use crate::gateway::http::with_error_handling_streamed;
use crate::gateway::{StepRequest, StepResponse};
use crate::providers::Provider;
use crate::responses::data::{FinishReason, Meta, TextUsage, ToolCall};
use crate::streaming::events::{self, event_id, now};
use crate::streaming::sse::json_events;
use crate::streaming::{StepItem, StreamEvent};
use crate::Error;

pub(super) fn stream_step(gateway: Arc<CohereGateway>, invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
    try_stream! {
        let mut body = build_body(&request).await?;
        body.insert("stream".into(), true.into());

        let provider = request.provider.clone();
        let http = CohereGateway::client(&provider, request.timeout.unwrap_or(60)).post("/chat").json(&body);
        let response = with_error_handling_streamed(gateway.as_ref(), provider.name(), http).await?;

        let mut processor = Processor::new(invocation_id, provider, request.model.clone());
        yield StepItem::Event(processor.stream_start());
        let mut data = json_events(response);
        while let Some(event) = data.try_next().await? {
            let (events, failed) = processor.handle(&event);
            for event in events {
                yield StepItem::Event(event);
            }
            if failed {
                break;
            }
        }
        let (events, step) = processor.finish();
        for event in events {
            yield StepItem::Event(event);
        }
        yield StepItem::Finished(step);
    }
    .boxed()
}

struct PendingCall {
    index: i64,
    id: String,
    name: String,
    arguments: String,
}

struct Processor {
    invocation_id: String,
    provider: Arc<Provider>,
    model: String,
    message_id: String,
    reasoning_id: Option<String>,
    text_start_emitted: bool,
    text: String,
    pending: Vec<PendingCall>,
    usage: Option<TextUsage>,
    finish_reason: Option<String>,
    failed: bool,
}

impl Processor {
    fn new(invocation_id: String, provider: Arc<Provider>, model: String) -> Self {
        Self {
            invocation_id,
            provider,
            model,
            message_id: event_id(),
            reasoning_id: None,
            text_start_emitted: false,
            text: String::new(),
            pending: Vec::new(),
            usage: None,
            finish_reason: None,
            failed: false,
        }
    }

    fn inv(&self) -> Option<String> {
        Some(self.invocation_id.clone())
    }

    fn stream_start(&self) -> StreamEvent {
        events::StreamStart {
            id: event_id(),
            invocation_id: self.inv(),
            provider: self.provider.name().to_string(),
            model: self.model.clone(),
            metadata: None,
            timestamp: now(),
        }
        .into()
    }

    fn reasoning_end(&mut self, out: &mut Vec<StreamEvent>) {
        if let Some(reasoning_id) = self.reasoning_id.take() {
            out.push(events::ReasoningEnd { id: event_id(), invocation_id: self.inv(), reasoning_id, summary: None, timestamp: now() }.into());
        }
    }

    /// PHP's `StreamsToolInput::toolInputDelta()`.
    fn tool_input_delta(&self, out: &mut Vec<StreamEvent>, id: &str, name: &str, delta: &str) {
        if !delta.is_empty() && !id.is_empty() && !name.is_empty() {
            out.push(events::ToolInputDelta { id: event_id(), invocation_id: self.inv(), tool_id: id.to_string(), delta: delta.to_string(), timestamp: now() }.into());
        }
    }

    fn handle(&mut self, data: &Value) -> (Vec<StreamEvent>, bool) {
        let mut out = Vec::new();
        let null = Value::Null;
        let delta = data.get("delta").unwrap_or(&null);
        let index = data.get("index").and_then(Value::as_i64).unwrap_or(0);

        match data.get("type").and_then(Value::as_str) {
            Some("content-delta") => {
                let thinking = delta.pointer("/message/content/thinking").and_then(Value::as_str).unwrap_or_default().to_string();
                let content = delta.pointer("/message/content/text").and_then(Value::as_str).unwrap_or_default().to_string();

                if !thinking.is_empty() {
                    if self.reasoning_id.is_none() {
                        let reasoning_id = event_id();
                        out.push(events::ReasoningStart { id: event_id(), invocation_id: self.inv(), reasoning_id: reasoning_id.clone(), timestamp: now() }.into());
                        self.reasoning_id = Some(reasoning_id);
                    }
                    let reasoning_id = self.reasoning_id.clone().unwrap_or_default();
                    out.push(
                        events::ReasoningDelta { id: event_id(), invocation_id: self.inv(), reasoning_id, delta: thinking, summary: None, timestamp: now() }
                            .into(),
                    );
                }

                if !content.is_empty() {
                    self.reasoning_end(&mut out);
                    if !self.text_start_emitted {
                        self.text_start_emitted = true;
                        out.push(events::TextStart { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), timestamp: now() }.into());
                    }
                    self.text.push_str(&content);
                    out.push(
                        events::TextDelta { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), delta: content, timestamp: now() }
                            .into(),
                    );
                }
            }
            Some("tool-call-start") => {
                self.reasoning_end(&mut out);
                let call = delta.pointer("/message/tool_calls").unwrap_or(&null);
                let pending = PendingCall {
                    index,
                    id: call.get("id").and_then(Value::as_str).unwrap_or_default().to_string(),
                    name: call.pointer("/function/name").and_then(Value::as_str).unwrap_or_default().to_string(),
                    arguments: call.pointer("/function/arguments").and_then(Value::as_str).unwrap_or_default().to_string(),
                };
                if !pending.id.is_empty() && !pending.name.is_empty() {
                    out.push(
                        events::ToolInputStart {
                            id: event_id(),
                            invocation_id: self.inv(),
                            tool_id: pending.id.clone(),
                            tool_name: pending.name.clone(),
                            timestamp: now(),
                        }
                        .into(),
                    );
                }
                self.tool_input_delta(&mut out, &pending.id, &pending.name, &pending.arguments);
                self.pending.retain(|p| p.index != index);
                self.pending.push(pending);
            }
            Some("tool-call-delta") => {
                let arguments = delta.pointer("/message/tool_calls/function/arguments").and_then(Value::as_str).unwrap_or_default().to_string();
                if let Some(position) = self.pending.iter().position(|p| p.index == index) {
                    self.pending[position].arguments.push_str(&arguments);
                    let (id, name) = (self.pending[position].id.clone(), self.pending[position].name.clone());
                    self.tool_input_delta(&mut out, &id, &name, &arguments);
                }
            }
            Some("message-end") => {
                let error = match delta.get("error") {
                    Some(Value::String(error)) if !error.trim().is_empty() => Some(error.clone()),
                    Some(Value::Null) | None | Some(Value::String(_)) => None,
                    Some(other) => Some(other.to_string()),
                };
                if let Some(message) = error {
                    out.push(
                        events::Error {
                            id: event_id(),
                            invocation_id: self.inv(),
                            kind: delta.get("finish_reason").and_then(Value::as_str).unwrap_or("error").to_lowercase(),
                            message,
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
                self.finish_reason = delta.get("finish_reason").and_then(Value::as_str).map(str::to_string);
                self.usage = Some(extract_usage(delta.get("usage").unwrap_or(&null)));
            }
            _ => {}
        }

        (out, false)
    }

    fn finish(mut self) -> (Vec<StreamEvent>, Option<StepResponse>) {
        let mut out = Vec::new();
        if self.failed {
            return (out, None);
        }
        self.reasoning_end(&mut out);
        if self.text_start_emitted {
            out.push(events::TextEnd { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), timestamp: now() }.into());
        }

        let reason = finish_reason(self.finish_reason.as_deref());
        let mut tool_calls = Vec::new();
        for pending in &self.pending {
            let mut tool_call = ToolCall::new(pending.id.clone(), pending.name.clone(), decode_arguments(&pending.arguments));
            tool_call.result_id = Some(pending.id.clone()).filter(|id| !id.is_empty());
            tool_calls.push(tool_call.clone());

            // PHP's `wasCutOff()`: the length limit cut the input off, so the loop reports it as failed.
            if reason == FinishReason::Length && !is_complete_tool_input(&pending.arguments) {
                continue;
            }
            out.push(events::ToolCall { id: event_id(), invocation_id: self.inv(), tool_call, timestamp: now() }.into());
        }

        let step = StepResponse::new(
            self.text.clone(),
            tool_calls,
            reason,
            self.usage.unwrap_or_default(),
            Meta::new(self.provider.name(), self.model.clone()),
        );
        (out, Some(step))
    }
}

/// PHP's `StreamsToolInput::isCompleteToolInput()`.
fn is_complete_tool_input(input: &str) -> bool {
    input.is_empty() || serde_json::from_str::<serde::de::IgnoredAny>(input).is_ok()
}

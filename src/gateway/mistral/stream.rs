//! Streaming Chat Completions steps (PHP's Mistral `HandlesTextStreaming::processTextStream()`).

use std::sync::Arc;

use laravel::stream::{BoxStream, StreamExt, TryStreamExt, try_stream};
use serde_json::Value;

use super::chat::{build_body, content_text, decode_arguments, extract_usage, finish_reason, thinking};
use super::MistralGateway;
use crate::gateway::http::with_error_handling_streamed;
use crate::gateway::{StepRequest, StepResponse};
use crate::providers::Provider;
use crate::responses::data::{Meta, TextUsage, ToolCall};
use crate::streaming::events::{self, event_id, now};
use crate::streaming::sse::json_events;
use crate::streaming::{StepItem, StreamEvent};
use crate::Error;

pub(super) fn stream_step(gateway: Arc<MistralGateway>, invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
    try_stream! {
        let mut body = build_body(&request).await?;
        body.insert("stream".into(), true.into());
        body.insert("stream_options".into(), serde_json::json!({"include_usage": true}));

        let provider = request.provider.clone();
        let http = MistralGateway::client(&provider, request.timeout).post("chat/completions").json(&body);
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
    stream_start_emitted: bool,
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
            stream_start_emitted: false,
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

    fn reasoning_end(&mut self, out: &mut Vec<StreamEvent>) {
        if let Some(reasoning_id) = self.reasoning_id.take() {
            out.push(events::ReasoningEnd { id: event_id(), invocation_id: self.inv(), reasoning_id, summary: None, timestamp: now() }.into());
        }
    }

    fn handle(&mut self, data: &Value) -> (Vec<StreamEvent>, bool) {
        let mut out = Vec::new();

        if let Some(error) = data.get("error") {
            let kind = match error.get("code") {
                Some(Value::String(code)) => code.clone(),
                Some(Value::Null) | None => "unknown_error".into(),
                Some(other) => other.to_string(),
            };
            out.push(
                events::Error {
                    id: event_id(),
                    invocation_id: self.inv(),
                    kind,
                    message: error.get("message").and_then(Value::as_str).unwrap_or("Unknown error").to_string(),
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

        let Some(choice) = data.pointer("/choices/0") else {
            if data.get("usage").is_some() {
                self.usage = Some(extract_usage(data));
            }
            return (out, false);
        };
        let empty = Value::Object(Default::default());
        let delta = choice.get("delta").unwrap_or(&empty);

        if !self.stream_start_emitted {
            self.stream_start_emitted = true;
            if let Some(model) = data.get("model").and_then(Value::as_str) {
                self.model = model.to_string();
            }
            out.push(
                events::StreamStart {
                    id: event_id(),
                    invocation_id: self.inv(),
                    provider: self.provider.name().to_string(),
                    model: self.model.clone(),
                    metadata: None,
                    timestamp: now(),
                }
                .into(),
            );
        }

        let content = delta.get("content").cloned().unwrap_or_default();
        let thought = thinking(&content, false);
        let text = content_text(&content);

        if !thought.is_empty() {
            if self.reasoning_id.is_none() {
                let reasoning_id = event_id();
                out.push(events::ReasoningStart { id: event_id(), invocation_id: self.inv(), reasoning_id: reasoning_id.clone(), timestamp: now() }.into());
                self.reasoning_id = Some(reasoning_id);
            }
            let reasoning_id = self.reasoning_id.clone().unwrap_or_default();
            out.push(
                events::ReasoningDelta { id: event_id(), invocation_id: self.inv(), reasoning_id, delta: thought, summary: None, timestamp: now() }
                    .into(),
            );
        }

        if self.reasoning_id.is_some() && (!text.is_empty() || delta.get("tool_calls").is_some()) {
            self.reasoning_end(&mut out);
        }

        if !text.is_empty() {
            if !self.text_start_emitted {
                self.text_start_emitted = true;
                out.push(events::TextStart { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), timestamp: now() }.into());
            }
            self.text.push_str(&text);
            out.push(
                events::TextDelta { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), delta: text, timestamp: now() }
                    .into(),
            );
        }

        for call in delta.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
            let index = call.get("index").and_then(Value::as_i64).unwrap_or(0);
            if !self.pending.iter().any(|p| p.index == index) {
                let pending = PendingCall {
                    index,
                    id: call.get("id").and_then(Value::as_str).unwrap_or_default().to_string(),
                    name: call.pointer("/function/name").and_then(Value::as_str).unwrap_or_default().to_string(),
                    arguments: String::new(),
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
                self.pending.push(pending);
            }
            if let Some(arguments) = call.pointer("/function/arguments").and_then(Value::as_str) {
                let invocation_id = self.inv();
                let pending = self.pending.iter_mut().find(|p| p.index == index).expect("the pending call was just added");
                pending.arguments.push_str(arguments);
                if !arguments.is_empty() && !pending.id.is_empty() && !pending.name.is_empty() {
                    out.push(
                        events::ToolInputDelta { id: event_id(), invocation_id, tool_id: pending.id.clone(), delta: arguments.to_string(), timestamp: now() }
                            .into(),
                    );
                }
            }
        }

        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
            self.finish_reason = Some(reason.to_string());
        }
        if data.get("usage").is_some() {
            self.usage = Some(extract_usage(data));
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

        let mut tool_calls = Vec::new();
        if !self.pending.is_empty() && self.finish_reason.as_deref() == Some("tool_calls") {
            for pending in &self.pending {
                let mut tool_call = ToolCall::new(pending.id.clone(), pending.name.clone(), decode_arguments(&pending.arguments));
                tool_call.result_id = Some(pending.id.clone());
                out.push(events::ToolCall { id: event_id(), invocation_id: self.inv(), tool_call: tool_call.clone(), timestamp: now() }.into());
                tool_calls.push(tool_call);
            }
        }

        let step = StepResponse::new(
            self.text.clone(),
            tool_calls,
            finish_reason(self.finish_reason.as_deref().unwrap_or_default()),
            self.usage.unwrap_or_default(),
            Meta::new(self.provider.name(), self.model.clone()),
        );
        (out, Some(step))
    }
}

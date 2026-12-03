//! Streaming Ollama Chat API steps (PHP's Ollama `HandlesTextStreaming`): an NDJSON body, one
//! JSON object per line.

use std::sync::Arc;

use laravel::http::client::StreamedResponse;
use laravel::stream::{BoxStream, StreamExt, TryStreamExt, try_stream};
use serde_json::Value;

use super::chat::{build_body, extract_usage, finish_reason, map_tool_call};
use super::OllamaGateway;
use crate::gateway::http::with_error_handling_streamed;
use crate::gateway::{StepRequest, StepResponse};
use crate::providers::Provider;
use crate::responses::data::{FinishReason, Meta, TextUsage, ToolCall};
use crate::streaming::events::{self, event_id, now};
use crate::streaming::{StepItem, StreamEvent};
use crate::Error;

pub(super) fn stream_step(gateway: Arc<OllamaGateway>, invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
    try_stream! {
        let body = build_body(&request, true).await?;

        let provider = request.provider.clone();
        let http = OllamaGateway::client(&provider, request.timeout).post("api/chat").json(&body);
        let response = with_error_handling_streamed(gateway.as_ref(), provider.name(), http).await?;

        let mut processor = Processor::new(invocation_id, provider, request.model.clone());
        let mut data = ndjson(response);
        while let Some(line) = data.try_next().await? {
            let (events, done) = processor.handle(line);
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

/// PHP's `parseNdjsonStream()`: each non-empty line that decodes as JSON.
fn ndjson(response: StreamedResponse) -> BoxStream<'static, Result<Value, Error>> {
    fn decode(line: &[u8]) -> Option<Value> {
        let line = String::from_utf8_lossy(line);
        let line = line.trim();
        if line.is_empty() {
            return None;
        }
        serde_json::from_str::<Value>(line).ok().filter(|value| !value.is_null())
    }

    try_stream! {
        let mut chunks = response.chunks();
        let mut buffer: Vec<u8> = Vec::new();
        while let Some(chunk) = chunks.try_next().await.map_err(Error::Request)? {
            buffer.extend_from_slice(&chunk);
            while let Some(position) = buffer.iter().position(|byte| *byte == b'\n') {
                let line: Vec<u8> = buffer.drain(..=position).collect();
                if let Some(value) = decode(&line) {
                    yield value;
                }
            }
        }
        if let Some(value) = decode(&buffer) {
            yield value;
        }
    }
    .boxed()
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
    tool_calls: Vec<ToolCall>,
    usage: Option<TextUsage>,
    last: Value,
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
            tool_calls: Vec::new(),
            usage: None,
            last: Value::Null,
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

    fn handle(&mut self, data: Value) -> (Vec<StreamEvent>, bool) {
        let mut out = Vec::new();

        if let Some(error) = data.get("error") {
            let (kind, message) = match error {
                Value::Object(error) => (
                    error.get("code").and_then(Value::as_str).unwrap_or("unknown_error").to_string(),
                    error.get("message").and_then(Value::as_str).unwrap_or("Unknown error").to_string(),
                ),
                Value::String(message) => ("unknown_error".to_string(), message.clone()),
                other => ("unknown_error".to_string(), other.to_string()),
            };
            out.push(
                events::Error {
                    id: event_id(),
                    invocation_id: self.inv(),
                    kind,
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

        if !self.stream_start_emitted {
            self.stream_start_emitted = true;
            out.push(
                events::StreamStart {
                    id: event_id(),
                    invocation_id: self.inv(),
                    provider: self.provider.name().to_string(),
                    model: data.get("model").and_then(Value::as_str).unwrap_or(&self.model).to_string(),
                    metadata: None,
                    timestamp: now(),
                }
                .into(),
            );
        }

        let thinking = data.pointer("/message/thinking").and_then(Value::as_str).unwrap_or_default().to_string();
        let content = data.pointer("/message/content").and_then(Value::as_str).unwrap_or_default().to_string();
        let raw_calls = data.pointer("/message/tool_calls").and_then(Value::as_array).cloned().unwrap_or_default();

        if !thinking.is_empty() {
            if self.reasoning_id.is_none() {
                let reasoning_id = event_id();
                out.push(events::ReasoningStart { id: event_id(), invocation_id: self.inv(), reasoning_id: reasoning_id.clone(), timestamp: now() }.into());
                self.reasoning_id = Some(reasoning_id);
            }
            let reasoning_id = self.reasoning_id.clone().unwrap_or_default();
            out.push(
                events::ReasoningDelta { id: event_id(), invocation_id: self.inv(), reasoning_id, delta: thinking, summary: None, timestamp: now() }.into(),
            );
        }

        if self.reasoning_id.is_some() && (!content.is_empty() || !raw_calls.is_empty()) {
            self.reasoning_end(&mut out);
        }

        if !content.is_empty() {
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

        for call in &raw_calls {
            if call.get("function").is_some_and(Value::is_object) {
                self.tool_calls.push(map_tool_call(call));
            }
        }

        if data.get("prompt_eval_count").is_some_and(|v| !v.is_null()) || data.get("eval_count").is_some_and(|v| !v.is_null()) {
            self.usage = Some(extract_usage(&data));
        }

        if data.get("done").and_then(Value::as_bool).unwrap_or(false) {
            self.last = data;
            return (out, true);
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
        for tool_call in &self.tool_calls {
            out.push(events::ToolCall { id: event_id(), invocation_id: self.inv(), tool_call: tool_call.clone(), timestamp: now() }.into());
        }

        let finish_reason = if self.tool_calls.is_empty() { finish_reason(&self.last) } else { FinishReason::ToolCalls };
        let model = self.last.get("model").and_then(Value::as_str).unwrap_or(&self.model).to_string();
        let step = StepResponse::new(
            self.text.clone(),
            self.tool_calls.clone(),
            finish_reason,
            self.usage.unwrap_or_default(),
            Meta::new(self.provider.name(), model),
        );
        (out, Some(step))
    }
}

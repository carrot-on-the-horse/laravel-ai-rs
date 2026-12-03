//! PHP's `OpenRouter\Concerns\HandlesTextStreaming`: streamed Chat Completions with reasoning
//! details, citations and OpenRouter's in-stream errors.

use std::collections::BTreeMap;
use std::sync::Arc;

use laravel::stream::{BoxStream, StreamExt, TryStreamExt, try_stream};
use serde_json::{Map, Value};

use super::{OpenRouterGateway, citations, detail_text, finish_reason, usage};
use crate::gateway::http::with_error_handling_streamed;
use crate::gateway::openai_compatible::chat::{ChatCompletions, decode_arguments, filled, string};
use crate::gateway::{StepRequest, StepResponse};
use crate::providers::Provider;
use crate::responses::data::{Meta, TextUsage, ToolCall};
use crate::streaming::events::{self, event_id, now};
use crate::streaming::sse::json_events;
use crate::streaming::{StepItem, StreamEvent};
use crate::Error;

/// PHP's `generateStreamStep()` on OpenRouter.
pub(crate) fn stream_step(gateway: Arc<OpenRouterGateway>, invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
    try_stream! {
        let provider = request.provider.clone();
        let mut body = gateway.build_step_body(&request).await?;
        body.insert("stream".into(), true.into());
        if let Some(options) = gateway.stream_options(&provider).filter(filled) {
            body.insert("stream_options".into(), options);
        }
        let http = gateway.client(&provider, request.timeout)?.post("chat/completions").json(&body);
        let response = with_error_handling_streamed(gateway.as_ref(), provider.name(), http).await?;

        let mut stream = OpenRouterStream::new(invocation_id, provider, request.model.clone());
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

struct PendingCall {
    id: String,
    name: String,
    arguments: String,
}

struct OpenRouterStream {
    invocation_id: String,
    provider: Arc<Provider>,
    model: String,
    message_id: String,
    reasoning_id: Option<String>,
    reasoning_details: BTreeMap<i64, Map<String, Value>>,
    stream_start_emitted: bool,
    text_start_emitted: bool,
    current_text: String,
    pending: BTreeMap<i64, PendingCall>,
    usage: Option<TextUsage>,
    finish_reason: Option<String>,
    failed: bool,
}

impl OpenRouterStream {
    fn new(invocation_id: String, provider: Arc<Provider>, model: String) -> Self {
        Self {
            invocation_id,
            provider,
            model,
            message_id: event_id(),
            reasoning_id: None,
            reasoning_details: BTreeMap::new(),
            stream_start_emitted: false,
            text_start_emitted: false,
            current_text: String::new(),
            pending: BTreeMap::new(),
            usage: None,
            finish_reason: None,
            failed: false,
        }
    }

    fn inv(&self) -> Option<String> {
        Some(self.invocation_id.clone())
    }

    fn error(&mut self, kind: String, message: String) -> (Vec<StreamEvent>, bool) {
        self.failed = true;
        let event = events::Error {
            id: event_id(),
            invocation_id: self.inv(),
            kind,
            message,
            recoverable: false,
            metadata: None,
            usage: None,
            timestamp: now(),
        };
        (vec![event.into()], true)
    }

    fn reasoning_end(&mut self, out: &mut Vec<StreamEvent>) {
        if let Some(reasoning_id) = self.reasoning_id.take() {
            out.push(events::ReasoningEnd { id: event_id(), invocation_id: self.inv(), reasoning_id, summary: None, timestamp: now() }.into());
        }
    }

    /// PHP's `mergeReasoningDetails()`: detail fragments merged by index, their text appended.
    fn merge_reasoning_details(&mut self, details: &[Value]) {
        for detail in details {
            let Some(detail) = detail.as_object() else { continue };
            let index = detail.get("index").and_then(Value::as_i64).unwrap_or(self.reasoning_details.len() as i64);
            let Some(merged) = self.reasoning_details.get_mut(&index) else {
                self.reasoning_details.insert(index, detail.clone());
                continue;
            };
            for (key, value) in detail {
                match value {
                    Value::String(text) if matches!(key.as_str(), "text" | "summary" | "data") => {
                        let existing = merged.get(key).map(|v| string(Some(v))).unwrap_or_default();
                        merged.insert(key.clone(), format!("{existing}{text}").into());
                    }
                    Value::Null => {}
                    value => {
                        merged.insert(key.clone(), value.clone());
                    }
                }
            }
        }
    }

    /// Handle one chunk: the events it produces, and whether the stream has ended.
    fn handle(&mut self, data: &Value) -> (Vec<StreamEvent>, bool) {
        let mut out = Vec::new();

        if let Some(error) = data.get("error").filter(|e| !e.is_null()) {
            let text = |key: &str, default: &str| match error.get(key) {
                None | Some(Value::Null) => default.to_string(),
                value => string(value),
            };
            return self.error(text("code", "unknown_error"), text("message", "Unknown error"));
        }

        let Some(choice) = data.pointer("/choices/0").filter(|c| !c.is_null()) else {
            if data.get("usage").is_some_and(|u| !u.is_null()) {
                self.usage = Some(usage(data));
            }
            return (out, false);
        };
        let delta = choice.get("delta").cloned().unwrap_or_default();

        if choice.get("finish_reason").and_then(Value::as_str) == Some("error") {
            let error = choice.get("error").cloned().unwrap_or_default();
            let text = |key: &str, default: &str| match error.get(key) {
                None | Some(Value::Null) => default.to_string(),
                value => string(value),
            };
            return self.error(text("code", "provider_error"), text("message", "An upstream provider error occurred."));
        }

        if !self.stream_start_emitted {
            self.stream_start_emitted = true;
            self.model = data.get("model").and_then(Value::as_str).unwrap_or(&self.model).to_string();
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

        let details: Vec<Value> = delta.get("reasoning_details").and_then(Value::as_array).cloned().unwrap_or_default();
        self.merge_reasoning_details(&details);

        let mut reasoning = string(delta.get("reasoning"));
        if reasoning.is_empty() {
            reasoning = details.iter().map(detail_text).collect();
        }
        if !reasoning.is_empty() {
            if self.reasoning_id.is_none() {
                let reasoning_id = event_id();
                out.push(events::ReasoningStart { id: event_id(), invocation_id: self.inv(), reasoning_id: reasoning_id.clone(), timestamp: now() }.into());
                self.reasoning_id = Some(reasoning_id);
            }
            out.push(
                events::ReasoningDelta {
                    id: event_id(),
                    invocation_id: self.inv(),
                    reasoning_id: self.reasoning_id.clone().unwrap_or_default(),
                    delta: reasoning,
                    summary: None,
                    timestamp: now(),
                }
                .into(),
            );
        }

        let content = delta.get("content").and_then(Value::as_str).filter(|c| !c.is_empty());
        let tool_calls = delta.get("tool_calls").filter(|t| !t.is_null());
        if content.is_some() || tool_calls.is_some() {
            self.reasoning_end(&mut out);
        }

        if let Some(content) = content {
            if !self.text_start_emitted {
                self.text_start_emitted = true;
                out.push(events::TextStart { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), timestamp: now() }.into());
            }
            self.current_text.push_str(content);
            out.push(
                events::TextDelta { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), delta: content.to_string(), timestamp: now() }
                    .into(),
            );
        }

        for call in tool_calls.and_then(Value::as_array).into_iter().flatten() {
            let index = call.get("index").and_then(Value::as_i64).unwrap_or_default();
            if !self.pending.contains_key(&index) {
                let pending = PendingCall { id: string(call.get("id")), name: string(call.pointer("/function/name")), arguments: String::new() };
                if !pending.id.trim().is_empty() && !pending.name.trim().is_empty() {
                    out.push(
                        events::ToolInputStart { id: event_id(), invocation_id: self.inv(), tool_id: pending.id.clone(), tool_name: pending.name.clone(), timestamp: now() }
                            .into(),
                    );
                }
                self.pending.insert(index, pending);
            }
            if let Some(arguments) = call.pointer("/function/arguments").filter(|a| !a.is_null()) {
                let arguments = string(Some(arguments));
                let invocation_id = self.inv();
                let pending = self.pending.get_mut(&index).expect("the pending call was just inserted");
                pending.arguments.push_str(&arguments);
                if !arguments.is_empty() && !pending.id.trim().is_empty() && !pending.name.trim().is_empty() {
                    out.push(events::ToolInputDelta { id: event_id(), invocation_id, tool_id: pending.id.clone(), delta: arguments, timestamp: now() }.into());
                }
            }
        }

        for citation in citations(delta.get("annotations")) {
            out.push(events::Citation { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), citation, timestamp: now() }.into());
        }

        if let Some(reason) = choice.get("finish_reason").filter(|r| !r.is_null()) {
            self.finish_reason = Some(string(Some(reason)));
        }
        if data.get("usage").is_some_and(|u| !u.is_null()) {
            self.usage = Some(usage(data));
        }

        (out, false)
    }

    /// The events that close the stream, and the step's response, or `None` when it failed.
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
        if self.finish_reason.as_deref() == Some("tool_calls") {
            for pending in self.pending.values() {
                let mut call = ToolCall::new(pending.id.clone(), pending.name.clone(), decode_arguments(&pending.arguments));
                call.result_id = Some(pending.id.clone());
                out.push(events::ToolCall { id: event_id(), invocation_id: self.inv(), tool_call: call.clone(), timestamp: now() }.into());
                tool_calls.push(call);
            }
        }

        let response = StepResponse {
            replay_blocks: self.reasoning_details.into_values().map(Value::Object).collect(),
            ..StepResponse::new(
                self.current_text,
                tool_calls,
                finish_reason(self.finish_reason.as_deref().unwrap_or_default()),
                self.usage.unwrap_or_default(),
                Meta::new(self.provider.name(), self.model),
            )
        };
        (out, Some(response))
    }
}

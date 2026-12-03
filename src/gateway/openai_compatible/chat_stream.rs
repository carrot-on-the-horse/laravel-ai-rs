//! Streaming Chat Completions steps (PHP's `HandlesTextStreaming::processTextStream()` in the
//! OpenAI-compatible gateways).

use std::sync::Arc;

use serde_json::{Value, json};

use super::chat::{ChatCompletions, decode_arguments, extract_finish_reason, string};
use crate::gateway::StepResponse;
use crate::providers::Provider;
use crate::responses::data::{FinishReason, Meta, TextUsage, ToolCall};
use crate::streaming::StreamEvent;
use crate::streaming::events::{self, event_id, now};

/// How a provider's stream differs from the generic OpenAI-compatible one.
#[derive(Debug, Clone, Copy)]
pub(crate) struct StreamStyle {
    /// The delta fields that carry reasoning, the first present one winning.
    pub reasoning_fields: &'static [&'static str],
    /// End open reasoning before reading a chunk's reasoning, rather than after it.
    pub end_reasoning_first: bool,
    /// The finish reasons that release the streamed tool calls.
    pub tool_call_finish_reasons: &'static [&'static str],
    /// Report a step that made tool calls as finishing for them, whatever the server said.
    pub tool_calls_finish: bool,
    /// Keep the streamed reasoning as a replay block: `Some(true)` when it is not blank,
    /// `Some(false)` when it is not empty, `None` never.
    pub replay_reasoning: Option<bool>,
    /// Report `executed_tools` deltas as provider tool events.
    pub executed_tools: bool,
}

impl Default for StreamStyle {
    fn default() -> Self {
        Self {
            reasoning_fields: &["reasoning_content", "reasoning"],
            end_reasoning_first: false,
            tool_call_finish_reasons: &["tool_calls", "stop"],
            tool_calls_finish: true,
            replay_reasoning: Some(false),
            executed_tools: false,
        }
    }
}

struct PendingCall {
    id: String,
    name: String,
    arguments: String,
}

pub(crate) struct ChatStream<G> {
    gateway: Arc<G>,
    style: StreamStyle,
    invocation_id: String,
    provider: Arc<Provider>,
    model: String,
    message_id: String,
    reasoning_id: Option<String>,
    stream_start_emitted: bool,
    text_start_emitted: bool,
    current_text: String,
    current_reasoning: String,
    reasoning_field: &'static str,
    pending: Vec<(i64, PendingCall)>,
    usage: Option<TextUsage>,
    finish_reason: Option<String>,
    failed: bool,
}

impl<G: ChatCompletions> ChatStream<G> {
    pub(crate) fn new(gateway: Arc<G>, invocation_id: String, provider: Arc<Provider>, model: String) -> Self {
        let style = gateway.stream_style();
        Self {
            gateway,
            reasoning_field: style.reasoning_fields.last().copied().unwrap_or("reasoning"),
            style,
            invocation_id,
            provider,
            model,
            message_id: event_id(),
            reasoning_id: None,
            stream_start_emitted: false,
            text_start_emitted: false,
            current_text: String::new(),
            current_reasoning: String::new(),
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

    /// Handle one chunk: the events it produces, and whether the stream has ended.
    pub(crate) fn handle(&mut self, data: &Value) -> (Vec<StreamEvent>, bool) {
        let mut out = Vec::new();

        if let Some(error) = data.get("error").filter(|e| !e.is_null()) {
            let text = |key: &str, default: &str| match error.get(key) {
                None | Some(Value::Null) => default.to_string(),
                value => string(value),
            };
            out.push(
                events::Error {
                    id: event_id(),
                    invocation_id: self.inv(),
                    kind: text("code", "unknown_error"),
                    message: text("message", "Unknown error"),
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

        let Some(choice) = data.pointer("/choices/0").filter(|c| !c.is_null()) else {
            if data.get("usage").is_some_and(|u| !u.is_null()) {
                self.usage = Some(self.gateway.extract_usage(data));
            }
            return (out, false);
        };
        let delta = choice.get("delta").cloned().unwrap_or_default();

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

        let content = delta.get("content").and_then(Value::as_str).filter(|c| !c.is_empty());
        let has = |key: &str| delta.get(key).is_some_and(|v| !v.is_null());
        let ends_reasoning = content.is_some() || has("tool_calls") || (self.style.executed_tools && has("executed_tools"));

        if self.style.end_reasoning_first && ends_reasoning {
            self.reasoning_end(&mut out);
        }

        if let Some(field) = self.style.reasoning_fields.iter().copied().find(|field| has(field)) {
            let reasoning = string(delta.get(field));
            if !reasoning.is_empty() {
                self.reasoning_field = field;
                self.current_reasoning.push_str(&reasoning);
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
        }

        if !self.style.end_reasoning_first && ends_reasoning {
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

        for call in delta.get("tool_calls").and_then(Value::as_array).into_iter().flatten() {
            let index = call.get("index").and_then(Value::as_i64).unwrap_or_else(|| self.infer_tool_call_index(call));
            let position = match self.pending.iter().position(|(i, _)| *i == index) {
                Some(position) => position,
                None => {
                    let pending = PendingCall { id: string(call.get("id")), name: string(call.pointer("/function/name")), arguments: String::new() };
                    if !pending.id.trim().is_empty() && !pending.name.trim().is_empty() {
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
                    self.pending.push((index, pending));
                    self.pending.len() - 1
                }
            };
            if let Some(arguments) = call.pointer("/function/arguments").filter(|a| !a.is_null()) {
                let arguments = string(Some(arguments));
                let invocation_id = self.inv();
                let pending = &mut self.pending[position].1;
                pending.arguments.push_str(&arguments);
                if !arguments.is_empty() && !pending.id.trim().is_empty() && !pending.name.trim().is_empty() {
                    out.push(events::ToolInputDelta { id: event_id(), invocation_id, tool_id: pending.id.clone(), delta: arguments, timestamp: now() }.into());
                }
            }
        }

        if self.style.executed_tools {
            for tool in delta.get("executed_tools").and_then(Value::as_array).into_iter().flatten() {
                out.push(
                    events::ProviderToolEvent {
                        id: event_id(),
                        invocation_id: self.inv(),
                        item_id: string(tool.get("index")),
                        kind: match tool.get("name").filter(|n| !n.is_null()) {
                            Some(name) => string(Some(name)),
                            None => string(tool.get("type")),
                        },
                        data: tool.clone(),
                        status: if tool.get("output").is_some_and(|o| !o.is_null()) { "completed" } else { "in_progress" }.into(),
                        provider: self.provider.name().to_string(),
                        timestamp: now(),
                    }
                    .into(),
                );
            }
        }

        if let Some(reason) = choice.get("finish_reason").filter(|r| !r.is_null()) {
            self.finish_reason = Some(string(Some(reason)));
        }
        if data.get("usage").is_some_and(|u| !u.is_null()) {
            self.usage = Some(self.gateway.extract_usage(data));
        }

        (out, false)
    }

    /// PHP's `inferToolCallIndex()`: a new id, or a second name, starts a new call.
    fn infer_tool_call_index(&self, call: &Value) -> i64 {
        let id = call.get("id").filter(|v| !v.is_null());
        let starts_new = match self.pending.last() {
            None => true,
            Some((_, last)) => match id {
                Some(id) => string(Some(id)) != last.id,
                None => call.pointer("/function/name").is_some_and(|n| !n.is_null()) && !last.name.is_empty(),
            },
        };
        match self.pending.last() {
            Some((index, _)) if !starts_new => *index,
            _ => self.pending.len() as i64,
        }
    }

    /// The events that close the stream, and the step's response, or `None` when it failed.
    pub(crate) fn finish(mut self) -> (Vec<StreamEvent>, Option<StepResponse>) {
        let mut out = Vec::new();
        if self.failed {
            return (out, None);
        }

        self.reasoning_end(&mut out);
        if self.text_start_emitted {
            out.push(events::TextEnd { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), timestamp: now() }.into());
        }

        let mut tool_calls = Vec::new();
        let releases = self.finish_reason.as_deref().is_some_and(|reason| self.style.tool_call_finish_reasons.contains(&reason));
        if !self.pending.is_empty() && releases {
            for (_, pending) in &self.pending {
                let mut call = ToolCall::new(pending.id.clone(), pending.name.clone(), decode_arguments(&pending.arguments));
                call.result_id = Some(pending.id.clone());
                out.push(events::ToolCall { id: event_id(), invocation_id: self.inv(), tool_call: call.clone(), timestamp: now() }.into());
                tool_calls.push(call);
            }
        }

        let finish_reason = if self.style.tool_calls_finish && !tool_calls.is_empty() {
            FinishReason::ToolCalls
        } else {
            extract_finish_reason(&json!({"finish_reason": self.finish_reason.clone().unwrap_or_default()}))
        };
        let replay = match self.style.replay_reasoning {
            Some(true) => !self.current_reasoning.trim().is_empty(),
            Some(false) => !self.current_reasoning.is_empty(),
            None => false,
        };

        let response = StepResponse {
            replay_blocks: if replay { vec![json!({"type": "reasoning", self.reasoning_field: self.current_reasoning})] } else { Vec::new() },
            ..StepResponse::new(self.current_text, tool_calls, finish_reason, self.usage.unwrap_or_default(), Meta::new(self.provider.name(), self.model))
        };
        (out, Some(response))
    }
}

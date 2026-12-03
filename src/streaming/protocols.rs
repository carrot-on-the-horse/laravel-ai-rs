//! Stream protocols: how a streamed agent response is written to an HTTP client (PHP's
//! `StreamProtocol`, `VercelDataProtocol` and `AgentUserInteractionProtocol`).

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value, json};

use super::StreamableAgentResponse;
use super::events::StreamEvent;
use crate::Error;
use crate::responses::data::TextUsage;

/// Turns a response's events into the JSON parts a client protocol sends, one `data:` frame
/// each. Implement it for a protocol of your own and pass it to
/// [`StreamableAgentResponse::using_protocol`].
pub trait StreamProtocol: Send + 'static {
    /// Reset the protocol before it renders `response`.
    fn begin(&mut self, response: &StreamableAgentResponse);

    /// The parts that represent one event.
    fn parts(&mut self, event: &StreamEvent, response: &StreamableAgentResponse) -> Vec<Value>;

    /// The parts that end a stream that ran to its end.
    fn finish(&mut self, response: &StreamableAgentResponse) -> Vec<Value>;

    /// The parts that end a stream an error interrupted, unless an error part was already sent.
    fn masked_error_parts(&mut self, error: &Error, response: &StreamableAgentResponse) -> Vec<Value>;

    /// Whether the protocol already sent an error part.
    fn errored(&self) -> bool;

    /// The response headers, besides the `text/event-stream` content type.
    fn headers(&self) -> Vec<(&'static str, &'static str)> {
        vec![("cache-control", "no-cache, no-transform")]
    }

    /// The raw frame that ends the stream, if any.
    fn terminator(&self) -> Option<&'static str> {
        None
    }
}

/// A part as a server-sent event frame.
pub(crate) fn encode(part: &Value) -> String {
    format!("data: {}\n\n", json(part))
}

fn json(value: &Value) -> String {
    serde_json::to_string(value).unwrap_or_default()
}

/// An object's arguments as JSON text, `{}` when empty.
fn arguments_json(arguments: &Map<String, Value>) -> String {
    json(&Value::Object(arguments.clone()))
}

/// PHP's `Arr::whereNotNull()` for an object.
fn without_nulls(value: Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(map.into_iter().filter(|(_, v)| !v.is_null()).collect()),
        other => other,
    }
}

/// The Vercel AI SDK UI message stream protocol (v1).
///
/// See: <https://ai-sdk.dev/docs/ai-sdk-ui/stream-protocol>
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VercelDataProtocol {
    message_id: Option<String>,
    invocation_id: Option<String>,
    started: bool,
    errored: bool,
    tool_calls: HashSet<String>,
    reason: Option<String>,
    usage: TextUsage,
}

impl VercelDataProtocol {
    /// `message_id` is the client's assistant message the response continues, if any.
    pub fn new(message_id: Option<String>) -> Self {
        Self { message_id, ..Self::default() }
    }

    pub fn message_id(&self) -> Option<&str> {
        self.message_id.as_deref()
    }

    /// The part, preceded by the start parts when the stream hasn't started yet.
    fn part(&mut self, mut part: Value) -> Vec<Value> {
        if part["type"] == "start" {
            self.started = true;
            if let Some(id) = &self.message_id {
                part["messageId"] = id.clone().into();
            }
            return vec![part, json!({"type": "start-step"})];
        }
        let mut parts = Vec::new();
        if !self.started {
            parts = self.part(json!({"type": "start", "messageId": self.invocation_id}));
        }
        parts.push(part);
        parts
    }

    fn map_event(&self, event: &StreamEvent) -> Option<Value> {
        Some(match event {
            StreamEvent::StreamStart(e) => json!({"type": "start", "messageId": e.id}),
            StreamEvent::TextStart(e) => json!({"type": "text-start", "id": e.message_id}),
            StreamEvent::TextDelta(e) => json!({"type": "text-delta", "id": e.message_id, "delta": e.delta}),
            StreamEvent::TextEnd(e) => json!({"type": "text-end", "id": e.message_id}),
            StreamEvent::ReasoningStart(e) => json!({"type": "reasoning-start", "id": e.reasoning_id}),
            StreamEvent::ReasoningDelta(e) => json!({"type": "reasoning-delta", "id": e.reasoning_id, "delta": e.delta}),
            StreamEvent::ReasoningEnd(e) => json!({"type": "reasoning-end", "id": e.reasoning_id}),
            StreamEvent::ToolInputStart(e) => json!({"type": "tool-input-start", "toolCallId": e.tool_id, "toolName": e.tool_name}),
            StreamEvent::ToolInputDelta(e) => json!({"type": "tool-input-delta", "toolCallId": e.tool_id, "inputTextDelta": e.delta}),
            StreamEvent::ToolInputError(e) => json!({
                "type": "tool-input-error",
                "toolCallId": e.tool_id,
                "toolName": e.tool_name,
                "input": e.input,
                "errorText": e.error,
            }),
            StreamEvent::ToolCall(e) => json!({
                "type": "tool-input-available",
                "toolCallId": e.tool_call.id,
                "toolName": e.tool_call.name,
                "input": e.tool_call.arguments,
            }),
            StreamEvent::ToolResult(e) if e.denied => json!({"type": "tool-output-denied", "toolCallId": e.tool_result.id}),
            StreamEvent::ToolResult(e) if !e.successful => json!({
                "type": "tool-output-error",
                "toolCallId": e.tool_result.id,
                "errorText": e.error.clone().unwrap_or_else(|| "The tool call failed.".into()),
            }),
            StreamEvent::ToolResult(e) => {
                let mut part = json!({"type": "tool-output-available", "toolCallId": e.tool_result.id, "output": e.tool_result.result});
                if e.preliminary {
                    part["preliminary"] = true.into();
                }
                part
            }
            StreamEvent::Citation(e) => without_nulls(json!({
                "type": "source-url",
                "sourceId": e.citation.url,
                "url": e.citation.url,
                "title": e.citation.title,
            })),
            StreamEvent::Error(e) => json!({"type": "error", "errorText": e.message}),
            StreamEvent::ProviderToolEvent(e) => json!({
                "type": "custom",
                "kind": format!("{}.{}", e.provider, e.kind),
                "providerMetadata": {e.provider.clone(): {"itemId": e.item_id, "status": e.status, "data": e.data}},
            }),
            StreamEvent::StreamEnd(_) | StreamEvent::ToolApprovalRequest(_) => return None,
        })
    }

    fn finish_part(reason: &str, usage: &TextUsage) -> Value {
        let reason = match reason {
            "stop" => "stop",
            "tool_calls" => "tool-calls",
            "length" => "length",
            "content_filter" => "content-filter",
            "error" => "error",
            _ => "other",
        };
        json!({
            "type": "finish",
            "finishReason": reason,
            "messageMetadata": {"usage": {
                "inputTokens": usage.input_tokens,
                "outputTokens": usage.output_tokens,
                "totalTokens": usage.total_tokens(),
                "reasoningTokens": usage.reasoning_tokens,
                "cachedInputTokens": usage.cache_read_input_tokens,
            }},
        })
    }
}

impl StreamProtocol for VercelDataProtocol {
    fn begin(&mut self, response: &StreamableAgentResponse) {
        *self = Self::new(self.message_id.take());
        self.invocation_id = Some(response.invocation_id.clone());
    }

    fn parts(&mut self, event: &StreamEvent, _response: &StreamableAgentResponse) -> Vec<Value> {
        // One start part, then each later provider step wrapped in step parts...
        if matches!(event, StreamEvent::StreamStart(_)) && self.started {
            return vec![json!({"type": "finish-step"}), json!({"type": "start-step"})];
        }
        match event {
            StreamEvent::ToolCall(e) => {
                self.tool_calls.insert(e.tool_call.id.clone());
            }
            StreamEvent::Error(_) => self.errored = true,
            // A result without a local call is valid only when continuing the client message that holds the call...
            StreamEvent::ToolResult(e) if !self.tool_calls.contains(&e.tool_result.id) && self.message_id.is_none() => {
                return Vec::new();
            }
            StreamEvent::ToolApprovalRequest(e) => {
                let mut parts = Vec::new();
                for approval in &e.pending_approvals {
                    parts.extend(self.part(json!({
                        "type": "tool-approval-request",
                        "toolCallId": approval.id,
                        "approvalId": approval.id,
                        "reason": approval.reason,
                    })));
                }
                return parts;
            }
            // Hold the finish reason and the usage of every step for the terminal finish part...
            StreamEvent::StreamEnd(e) => {
                self.reason = Some(e.reason.clone());
                self.usage = self.usage.add(&e.usage);
                return Vec::new();
            }
            _ => {}
        }
        match self.map_event(event) {
            Some(part) => self.part(part),
            None => Vec::new(),
        }
    }

    fn finish(&mut self, _response: &StreamableAgentResponse) -> Vec<Value> {
        if !self.started || self.errored {
            return Vec::new();
        }
        let mut parts = vec![json!({"type": "finish-step"})];
        if let Some(reason) = &self.reason {
            parts.push(Self::finish_part(reason, &self.usage));
        }
        parts
    }

    fn masked_error_parts(&mut self, _error: &Error, _response: &StreamableAgentResponse) -> Vec<Value> {
        self.part(json!({"type": "error", "errorText": "An error occurred."}))
    }

    fn errored(&self) -> bool {
        self.errored
    }

    fn headers(&self) -> Vec<(&'static str, &'static str)> {
        vec![("cache-control", "no-cache, no-transform"), ("x-vercel-ai-ui-message-stream", "v1")]
    }

    fn terminator(&self) -> Option<&'static str> {
        Some("data: [DONE]\n\n")
    }
}

/// The Agent User Interaction (AG-UI) protocol.
///
/// See: <https://docs.ag-ui.com/concepts/events>
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AgentUserInteractionProtocol {
    thread_id: Option<String>,
    run_id: Option<String>,
    started: bool,
    errored: bool,
    finished: bool,
    step: u32,
    /// Whether each tool call whose input is streaming has streamed any arguments, by id.
    streaming_tool_calls: HashMap<String, bool>,
    usage: Option<TextUsage>,
    reason: Option<String>,
    provider: Option<String>,
    model: Option<String>,
}

impl AgentUserInteractionProtocol {
    pub fn new(thread_id: Option<String>, run_id: Option<String>) -> Self {
        Self { thread_id, run_id, ..Self::default() }
    }

    pub fn thread_id(&self) -> Option<&str> {
        self.thread_id.as_deref()
    }

    pub fn run_id(&self) -> Option<&str> {
        self.run_id.as_deref()
    }

    fn begin_run(&mut self, response: &StreamableAgentResponse) -> Vec<Value> {
        self.started = true;
        // Resolved on first emission, so a conversation id known by then is adopted...
        if self.thread_id.is_none() {
            self.thread_id = Some(response.conversation_id.clone().unwrap_or_else(crate::support::uuid));
        }
        vec![json!({"type": "RUN_STARTED", "threadId": self.thread_id, "runId": self.run_id}), self.start_next_step()]
    }

    fn part(&mut self, part: Value, response: &StreamableAgentResponse) -> Vec<Value> {
        let mut parts = if self.started { Vec::new() } else { self.begin_run(response) };
        parts.push(part);
        parts
    }

    fn start_next_step(&mut self) -> Value {
        self.step += 1;
        json!({"type": "STEP_STARTED", "stepName": self.step.to_string()})
    }

    fn step_finished(&self) -> Value {
        json!({"type": "STEP_FINISHED", "stepName": self.step.to_string()})
    }

    fn run_finished(&self, attributes: Map<String, Value>, response: &StreamableAgentResponse) -> Value {
        let mut ids = Map::new();
        if let Some(id) = &response.assistant_message_id {
            ids.insert("messageId".into(), id.clone().into());
        }
        if let Some(id) = &response.user_message_id {
            ids.insert("userMessageId".into(), id.clone().into());
        }
        let mut part = Map::new();
        part.insert("type".into(), "RUN_FINISHED".into());
        part.insert("threadId".into(), self.thread_id.clone().into());
        part.insert("runId".into(), self.run_id.clone().into());
        part.extend(ids.clone());
        let metadata = attributes.get("metadata").and_then(Value::as_object).cloned();
        part.extend(attributes);
        if !ids.is_empty() {
            let mut metadata = metadata.unwrap_or_default();
            metadata.extend(ids);
            part.insert("metadata".into(), Value::Object(metadata));
        }
        Value::Object(part)
    }

    fn completion_attributes(&self) -> Map<String, Value> {
        let mut attributes = Map::new();
        if let Some(usage) = &self.usage {
            let usage = without_nulls(json!({
                "provider": self.provider,
                "model": self.model,
                "inputTokens": usage.input_tokens,
                "outputTokens": usage.output_tokens,
                "totalTokens": usage.total_tokens(),
                "reasoningTokens": usage.reasoning_tokens,
                "cachedInputTokens": usage.cache_read_input_tokens,
            }));
            attributes.insert("usage".into(), json!([usage]));
        }
        if let Some(reason) = &self.reason {
            attributes.insert("metadata".into(), json!({"finishReason": reason}));
        }
        attributes
    }

    fn tool_call_parts(&mut self, call: &crate::responses::data::ToolCall) -> Vec<Value> {
        let args = json!({"type": "TOOL_CALL_ARGS", "toolCallId": call.id, "delta": arguments_json(&call.arguments)});
        let end = json!({"type": "TOOL_CALL_END", "toolCallId": call.id});
        match self.streaming_tool_calls.remove(&call.id) {
            None => vec![json!({"type": "TOOL_CALL_START", "toolCallId": call.id, "toolCallName": call.name}), args, end],
            // The start and the streamed arguments were already sent...
            Some(true) => vec![end],
            Some(false) => vec![args, end],
        }
    }

    fn map_event(&mut self, event: &StreamEvent) -> Vec<Value> {
        match event {
            StreamEvent::TextStart(e) => vec![json!({"type": "TEXT_MESSAGE_START", "messageId": e.message_id, "role": "assistant"})],
            StreamEvent::TextDelta(e) => vec![json!({"type": "TEXT_MESSAGE_CONTENT", "messageId": e.message_id, "delta": e.delta})],
            StreamEvent::TextEnd(e) => vec![json!({"type": "TEXT_MESSAGE_END", "messageId": e.message_id})],
            StreamEvent::ReasoningStart(e) => vec![
                json!({"type": "REASONING_START", "messageId": e.reasoning_id}),
                json!({"type": "REASONING_MESSAGE_START", "messageId": e.reasoning_id, "role": "reasoning"}),
            ],
            StreamEvent::ReasoningDelta(e) => {
                vec![json!({"type": "REASONING_MESSAGE_CONTENT", "messageId": e.reasoning_id, "delta": e.delta})]
            }
            StreamEvent::ReasoningEnd(e) => vec![
                json!({"type": "REASONING_MESSAGE_END", "messageId": e.reasoning_id}),
                json!({"type": "REASONING_END", "messageId": e.reasoning_id}),
            ],
            StreamEvent::ToolInputStart(e) => {
                self.streaming_tool_calls.insert(e.tool_id.clone(), false);
                vec![json!({"type": "TOOL_CALL_START", "toolCallId": e.tool_id, "toolCallName": e.tool_name})]
            }
            StreamEvent::ToolInputDelta(e) => {
                self.streaming_tool_calls.insert(e.tool_id.clone(), true);
                vec![json!({"type": "TOOL_CALL_ARGS", "toolCallId": e.tool_id, "delta": e.delta})]
            }
            StreamEvent::ToolInputError(e) => {
                if self.streaming_tool_calls.remove(&e.tool_id).is_none() {
                    return Vec::new();
                }
                // The result keeps a client from running a call whose arguments were cut off...
                vec![
                    json!({"type": "TOOL_CALL_END", "toolCallId": e.tool_id}),
                    json!({
                        "type": "TOOL_CALL_RESULT",
                        "messageId": e.id,
                        "toolCallId": e.tool_id,
                        "content": e.error,
                        "role": "tool",
                        "metadata": {"error": e.error},
                    }),
                ]
            }
            StreamEvent::ToolCall(e) => self.tool_call_parts(&e.tool_call),
            StreamEvent::ToolResult(e) if e.preliminary => vec![json!({
                "type": "ACTIVITY_SNAPSHOT",
                "messageId": e.tool_result.id,
                "activityType": "TOOL_OUTPUT",
                "content": {"toolName": e.tool_result.name, "output": e.tool_result.result},
            })],
            StreamEvent::ToolResult(e) => {
                let content = if !e.successful {
                    e.error.clone().unwrap_or_else(|| "The tool call failed.".into())
                } else {
                    match &e.tool_result.result {
                        Value::String(text) => text.clone(),
                        other => json(other),
                    }
                };
                let mut part = json!({
                    "type": "TOOL_CALL_RESULT",
                    "messageId": e.tool_result.result_id.clone().unwrap_or_else(|| e.id.clone()),
                    "toolCallId": e.tool_result.id,
                    "content": content,
                    "role": "tool",
                });
                // Reported as metadata, since the AG-UI tool result has no outcome field...
                if !e.successful {
                    part["metadata"] = without_nulls(json!({"error": content, "denied": e.denied.then_some(true)}));
                }
                vec![part]
            }
            StreamEvent::Error(e) => vec![json!({"type": "RUN_ERROR", "message": e.message, "code": e.kind})],
            StreamEvent::Citation(e) => vec![json!({
                "type": "CUSTOM",
                "name": "citation",
                "value": without_nulls(json!({"url": e.citation.url, "title": e.citation.title})),
            })],
            StreamEvent::ProviderToolEvent(e) => vec![json!({
                "type": "CUSTOM",
                "name": "provider-tool",
                "value": {"provider": e.provider, "itemId": e.item_id, "type": e.kind, "data": e.data, "status": e.status},
            })],
            _ => Vec::new(),
        }
    }
}

impl StreamProtocol for AgentUserInteractionProtocol {
    fn begin(&mut self, response: &StreamableAgentResponse) {
        *self = Self::new(self.thread_id.take(), self.run_id.take());
        if self.run_id.is_none() {
            self.run_id = Some(response.invocation_id.clone());
        }
    }

    fn parts(&mut self, event: &StreamEvent, response: &StreamableAgentResponse) -> Vec<Value> {
        if self.finished {
            return Vec::new();
        }
        match event {
            StreamEvent::StreamStart(e) => {
                self.provider = Some(e.provider.clone());
                self.model = Some(e.model.clone());
                return if self.started {
                    let finished = self.step_finished();
                    vec![finished, self.start_next_step()]
                } else {
                    self.begin_run(response)
                };
            }
            // The terminal error ends the run, so anything streamed afterwards is dropped...
            StreamEvent::Error(_) => {
                self.errored = true;
                self.finished = true;
            }
            // The run pauses on approvals, so it finishes with the outcome the client resumes from...
            StreamEvent::ToolApprovalRequest(e) => {
                let mut parts = if self.started { Vec::new() } else { self.begin_run(response) };
                parts.push(self.step_finished());
                let interrupts: Vec<Value> = e
                    .pending_approvals
                    .iter()
                    .map(|a| crate::agent_user_interaction::interrupt(&a.id, a.reason.as_deref(), Some(&a.tool), &a.arguments))
                    .collect();
                let mut attributes = Map::new();
                attributes.insert("outcome".into(), json!({"type": "interrupt", "interrupts": interrupts}));
                parts.push(self.run_finished(attributes, response));
                self.finished = true;
                return parts;
            }
            // Hold each step's usage and reason for the terminal run finished event...
            StreamEvent::StreamEnd(e) => {
                self.usage = Some(self.usage.unwrap_or_default().add(&e.usage));
                self.reason = Some(e.reason.clone());
                return Vec::new();
            }
            _ => {}
        }
        let mut parts = Vec::new();
        for part in self.map_event(event) {
            parts.extend(self.part(part, response));
        }
        parts
    }

    fn finish(&mut self, response: &StreamableAgentResponse) -> Vec<Value> {
        if !self.started || self.errored || self.finished {
            return Vec::new();
        }
        vec![self.step_finished(), self.run_finished(self.completion_attributes(), response)]
    }

    fn masked_error_parts(&mut self, error: &Error, response: &StreamableAgentResponse) -> Vec<Value> {
        // An interrupt outcome already ended the run, so an error would follow a terminal event...
        if self.finished {
            return Vec::new();
        }
        // The mismatch message is the one the 409 returns, so it is safe to surface...
        if let Error::ApprovalMismatch { message, .. } = error {
            return self.part(json!({"type": "RUN_ERROR", "message": message, "code": "approval_mismatch"}), response);
        }
        self.part(json!({"type": "RUN_ERROR", "message": "An error occurred."}), response)
    }

    fn errored(&self) -> bool {
        self.errored
    }
}

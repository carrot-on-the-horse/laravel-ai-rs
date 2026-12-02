//! Stream events (PHP's `Laravel\Ai\Streaming\Events`). Each event is a struct; [`StreamEvent`]
//! is the enum a stream yields.

use serde_json::{Value, json};

use crate::approvals::PendingApproval;
use crate::gateway::text_loop::join_reasoning;
use crate::responses::data::{self, Step, TextUsage, UrlCitation};

/// A new event id (PHP's lowercase UUIDv7).
pub fn event_id() -> String {
    crate::support::uuid()
}

/// The current Unix time in seconds (PHP's `time()`).
pub fn now() -> i64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

macro_rules! events {
    ($($name:ident { $($field:ident : $ty:ty),* $(,)? })*) => {
        $(
            #[derive(Debug, Clone, PartialEq)]
            pub struct $name {
                pub id: String,
                pub invocation_id: Option<String>,
                $(pub $field: $ty,)*
                pub timestamp: i64,
            }
        )*

        /// One event of a streamed agent run.
        #[derive(Debug, Clone, PartialEq)]
        pub enum StreamEvent {
            $($name($name),)*
        }

        $(
            impl From<$name> for StreamEvent {
                fn from(event: $name) -> Self {
                    StreamEvent::$name(event)
                }
            }
        )*

        impl StreamEvent {
            pub fn id(&self) -> &str {
                match self { $(StreamEvent::$name(e) => &e.id,)* }
            }

            pub fn invocation_id(&self) -> Option<&str> {
                match self { $(StreamEvent::$name(e) => e.invocation_id.as_deref(),)* }
            }

            pub fn timestamp(&self) -> i64 {
                match self { $(StreamEvent::$name(e) => e.timestamp,)* }
            }

            /// PHP's `withInvocationId()`.
            pub fn with_invocation_id(mut self, id: impl Into<String>) -> Self {
                let id = Some(id.into());
                match &mut self { $(StreamEvent::$name(e) => e.invocation_id = id,)* }
                self
            }
        }
    };
}

events! {
    StreamStart { provider: String, model: String, metadata: Option<Value> }
    StreamEnd { reason: String, usage: TextUsage, steps: Vec<Step> }
    TextStart { message_id: String }
    TextDelta { message_id: String, delta: String }
    TextEnd { message_id: String }
    ReasoningStart { reasoning_id: String }
    ReasoningDelta { reasoning_id: String, delta: String, summary: Option<Value> }
    ReasoningEnd { reasoning_id: String, summary: Option<Value> }
    ToolInputStart { tool_id: String, tool_name: String }
    ToolInputDelta { tool_id: String, delta: String }
    ToolInputError { tool_id: String, tool_name: String, input: String, error: String }
    ToolCall { tool_call: data::ToolCall }
    ToolResult { tool_result: data::ToolResult, successful: bool, error: Option<String>, denied: bool, preliminary: bool }
    ToolApprovalRequest { pending_approvals: Vec<PendingApproval>, steps: Vec<Step> }
    Citation { message_id: String, citation: UrlCitation }
    ProviderToolEvent { item_id: String, kind: String, data: Value, status: String, provider: String }
    Error { kind: String, message: String, recoverable: bool, metadata: Option<Value>, usage: Option<TextUsage> }
}

fn base(id: &str, invocation_id: &Option<String>) -> serde_json::Map<String, Value> {
    let mut map = serde_json::Map::new();
    map.insert("id".into(), id.into());
    map.insert("invocation_id".into(), invocation_id.clone().map_or(Value::Null, Value::String));
    map
}

impl StreamEvent {
    /// PHP's `type()`.
    pub fn kind(&self) -> &str {
        match self {
            StreamEvent::StreamStart(_) => "stream_start",
            StreamEvent::StreamEnd(_) => "stream_end",
            StreamEvent::TextStart(_) => "text_start",
            StreamEvent::TextDelta(_) => "text_delta",
            StreamEvent::TextEnd(_) => "text_end",
            StreamEvent::ReasoningStart(_) => "reasoning_start",
            StreamEvent::ReasoningDelta(_) => "reasoning_delta",
            StreamEvent::ReasoningEnd(_) => "reasoning_end",
            StreamEvent::ToolInputStart(_) => "tool_input_start",
            StreamEvent::ToolInputDelta(_) => "tool_input_delta",
            StreamEvent::ToolInputError(_) => "tool_input_error",
            StreamEvent::ToolCall(_) => "tool_call",
            StreamEvent::ToolResult(_) => "tool_result",
            StreamEvent::ToolApprovalRequest(_) => "tool_approval_request",
            StreamEvent::Citation(_) => "citation",
            StreamEvent::ProviderToolEvent(e) => &e.kind,
            StreamEvent::Error(e) => &e.kind,
        }
    }

    /// PHP's `toArray()`.
    pub fn to_value(&self) -> Value {
        let mut map;
        macro_rules! put {
            ($($key:literal => $value:expr),* $(,)?) => {{ $(map.insert($key.into(), json!($value));)* }};
        }
        match self {
            StreamEvent::StreamStart(e) => {
                map = base(&e.id, &e.invocation_id);
                put!("type" => "stream_start", "provider" => e.provider, "model" => e.model, "timestamp" => e.timestamp, "metadata" => e.metadata);
            }
            StreamEvent::StreamEnd(e) => {
                map = base(&e.id, &e.invocation_id);
                put!("type" => "stream_end", "reason" => e.reason, "usage" => e.usage.to_value(), "timestamp" => e.timestamp);
            }
            StreamEvent::TextStart(e) => {
                map = base(&e.id, &e.invocation_id);
                put!("type" => "text_start", "message_id" => e.message_id, "timestamp" => e.timestamp);
            }
            StreamEvent::TextDelta(e) => {
                map = base(&e.id, &e.invocation_id);
                put!("type" => "text_delta", "message_id" => e.message_id, "delta" => e.delta, "timestamp" => e.timestamp);
            }
            StreamEvent::TextEnd(e) => {
                map = base(&e.id, &e.invocation_id);
                put!("type" => "text_end", "message_id" => e.message_id, "timestamp" => e.timestamp);
            }
            StreamEvent::ReasoningStart(e) => {
                map = base(&e.id, &e.invocation_id);
                put!("type" => "reasoning_start", "reasoning_id" => e.reasoning_id, "timestamp" => e.timestamp);
            }
            StreamEvent::ReasoningDelta(e) => {
                map = base(&e.id, &e.invocation_id);
                put!("type" => "reasoning_delta", "reasoning_id" => e.reasoning_id, "delta" => e.delta, "timestamp" => e.timestamp, "summary" => e.summary);
            }
            StreamEvent::ReasoningEnd(e) => {
                map = base(&e.id, &e.invocation_id);
                put!("type" => "reasoning_end", "reasoning_id" => e.reasoning_id, "timestamp" => e.timestamp, "summary" => e.summary);
            }
            StreamEvent::ToolInputStart(e) => {
                map = base(&e.id, &e.invocation_id);
                put!("type" => "tool_input_start", "tool_id" => e.tool_id, "tool_name" => e.tool_name, "timestamp" => e.timestamp);
            }
            StreamEvent::ToolInputDelta(e) => {
                map = base(&e.id, &e.invocation_id);
                put!("type" => "tool_input_delta", "tool_id" => e.tool_id, "delta" => e.delta, "timestamp" => e.timestamp);
            }
            StreamEvent::ToolInputError(e) => {
                map = base(&e.id, &e.invocation_id);
                put!("type" => "tool_input_error", "tool_id" => e.tool_id, "tool_name" => e.tool_name, "input" => e.input, "error" => e.error, "timestamp" => e.timestamp);
            }
            StreamEvent::ToolCall(e) => {
                map = base(&e.id, &e.invocation_id);
                put!(
                    "type" => "tool_call",
                    "tool_id" => e.tool_call.id,
                    "tool_name" => e.tool_call.name,
                    "arguments" => e.tool_call.arguments,
                    "reasoning_id" => e.tool_call.reasoning_id,
                    "timestamp" => e.timestamp,
                );
            }
            StreamEvent::ToolResult(e) => {
                map = base(&e.id, &e.invocation_id);
                put!(
                    "type" => "tool_result",
                    "tool_id" => e.tool_result.id,
                    "tool_name" => e.tool_result.name,
                    "result" => e.tool_result.result,
                    "successful" => e.successful,
                    "error" => e.error,
                    "denied" => e.denied,
                );
                if e.preliminary {
                    put!("preliminary" => true);
                }
                put!("timestamp" => e.timestamp);
            }
            StreamEvent::ToolApprovalRequest(e) => {
                map = base(&e.id, &e.invocation_id);
                let approvals: Vec<Value> = e.pending_approvals.iter().map(PendingApproval::to_value).collect();
                put!("type" => "tool_approval_request", "approvals" => approvals, "timestamp" => e.timestamp);
            }
            StreamEvent::Citation(e) => {
                map = base(&e.id, &e.invocation_id);
                put!(
                    "type" => "citation",
                    "message_id" => e.message_id,
                    "citation" => json!({"title": e.citation.title, "url": e.citation.url}),
                    "timestamp" => e.timestamp,
                );
            }
            StreamEvent::ProviderToolEvent(e) => {
                map = base(&e.id, &e.invocation_id);
                put!("item_id" => e.item_id, "type" => e.kind, "data" => e.data, "status" => e.status, "timestamp" => e.timestamp, "provider" => e.provider);
            }
            StreamEvent::Error(e) => {
                map = base(&e.id, &e.invocation_id);
                put!(
                    "type" => e.kind,
                    "message" => e.message,
                    "recoverable" => e.recoverable,
                    "timestamp" => e.timestamp,
                    "metadata" => e.metadata,
                    "usage" => e.usage.map(|u| u.to_value()),
                );
            }
        }
        Value::Object(map)
    }
}

impl std::fmt::Display for StreamEvent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&crate::support::json_encode(&self.to_value()))
    }
}

/// Join the text of each step, separating the steps with a blank line.
pub fn join_texts<S: AsRef<str>>(texts: impl IntoIterator<Item = S>) -> String {
    texts.into_iter().filter(|t| !t.as_ref().trim().is_empty()).map(|t| t.as_ref().to_string()).collect::<Vec<_>>().join("\n\n")
}

/// PHP's `TextDelta::combine()`: the streamed text, starting a new paragraph only after a step
/// that ran tools.
pub fn combine_text(events: &[StreamEvent]) -> String {
    let mut chunks: Vec<String> = vec![String::new()];
    let mut chunk_has_tool_result = false;
    for event in events {
        if matches!(event, StreamEvent::StreamStart(_)) && chunk_has_tool_result {
            chunks.push(String::new());
            chunk_has_tool_result = false;
        }
        match event {
            StreamEvent::TextDelta(e) => chunks.last_mut().expect("a chunk").push_str(&e.delta),
            StreamEvent::ToolResult(_) => chunk_has_tool_result = true,
            _ => {}
        }
    }
    join_texts(chunks)
}

/// PHP's `ReasoningDelta::combine()`: reasoning grouped by block, blocks separated by a blank line.
pub fn combine_reasoning(events: &[StreamEvent]) -> String {
    let mut blocks: Vec<(String, String)> = Vec::new();
    for event in events {
        if let StreamEvent::ReasoningDelta(e) = event {
            match blocks.iter_mut().find(|(id, _)| *id == e.reasoning_id) {
                Some((_, text)) => text.push_str(&e.delta),
                None => blocks.push((e.reasoning_id.clone(), e.delta.clone())),
            }
        }
    }
    join_reasoning(blocks.iter().map(|(_, text)| text.as_str()))
}

/// PHP's `Citation::combine()`.
pub fn combine_citations(events: &[StreamEvent]) -> Vec<UrlCitation> {
    events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Citation(c) => Some(c.citation.clone()),
            _ => None,
        })
        .collect()
}

/// PHP's `StreamEnd::combineUsage()`.
pub fn combine_usage(events: &[StreamEvent]) -> TextUsage {
    events.iter().fold(TextUsage::default(), |usage, e| match e {
        StreamEvent::StreamEnd(end) => usage.add(&end.usage),
        _ => usage,
    })
}

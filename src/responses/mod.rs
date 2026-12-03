//! Responses returned to callers (PHP's `Laravel\Ai\Responses`).

pub mod data;

use std::collections::BTreeMap;
use std::ops::{Deref, DerefMut};

use serde_json::Value;

use crate::approvals::PendingApproval;
use crate::messages::Message;
use data::{Meta, Step, TextUsage, ToolCall, ToolResult};

/// The HTTP response a result came from, when it came from one (PHP's `$response->raw`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RawResponse {
    pub status: u16,
    pub headers: BTreeMap<String, String>,
    pub body: String,
}

impl RawResponse {
    pub fn new(status: u16, headers: impl IntoIterator<Item = (&'static str, &'static str)>, body: impl Into<String>) -> Self {
        Self {
            status,
            headers: headers.into_iter().map(|(k, v)| (k.to_ascii_lowercase(), v.to_string())).collect(),
            body: body.into(),
        }
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(&name.to_ascii_lowercase()).map(String::as_str)
    }

    /// The body decoded as JSON, or `Value::Null` when it is not JSON.
    pub fn json(&self) -> serde_json::Value {
        serde_json::from_str(&self.body).unwrap_or_default()
    }
}

impl From<&laravel::http::client::Response> for RawResponse {
    fn from(response: &laravel::http::client::Response) -> Self {
        Self {
            status: response.status().as_u16(),
            headers: response
                .headers()
                .iter()
                .filter_map(|(name, value)| Some((name.as_str().to_string(), value.to_str().ok()?.to_string())))
                .collect(),
            body: response.text().into_owned(),
        }
    }
}

/// The result of a text generation (PHP's `TextResponse` / `StructuredTextResponse`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TextResponse {
    pub text: String,
    pub usage: TextUsage,
    pub meta: Meta,
    pub messages: Vec<Message>,
    pub tool_calls: Vec<ToolCall>,
    pub tool_results: Vec<ToolResult>,
    pub steps: Vec<Step>,
    pub pending_approvals: Vec<PendingApproval>,
    pub reasoning: String,
    /// The decoded structured output, for agents with a schema.
    pub structured: Option<Value>,
    pub raw: Option<RawResponse>,
}

impl TextResponse {
    pub fn new(text: impl Into<String>, usage: TextUsage, meta: Meta) -> Self {
        Self { text: text.into(), usage, meta, ..Default::default() }
    }

    pub fn structured(structured: Value, text: impl Into<String>, usage: TextUsage, meta: Meta) -> Self {
        Self { structured: Some(structured), ..Self::new(text, usage, meta) }
    }

    pub fn with_messages(mut self, messages: Vec<Message>) -> Self {
        let tool_calls = messages
            .iter()
            .filter_map(|m| match m {
                Message::Assistant(a) => Some(a.tool_calls.clone()),
                _ => None,
            })
            .flatten()
            .collect();
        let tool_results = messages
            .iter()
            .filter_map(|m| match m {
                Message::ToolResult(r) => Some(r.tool_results.clone()),
                _ => None,
            })
            .flatten()
            .collect();
        self.messages = messages;
        self.with_tool_calls_and_results(tool_calls, tool_results)
    }

    pub fn with_tool_calls_and_results(mut self, tool_calls: Vec<ToolCall>, tool_results: Vec<ToolResult>) -> Self {
        self.tool_calls = tool_calls.into_iter().filter(|c| c.name != "output_structured_data").collect();
        self.tool_results = tool_results;
        self
    }

    pub fn with_reasoning(mut self, reasoning: impl Into<String>) -> Self {
        self.reasoning = reasoning.into();
        self
    }

    pub fn with_steps(mut self, steps: Vec<Step>) -> Self {
        self.steps = steps;
        self
    }

    pub fn with_pending_approvals(mut self, pending: Vec<PendingApproval>) -> Self {
        self.pending_approvals = pending;
        self
    }

    pub fn with_raw_response(mut self, raw: Option<RawResponse>) -> Self {
        self.raw = raw;
        self
    }

    pub fn has_pending_approvals(&self) -> bool {
        !self.pending_approvals.is_empty()
    }

    pub fn is_structured(&self) -> bool {
        self.structured.is_some()
    }
}

impl std::fmt::Display for TextResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.structured {
            Some(structured) => f.write_str(&crate::support::json_encode(structured)),
            None => f.write_str(&self.text),
        }
    }
}

impl std::ops::Index<&str> for TextResponse {
    type Output = Value;

    fn index(&self, key: &str) -> &Value {
        self.structured.as_ref().map(|s| &s[key]).unwrap_or(&Value::Null)
    }
}

/// An agent's response: a [`TextResponse`] with the invocation and conversation it belongs to.
/// When the agent has a schema it is PHP's `StructuredAgentResponse`, and indexing reads the output.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AgentResponse {
    pub invocation_id: String,
    pub conversation_id: Option<String>,
    pub user_message_id: Option<String>,
    pub assistant_message_id: Option<String>,
    /// Who the conversation belongs to, when the turn was remembered.
    pub conversation_participant: Option<crate::conversations::Participant>,
    pub response: TextResponse,
}

impl AgentResponse {
    pub fn new(invocation_id: impl Into<String>, response: TextResponse) -> Self {
        Self { invocation_id: invocation_id.into(), response, ..Default::default() }
    }

    pub fn fake_with_reasoning(reasoning: &str, text: &str) -> Self {
        Self::new("fake-invocation", TextResponse::new(text, TextUsage::default(), Meta::default()).with_reasoning(reasoning))
    }

    pub fn fake_with_pending_approvals(pending: Vec<PendingApproval>) -> Self {
        Self::new("fake-invocation", TextResponse::default().with_pending_approvals(pending))
    }

    pub fn within_conversation(mut self, conversation_id: impl Into<String>) -> Self {
        self.conversation_id = Some(conversation_id.into());
        self
    }

    /// The structured output as a JSON value (PHP's `$response->toArray()` on a structured response).
    pub fn to_value(&self) -> Value {
        self.response.structured.clone().unwrap_or(Value::Null)
    }
}

impl Deref for AgentResponse {
    type Target = TextResponse;

    fn deref(&self) -> &TextResponse {
        &self.response
    }
}

impl DerefMut for AgentResponse {
    fn deref_mut(&mut self) -> &mut TextResponse {
        &mut self.response
    }
}

impl std::ops::Index<&str> for AgentResponse {
    type Output = Value;

    fn index(&self, key: &str) -> &Value {
        &self.response[key]
    }
}

impl std::fmt::Display for AgentResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.response.fmt(f)
    }
}

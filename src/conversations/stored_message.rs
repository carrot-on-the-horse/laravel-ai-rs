//! PHP's `StoredMessage` value object and `MessageStatus` enum.

use serde_json::{Map, Value};

/// How a stored assistant turn ended.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum MessageStatus {
    #[default]
    Completed,
    Failed,
    /// Waiting on tool approvals.
    Paused,
}

impl MessageStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            MessageStatus::Completed => "completed",
            MessageStatus::Failed => "failed",
            MessageStatus::Paused => "paused",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "completed" => Some(MessageStatus::Completed),
            "failed" => Some(MessageStatus::Failed),
            "paused" => Some(MessageStatus::Paused),
            _ => None,
        }
    }
}

/// One stored conversation message with its JSON columns decoded, for rendering a transcript.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredMessage {
    pub id: String,
    pub role: String,
    pub content: String,
    pub created_at: Option<laravel::time::Timestamp>,
    pub usage: Map<String, Value>,
    pub meta: Map<String, Value>,
    pub steps: Vec<Value>,
    pub status: MessageStatus,
    pub attachments: Vec<Value>,
}

impl StoredMessage {
    /// Every tool call the turn made, across its steps.
    pub fn tool_calls(&self) -> Vec<Map<String, Value>> {
        self.collapse("tool_calls")
    }

    /// The provider-executed tool calls (such as web search) across the turn's steps.
    pub fn provider_tool_calls(&self) -> Vec<Map<String, Value>> {
        self.collapse("provider_tool_calls")
    }

    /// The tool calls that have a result, narrowed to the result's own keys.
    pub fn tool_results(&self) -> Vec<Map<String, Value>> {
        const KEYS: [&str; 7] = ["id", "name", "arguments", "result", "result_id", "denied", "failed"];
        self.tool_calls()
            .into_iter()
            .filter(|call| call.contains_key("result"))
            .map(|call| call.into_iter().filter(|(key, _)| KEYS.contains(&key.as_str())).collect())
            .collect()
    }

    fn collapse(&self, key: &str) -> Vec<Map<String, Value>> {
        self.steps
            .iter()
            .filter_map(|step| step.get(key).and_then(Value::as_array))
            .flatten()
            .filter_map(|call| call.as_object().cloned())
            .collect()
    }

    /// PHP's `toArray()`.
    pub fn to_value(&self) -> Value {
        serde_json::json!({
            "id": self.id,
            "role": self.role,
            "content": self.content,
            "created_at": self.created_at.map(|at| at.to_string()),
            "usage": self.usage,
            "meta": self.meta,
            "steps": self.steps,
            "status": self.status.as_str(),
            "attachments": self.attachments,
        })
    }
}

pub(crate) fn decoded_object(json: &str) -> Map<String, Value> {
    match serde_json::from_str::<Value>(json) {
        Ok(Value::Object(map)) => map,
        _ => Map::new(),
    }
}

pub(crate) fn decoded_list(json: &str) -> Vec<Value> {
    match serde_json::from_str::<Value>(json) {
        Ok(Value::Array(list)) => list,
        Ok(Value::Object(map)) => map.into_values().collect(),
        _ => Vec::new(),
    }
}

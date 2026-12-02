//! Conversation messages (PHP's `Laravel\Ai\Messages`).

use serde_json::Value;

use crate::responses::data::{ToolCall, ToolResult};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MessageRole {
    Assistant,
    User,
    ToolResult,
}

impl MessageRole {
    pub fn as_str(&self) -> &'static str {
        match self {
            MessageRole::Assistant => "assistant",
            MessageRole::User => "user",
            MessageRole::ToolResult => "tool_result",
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Message {
    User(UserMessage),
    Assistant(AssistantMessage),
    ToolResult(ToolResultMessage),
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct UserMessage {
    pub content: String,
    pub attachments: Vec<crate::files::Attachment>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct AssistantMessage {
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    /// Provider-specific blocks (such as reasoning items) replayed verbatim on the next turn.
    pub replay_blocks: Vec<Value>,
    pub replay_blocks_provider: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct ToolResultMessage {
    pub tool_results: Vec<ToolResult>,
}

impl Message {
    pub fn user(content: impl Into<String>) -> Self {
        Message::User(UserMessage { content: content.into(), attachments: Vec::new() })
    }

    pub fn assistant(content: impl Into<String>) -> Self {
        Message::Assistant(AssistantMessage { content: content.into(), ..Default::default() })
    }

    /// PHP's `new AssistantMessage($content, $toolCalls)`.
    pub fn assistant_with_tool_calls(content: impl Into<String>, tool_calls: Vec<ToolCall>) -> Self {
        Message::Assistant(AssistantMessage { content: content.into(), tool_calls, ..Default::default() })
    }

    pub fn tool_results(tool_results: Vec<ToolResult>) -> Self {
        Message::ToolResult(ToolResultMessage { tool_results })
    }

    /// PHP's `new Message($role, $content)` for a plain role/content pair.
    pub fn new(role: &str, content: impl Into<String>) -> Result<Self, crate::Error> {
        match role {
            "user" => Ok(Message::user(content)),
            "assistant" => Ok(Message::assistant(content)),
            _ => Err(crate::Error::invalid("Invalid message role.")),
        }
    }

    /// PHP's `Message::tryFrom()` for `['role' => ..., 'content' => ...]`.
    pub fn try_from_value(value: &Value) -> Result<Self, crate::Error> {
        let role = value.get("role").and_then(Value::as_str);
        let content = value.get("content").and_then(Value::as_str).unwrap_or_default();
        match role {
            Some(role) => Message::new(role, content),
            None => Err(crate::Error::invalid("Unable to create message from given value.")),
        }
    }

    pub fn role(&self) -> MessageRole {
        match self {
            Message::User(_) => MessageRole::User,
            Message::Assistant(_) => MessageRole::Assistant,
            Message::ToolResult(_) => MessageRole::ToolResult,
        }
    }

    pub fn content(&self) -> Option<&str> {
        match self {
            Message::User(m) => Some(&m.content),
            Message::Assistant(m) => Some(&m.content),
            Message::ToolResult(_) => None,
        }
    }
}

impl From<UserMessage> for Message {
    fn from(m: UserMessage) -> Self {
        Message::User(m)
    }
}

impl From<AssistantMessage> for Message {
    fn from(m: AssistantMessage) -> Self {
        Message::Assistant(m)
    }
}

impl From<ToolResultMessage> for Message {
    fn from(m: ToolResultMessage) -> Self {
        Message::ToolResult(m)
    }
}

//! Messages to hydrate a chat client from: message objects, or stored conversation messages
//! (PHP's `Message|ConversationMessage` inputs to `Vercel::toUiMessages()` and
//! `AgentUserInteraction::toClientState()`).

use serde_json::{Map, Value};

use crate::conversations::StoredMessage;
use crate::files::{File, FileSource};
use crate::messages::{AssistantMessage, Message, ToolResultMessage, UserMessage};

/// A message object, or a stored conversation message with its id, steps and attachments.
#[derive(Debug, Clone, PartialEq)]
pub enum TranscriptMessage {
    Message(Message),
    Stored(StoredMessage),
}

impl From<Message> for TranscriptMessage {
    fn from(message: Message) -> Self {
        TranscriptMessage::Message(message)
    }
}

impl From<UserMessage> for TranscriptMessage {
    fn from(message: UserMessage) -> Self {
        TranscriptMessage::Message(message.into())
    }
}

impl From<AssistantMessage> for TranscriptMessage {
    fn from(message: AssistantMessage) -> Self {
        TranscriptMessage::Message(message.into())
    }
}

impl From<ToolResultMessage> for TranscriptMessage {
    fn from(message: ToolResultMessage) -> Self {
        TranscriptMessage::Message(message.into())
    }
}

impl From<StoredMessage> for TranscriptMessage {
    fn from(message: StoredMessage) -> Self {
        TranscriptMessage::Stored(message)
    }
}

impl TranscriptMessage {
    /// `user`, `assistant`, or another role a client is never sent.
    pub(crate) fn role(&self) -> &str {
        match self {
            TranscriptMessage::Message(message) => message.role().as_str(),
            TranscriptMessage::Stored(message) => &message.role,
        }
    }

    /// The stored id, or a new one for a message object.
    pub(crate) fn id(&self) -> String {
        match self {
            TranscriptMessage::Stored(message) => message.id.clone(),
            TranscriptMessage::Message(_) => crate::support::uuid(),
        }
    }

    pub(crate) fn content(&self) -> &str {
        match self {
            TranscriptMessage::Message(message) => message.content().unwrap_or_default(),
            TranscriptMessage::Stored(message) => &message.content,
        }
    }

    /// The tool calls as their array form, with a stored call's result and approval keys.
    pub(crate) fn tool_calls(&self) -> Vec<Map<String, Value>> {
        match self {
            TranscriptMessage::Message(Message::Assistant(message)) => message
                .tool_calls
                .iter()
                .map(|call| {
                    let mut map = Map::new();
                    map.insert("id".into(), call.id.clone().into());
                    map.insert("name".into(), call.name.clone().into());
                    map.insert("arguments".into(), Value::Object(call.arguments.clone()));
                    if let Some(content) = &call.reasoning_encrypted_content {
                        map.insert("reasoning_encrypted_content".into(), content.clone().into());
                    }
                    map
                })
                .collect(),
            TranscriptMessage::Stored(message) => message.tool_calls(),
            TranscriptMessage::Message(_) => Vec::new(),
        }
    }

    /// A stored turn's answered tool calls.
    pub(crate) fn tool_results(&self) -> Vec<Map<String, Value>> {
        match self {
            TranscriptMessage::Stored(message) => message.tool_results(),
            TranscriptMessage::Message(_) => Vec::new(),
        }
    }

    pub(crate) fn attachments(&self) -> Vec<File> {
        match self {
            TranscriptMessage::Message(Message::User(message)) => message.attachments.clone(),
            TranscriptMessage::Stored(message) => {
                message.attachments.iter().filter_map(|value| File::from_value(value).ok().flatten()).collect()
            }
            TranscriptMessage::Message(_) => Vec::new(),
        }
    }
}

/// PHP's `PendingApproval::isPending()`: a stored call awaiting its approval.
pub(crate) fn is_pending(call: &Map<String, Value>) -> bool {
    call.contains_key("approval_reason") && !call.contains_key("result")
}

/// Where a file's content is: a URL, or base64 data (read from storage when it is stored).
pub(crate) enum FileLocation {
    Url(String),
    Data(String),
}

/// PHP's `rescue(fn () => match (true) { isset($file->url) ..., isset($file->base64) ...,
/// $file instanceof StorableFile ... })`: `None` for a provider file or one that can't be read.
pub(crate) async fn file_location(file: &File) -> Option<FileLocation> {
    match &file.source {
        FileSource::Remote(url) | FileSource::S3 { url, .. } => Some(FileLocation::Url(url.clone())),
        FileSource::Base64(data) => Some(FileLocation::Data(data.clone())),
        FileSource::Local { .. } | FileSource::Stored { .. } => file.base64().await.ok().map(FileLocation::Data),
        FileSource::Provider(_) => None,
    }
}

/// PHP's `filled()` for an optional string value.
pub(crate) fn filled(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::String(s)) => !s.trim().is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Object(o)) => !o.is_empty(),
        Some(_) => true,
    }
}

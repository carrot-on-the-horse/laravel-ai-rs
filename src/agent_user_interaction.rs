//! The Agent User Interaction (AG-UI) protocol's input side (PHP's
//! `Laravel\Ai\AgentUserInteraction\AgentUserInteraction` and its `Chat`).
//!
//! See: <https://docs.ag-ui.com/concepts/messages>

use serde_json::{Map, Value, json};

use crate::approvals::{Decision, Decisions};
use crate::files::{File, FileKind, FileSource};
use crate::messages::{AssistantMessage, Message, ToolResultMessage, UserMessage};
use crate::promptable::AgentInput;
use crate::responses::data::{ToolCall, ToolResult};
use crate::streaming::AgentUserInteractionProtocol;
use crate::transcript::{FileLocation, TranscriptMessage, file_location, filled, is_pending};
use crate::Error;

pub struct AgentUserInteraction;

/// What `to_client_state` returns: the messages to hydrate the client with, and the
/// interrupts of a paused turn.
#[derive(Debug, Clone, PartialEq)]
pub struct ClientState {
    pub messages: Vec<Value>,
    pub interrupts: Vec<Value>,
}

impl ClientState {
    pub fn to_value(&self) -> Value {
        json!({"messages": self.messages, "interrupts": self.interrupts})
    }
}

impl AgentUserInteraction {
    /// A chat from a `RunAgentInput` request body.
    pub fn chat(input: Value) -> Chat {
        Chat { input: match input {
            Value::Object(map) => map,
            _ => Map::new(),
        } }
    }

    /// Messages from a list of AG-UI messages. System and developer messages are skipped, and
    /// consecutive tool messages settle within one tool result message.
    pub fn from_messages<'a>(messages: impl IntoIterator<Item = &'a Value>) -> Vec<Message> {
        let mut result: Vec<Message> = Vec::new();
        // Each call's position, so a tool message can name its result and restore its result id...
        let mut calls: Vec<(String, usize, usize)> = Vec::new();
        let mut tool_results: Vec<ToolResult> = Vec::new();
        for message in messages {
            if !message.is_object() {
                continue;
            }
            let role = message.get("role").and_then(Value::as_str);
            if role == Some("tool") {
                if let Some(tool_result) = tool_result_from(message, &mut result, &calls) {
                    tool_results.push(tool_result);
                }
                continue;
            }
            flush(&mut result, &mut tool_results);
            if !matches!(role, Some("user" | "assistant")) {
                continue;
            }
            let Ok(converted) = Self::from_message(message) else { continue };
            if let Message::Assistant(assistant) = &converted {
                for (index, call) in assistant.tool_calls.iter().enumerate() {
                    calls.push((call.id.clone(), result.len(), index));
                }
            }
            result.push(converted);
        }
        flush(&mut result, &mut tool_results);
        result
    }

    /// A message from one AG-UI message. Fails for a role other than user, assistant or tool.
    pub fn from_message(message: &Value) -> Result<Message, Error> {
        let content = message.get("content");
        match message.get("role").and_then(Value::as_str) {
            Some("user") => Ok(Message::User(UserMessage { content: text_from(content), attachments: attachments_from(content) })),
            Some("assistant") => Ok(Message::Assistant(AssistantMessage {
                content: text_from(content),
                tool_calls: tool_calls_from(message),
                ..Default::default()
            })),
            Some("tool") => Ok(Message::ToolResult(ToolResultMessage {
                tool_results: tool_result_from(message, &mut Vec::new(), &[]).into_iter().collect(),
            })),
            _ => Err(Error::invalid("Invalid message role.")),
        }
    }

    /// Decisions from a resume's entries: a resolved entry approves or rejects, a cancelled one
    /// rejects. Malformed entries are skipped, and a repeated interrupt id collapses.
    pub fn decisions_from<'a>(resume: impl IntoIterator<Item = &'a Value>) -> Option<Decisions> {
        let mut decisions: Vec<(String, Decision)> = Vec::new();
        for entry in resume {
            let Some(id) = entry.get("interruptId").and_then(Value::as_str).filter(|id| !id.trim().is_empty()) else { continue };
            let decision = match entry.get("status").and_then(Value::as_str) {
                Some("cancelled") => Decision::reject(None),
                Some("resolved") => match entry.get("payload").and_then(|p| p.get("approved")).and_then(Value::as_bool) {
                    Some(approved) => approved.into(),
                    None => continue,
                },
                _ => continue,
            };
            match decisions.iter_mut().find(|(key, _)| key == id) {
                Some(existing) => existing.1 = decision,
                None => decisions.push((id.to_string(), decision)),
            }
        }
        if decisions.is_empty() { None } else { Decisions::new(decisions).ok() }
    }

    /// The messages and interrupts to hydrate an AG-UI client with.
    pub async fn to_client_state<M: Into<TranscriptMessage>>(messages: impl IntoIterator<Item = M>) -> ClientState {
        let messages: Vec<TranscriptMessage> = messages.into_iter().map(Into::into).collect();
        ClientState { messages: ui_messages_from(&messages).await, interrupts: Self::to_interrupts(messages) }
    }

    /// The interrupts of stored turns paused for approval.
    pub fn to_interrupts<M: Into<TranscriptMessage>>(messages: impl IntoIterator<Item = M>) -> Vec<Value> {
        let mut interrupts = Vec::new();
        for message in messages {
            let message = message.into();
            if !matches!(message, TranscriptMessage::Stored(_)) {
                continue;
            }
            for call in message.tool_calls() {
                let Some(id) = call.get("id").filter(|id| !id.is_null()) else { continue };
                if !is_pending(&call) {
                    continue;
                }
                let id = match id {
                    Value::String(id) => id.clone(),
                    other => other.to_string(),
                };
                let arguments = call.get("arguments").and_then(Value::as_object).cloned().unwrap_or_default();
                interrupts.push(interrupt(
                    &id,
                    call.get("approval_reason").and_then(Value::as_str),
                    call.get("name").and_then(Value::as_str),
                    &arguments,
                ));
            }
        }
        interrupts
    }
}

/// An approval interrupt for a pending tool call.
pub fn interrupt(id: &str, reason: Option<&str>, tool: Option<&str>, arguments: &Map<String, Value>) -> Value {
    let mut interrupt = Map::new();
    interrupt.insert("id".into(), id.into());
    interrupt.insert("reason".into(), "approval_required".into());
    if let Some(reason) = reason.filter(|r| !r.trim().is_empty()) {
        interrupt.insert("message".into(), reason.into());
    }
    interrupt.insert("toolCallId".into(), id.into());
    interrupt.insert("metadata".into(), json!({"kind": "approval", "toolName": tool.unwrap_or_default(), "input": arguments}));
    interrupt.insert(
        "responseSchema".into(),
        json!({"type": "object", "properties": {"approved": {"type": "boolean"}}, "required": ["approved"]}),
    );
    Value::Object(interrupt)
}

async fn ui_messages_from(messages: &[TranscriptMessage]) -> Vec<Value> {
    let mut result = Vec::new();
    for message in messages {
        if let TranscriptMessage::Message(Message::ToolResult(results)) = message {
            for tool_result in &results.tool_results {
                let value = serde_json::to_value(tool_result).unwrap_or_default();
                result.push(tool_message_from(value.as_object().cloned().unwrap_or_default(), None));
            }
            continue;
        }
        let role = message.role();
        if role != "user" && role != "assistant" {
            continue;
        }
        let id = message.id();
        if role == "user" {
            result.push(json!({"id": id, "role": "user", "content": hydrated_content(message).await}));
            continue;
        }
        let tool_calls = hydrated_tool_calls(message);
        let content = message.content();
        if !content.trim().is_empty() || !tool_calls.is_empty() {
            let mut assistant = Map::new();
            assistant.insert("id".into(), id.clone().into());
            assistant.insert("role".into(), "assistant".into());
            if !content.trim().is_empty() {
                assistant.insert("content".into(), content.into());
            }
            if !tool_calls.is_empty() {
                assistant.insert("toolCalls".into(), Value::Array(tool_calls));
            }
            result.push(Value::Object(assistant));
        }
        for tool_result in message.tool_results() {
            result.push(tool_message_from(tool_result, Some(&id)));
        }
    }
    result
}

fn tool_message_from(tool_result: Map<String, Value>, message_id: Option<&str>) -> Value {
    let denied = tool_result.get("denied") == Some(&Value::Bool(true));
    let failed = tool_result.get("failed") == Some(&Value::Bool(true));
    let content = if denied {
        "The tool call was denied.".to_string()
    } else {
        match tool_result.get("result") {
            Some(Value::String(text)) => text.clone(),
            other => serde_json::to_string(other.unwrap_or(&Value::Null)).unwrap_or_default(),
        }
    };
    let call_id = match tool_result.get("id") {
        Some(Value::String(id)) => id.clone(),
        Some(other) => other.to_string(),
        None => String::new(),
    };
    let id = match tool_result.get("result_id").and_then(Value::as_str) {
        Some(id) => id.to_string(),
        None => format!("{}-{call_id}", message_id.unwrap_or_default()),
    };
    let mut message = Map::new();
    message.insert("id".into(), id.into());
    message.insert("role".into(), "tool".into());
    message.insert("toolCallId".into(), call_id.into());
    message.insert("content".into(), content.clone().into());
    if denied || failed {
        message.insert("error".into(), content.into());
    }
    if denied {
        message.insert("metadata".into(), json!({"denied": true}));
    }
    Value::Object(message)
}

async fn hydrated_content(message: &TranscriptMessage) -> Value {
    let mut parts = Vec::new();
    for file in message.attachments() {
        if let Some(part) = content_part_from(&file).await {
            parts.push(part);
        }
    }
    if parts.is_empty() {
        return message.content().into();
    }
    let mut content = Vec::new();
    if !message.content().trim().is_empty() {
        content.push(json!({"type": "text", "text": message.content()}));
    }
    content.extend(parts);
    Value::Array(content)
}

async fn content_part_from(file: &File) -> Option<Value> {
    let mime = file.mime_type();
    let mut source = match file_location(file).await? {
        FileLocation::Url(url) => json!({"type": "url", "value": url}),
        FileLocation::Data(data) => {
            mime.as_ref()?;
            json!({"type": "data", "value": data})
        }
    };
    if let Some(mime) = mime.filter(|m| !m.trim().is_empty()) {
        source["mimeType"] = mime.into();
    }
    let kind = match file.kind {
        FileKind::Image => "image",
        FileKind::Audio => "audio",
        FileKind::Video => "video",
        FileKind::Document => "document",
    };
    let mut part = json!({"type": kind, "source": source});
    if let Some(name) = file.name().filter(|n| !n.trim().is_empty()) {
        part["metadata"] = json!({"filename": name});
    }
    Some(part)
}

fn hydrated_tool_calls(message: &TranscriptMessage) -> Vec<Value> {
    message
        .tool_calls()
        .into_iter()
        .map(|call| {
            let arguments = call.get("arguments").and_then(Value::as_object).cloned().unwrap_or_default();
            let mut value = json!({
                "id": call.get("id"),
                "type": "function",
                "function": {
                    "name": call.get("name"),
                    "arguments": serde_json::to_string(&arguments).unwrap_or_default(),
                },
            });
            if let Some(encrypted) = call.get("reasoning_encrypted_content").and_then(Value::as_str) {
                value["encryptedValue"] = encrypted.into();
            }
            value
        })
        .collect()
}

fn flush(messages: &mut Vec<Message>, tool_results: &mut Vec<ToolResult>) {
    if !tool_results.is_empty() {
        messages.push(Message::ToolResult(ToolResultMessage { tool_results: std::mem::take(tool_results) }));
    }
}

/// A tool message's result, named from the call it settles, whose result id it restores.
fn tool_result_from(message: &Value, result: &mut [Message], calls: &[(String, usize, usize)]) -> Option<ToolResult> {
    let id = message.get("toolCallId").and_then(Value::as_str).filter(|id| !id.trim().is_empty())?.to_string();
    let result_id = message.get("id").and_then(Value::as_str).filter(|id| !id.trim().is_empty()).map(str::to_string);
    let call = calls.iter().rev().find(|(call, ..)| *call == id).and_then(|(_, message, index)| match &mut result[*message] {
        Message::Assistant(assistant) => assistant.tool_calls.get_mut(*index),
        _ => None,
    });
    let (name, arguments) = match call {
        // The stream sends the provider's call id as the tool message's id...
        Some(call) => {
            if call.result_id.is_none() {
                call.result_id = result_id.clone();
            }
            (call.name.clone(), call.arguments.clone())
        }
        None => (String::new(), Map::new()),
    };
    let error = message.get("error");
    let content = if filled(error) { error.cloned().unwrap_or_default() } else { message.get("content").cloned().unwrap_or(Value::Null) };
    let mut tool_result = ToolResult::new(id, name, arguments, content);
    tool_result.result_id = result_id;
    Some(tool_result)
}

fn tool_calls_from(message: &Value) -> Vec<ToolCall> {
    message
        .get("toolCalls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|call| {
            let id = call.get("id")?.as_str()?;
            let name = call.get("function")?.get("name")?.as_str()?;
            let mut tool_call = ToolCall::new(id, name, arguments(call["function"].get("arguments")));
            tool_call.reasoning_encrypted_content = call.get("encryptedValue").and_then(Value::as_str).map(str::to_string);
            Some(tool_call)
        })
        .collect()
}

fn arguments(arguments: Option<&Value>) -> Map<String, Value> {
    match arguments {
        Some(Value::Object(map)) => map.clone(),
        Some(Value::String(json)) => match serde_json::from_str::<Value>(json) {
            Ok(Value::Object(map)) => map,
            _ => Map::new(),
        },
        _ => Map::new(),
    }
}

fn text_from(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter(|part| part.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n\n"),
        _ => String::new(),
    }
}

fn attachments_from(content: Option<&Value>) -> Vec<File> {
    let Some(Value::Array(parts)) = content else { return Vec::new() };
    parts
        .iter()
        .filter(|part| matches!(part.get("type").and_then(Value::as_str), Some("image" | "audio" | "video" | "document")))
        .filter_map(file_from)
        .collect()
}

/// A file from a content part; malformed client parts are skipped.
fn file_from(part: &Value) -> Option<File> {
    let source = part.get("source")?.as_object()?;
    let value = source.get("value")?.as_str().filter(|v| !v.trim().is_empty())?;
    let mime = match source.get("mimeType") {
        None | Some(Value::Null) => None,
        Some(Value::String(mime)) => Some(mime.to_lowercase()),
        Some(_) => return None,
    };
    let remote = match source.get("type").and_then(Value::as_str) {
        Some("url") => true,
        Some("data") if mime.as_deref().is_some_and(|m| !m.trim().is_empty()) => false,
        _ => return None,
    };
    let kind = match part["type"].as_str() {
        Some("image") => FileKind::Image,
        Some("audio") => FileKind::Audio,
        Some("video") => FileKind::Video,
        _ => FileKind::Document,
    };
    let source = if remote { FileSource::Remote(value.to_string()) } else { FileSource::Base64(value.to_string()) };
    let mut file = File::new(kind, source);
    if let Some(mime) = mime {
        file = file.with_mime_type(mime);
    }
    Some(match part.get("metadata").and_then(|m| m.get("filename")).and_then(Value::as_str) {
        Some(name) => file.named(name),
        None => file,
    })
}

/// A `RunAgentInput` request as prompt input (PHP's `AgentUserInteraction\Chat`).
#[derive(Debug, Clone, PartialEq)]
pub struct Chat {
    input: Map<String, Value>,
}

impl Chat {
    /// Every turn before the one this input resolves to.
    pub fn history(&self) -> Vec<Message> {
        let messages = self.messages();
        let messages = if self.message().is_none() { &messages[..] } else { &messages[..messages.len() - 1] };
        AgentUserInteraction::from_messages(messages)
    }

    /// The stream protocol carrying the request's thread and run ids.
    pub fn protocol(&self) -> AgentUserInteractionProtocol {
        let id = |id: String| (!id.is_empty()).then_some(id);
        AgentUserInteractionProtocol::new(id(self.thread_id()), id(self.run_id()))
    }

    pub fn thread_id(&self) -> String {
        self.string("threadId")
    }

    pub fn run_id(&self) -> String {
        self.string("runId")
    }

    fn messages(&self) -> Vec<Value> {
        self.array("messages")
    }

    fn array(&self, key: &str) -> Vec<Value> {
        match self.input.get(key) {
            Some(Value::Array(values)) => values.clone(),
            Some(Value::Object(map)) => map.values().cloned().collect(),
            _ => Vec::new(),
        }
    }

    fn string(&self, key: &str) -> String {
        self.input.get(key).and_then(Value::as_str).unwrap_or_default().to_string()
    }
}

impl AgentInput for Chat {
    fn message(&self) -> Option<UserMessage> {
        if self.input.contains_key("resume") {
            return None;
        }
        let messages = self.messages();
        let message = messages.last().filter(|m| m.get("role").and_then(Value::as_str) == Some("user"))?;
        match AgentUserInteraction::from_message(message) {
            Ok(Message::User(message)) => Some(message),
            _ => None,
        }
    }

    fn decisions(&self) -> Option<Decisions> {
        AgentUserInteraction::decisions_from(&self.array("resume"))
    }
}

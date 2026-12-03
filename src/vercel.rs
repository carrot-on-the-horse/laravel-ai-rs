//! The Vercel AI SDK's UI messages (PHP's `Laravel\Ai\Vercel\Vercel` and `Vercel\Chat`).

use serde_json::{Map, Value, json};

use crate::approvals::Decisions;
use crate::files::{File, FileKind, FileSource};
use crate::messages::{AssistantMessage, Message, ToolResultMessage, UserMessage};
use crate::promptable::AgentInput;
use crate::responses::data::{ToolCall, ToolResult};
use crate::streaming::VercelDataProtocol;
use crate::transcript::{FileLocation, TranscriptMessage, file_location, filled, is_pending};
use crate::Error;

pub struct Vercel;

impl Vercel {
    /// A chat from a `useChat` request's UI message list.
    pub fn chat(messages: impl IntoIterator<Item = Value>) -> Chat {
        Chat { messages: messages.into_iter().collect() }
    }

    /// A chat from a `useChat` request body: its `messages`, or none when they aren't a list
    /// (PHP's `Vercel::chat($request)`).
    pub fn chat_from_body(body: &Value) -> Chat {
        match body.get("messages") {
            Some(Value::Array(messages)) => Self::chat(messages.clone()),
            _ => Self::chat([]),
        }
    }

    /// Messages from a list of UI messages. Unknown roles are skipped, and an assistant
    /// message's settled tool parts follow it as a tool result message.
    pub fn from_ui_messages<'a>(messages: impl IntoIterator<Item = &'a Value>) -> Vec<Message> {
        let mut result = Vec::new();
        for message in messages {
            if !matches!(message.get("role").and_then(Value::as_str), Some("user" | "assistant")) {
                continue;
            }
            let Ok(converted) = Self::from_ui_message(message) else { continue };
            let is_assistant = matches!(converted, Message::Assistant(_));
            result.push(converted);
            if is_assistant {
                let results = tool_results_from(message);
                if !results.is_empty() {
                    result.push(Message::ToolResult(ToolResultMessage { tool_results: results }));
                }
            }
        }
        result
    }

    /// A message from one UI message. Fails for a role other than `user` or `assistant`.
    pub fn from_ui_message(message: &Value) -> Result<Message, Error> {
        let parts = message.get("parts").and_then(Value::as_array).cloned().unwrap_or_default();
        let text = parts
            .iter()
            .filter(|part| part.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|part| part.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n\n");
        match message.get("role").and_then(Value::as_str) {
            Some("user") => Ok(Message::User(UserMessage {
                content: text,
                attachments: parts
                    .iter()
                    .filter(|part| part.get("type").and_then(Value::as_str) == Some("file"))
                    .filter_map(file_from)
                    .collect(),
            })),
            Some("assistant") => Ok(Message::Assistant(AssistantMessage {
                content: text,
                tool_calls: tool_parts(&parts)
                    .map(|part| ToolCall::new(tool_call_id(part), tool_name(part), input(part)))
                    .collect(),
                ..Default::default()
            })),
            _ => Err(Error::invalid("Invalid message role.")),
        }
    }

    /// The approval responses on a UI message's pending tool parts, by tool call id.
    pub fn approval_responses_from(message: &Value) -> Vec<(String, bool)> {
        let parts = message.get("parts").and_then(Value::as_array).cloned().unwrap_or_default();
        // Settled parts may keep a stale approval response, so only pending states count...
        tool_parts(&parts)
            .filter(|part| matches!(part.get("state").and_then(Value::as_str), Some("approval-requested" | "approval-responded")))
            .filter_map(|part| Some((tool_call_id(part), part.get("approval")?.get("approved")?.as_bool()?)))
            .collect()
    }

    /// UI messages to hydrate `useChat` with. Stored messages keep their id, steps' reasoning,
    /// provider tool calls and tool states; attachments become file parts, with stored files
    /// inlined as data URLs.
    pub async fn to_ui_messages<M: Into<TranscriptMessage>>(messages: impl IntoIterator<Item = M>) -> Vec<Value> {
        let mut result: Vec<Value> = Vec::new();
        let mut refs: Vec<(String, usize, usize)> = Vec::new();
        for message in messages {
            let message = message.into();
            if let TranscriptMessage::Message(Message::ToolResult(results)) = &message {
                for result_ in &results.tool_results {
                    apply_tool_output(&mut result, &refs, &result_.id, &result_.result, result_.denied);
                }
                continue;
            }
            let role = message.role().to_string();
            if role != "user" && role != "assistant" {
                continue;
            }
            let parts = ui_parts_from(&message).await;
            for (index, part) in parts.iter().enumerate() {
                if let Some(id) = part.get("toolCallId").and_then(Value::as_str) {
                    refs.push((id.to_string(), result.len(), index));
                }
            }
            result.push(json!({"id": message.id(), "role": role, "parts": parts}));
            for call in message.tool_results() {
                let id = call.get("id").and_then(Value::as_str).unwrap_or_default().to_string();
                let output = call.get("result").cloned().unwrap_or(Value::Null);
                let denied = call.get("denied").and_then(Value::as_bool).unwrap_or(false);
                apply_tool_output(&mut result, &refs, &id, &output, denied);
            }
        }
        result
    }
}

async fn ui_parts_from(message: &TranscriptMessage) -> Vec<Value> {
    let mut parts = Vec::new();
    if let TranscriptMessage::Stored(stored) = message {
        let provider = stored.meta.get("provider").and_then(Value::as_str).unwrap_or_default();
        for step in &stored.steps {
            if filled(step.get("reasoning")) {
                parts.push(json!({"type": "reasoning", "text": step["reasoning"]}));
            }
            for call in step.get("provider_tool_calls").and_then(Value::as_array).into_iter().flatten() {
                let kind = call.get("type").and_then(Value::as_str).unwrap_or_default();
                parts.push(json!({
                    "type": "custom",
                    "kind": format!("{provider}.{kind}"),
                    "providerMetadata": {provider: {"itemId": call.get("id"), "status": "completed", "data": call.get("data")}},
                }));
            }
        }
    }
    if !message.content().trim().is_empty() {
        parts.push(json!({"type": "text", "text": message.content()}));
    }
    for attachment in message.attachments() {
        if let Some(part) = ui_file_part(&attachment).await {
            parts.push(part);
        }
    }
    for call in message.tool_calls() {
        let pending = is_pending(&call);
        let mut part = Map::new();
        part.insert("type".into(), format!("tool-{}", call.get("name").and_then(Value::as_str).unwrap_or_default()).into());
        part.insert("toolCallId".into(), call.get("id").cloned().unwrap_or(Value::Null));
        part.insert("state".into(), if pending { "approval-requested" } else { "input-available" }.into());
        part.insert("input".into(), call.get("arguments").cloned().unwrap_or(Value::Null));
        if pending {
            part.insert("approval".into(), json!({"id": call.get("id"), "reason": call.get("approval_reason")}));
        }
        parts.push(Value::Object(part));
    }
    parts
}

/// Settle a hydrated tool part with its result, wherever the call was rendered.
fn apply_tool_output(result: &mut [Value], refs: &[(String, usize, usize)], id: &str, output: &Value, denied: bool) {
    let Some((_, message, part)) = refs.iter().rev().find(|(call, ..)| call == id) else { return };
    let Some(part) = result[*message]["parts"].get_mut(*part).and_then(Value::as_object_mut) else { return };
    part.insert("state".into(), if denied { "output-denied" } else { "output-available" }.into());
    part.shift_remove("approval");
    if !denied {
        part.insert("output".into(), output.clone());
    }
}

/// A UI file part for an attachment, or `None` when it can't be sent to the client.
async fn ui_file_part(file: &File) -> Option<Value> {
    let mime = file.mime_type().unwrap_or_else(|| "application/octet-stream".into());
    let url = match file_location(file).await? {
        FileLocation::Url(url) => url,
        FileLocation::Data(data) => format!("data:{mime};base64,{data}"),
    };
    if url.trim().is_empty() {
        return None;
    }
    let mut part = json!({"type": "file", "mediaType": mime, "url": url});
    if let Some(name) = file.name().filter(|n| !n.trim().is_empty()) {
        part["filename"] = name.into();
    }
    Some(part)
}

fn tool_parts(parts: &[Value]) -> impl Iterator<Item = &Value> {
    parts.iter().filter(|part| {
        part.get("type").and_then(Value::as_str).is_some_and(|t| t.starts_with("tool-")) && part.get("toolCallId").is_some_and(|id| !id.is_null())
    })
}

fn tool_call_id(part: &Value) -> String {
    match &part["toolCallId"] {
        Value::String(id) => id.clone(),
        other => other.to_string(),
    }
}

fn tool_name(part: &Value) -> String {
    part["type"].as_str().unwrap_or_default().trim_start_matches("tool-").to_string()
}

fn input(part: &Value) -> Map<String, Value> {
    part.get("input").and_then(Value::as_object).cloned().unwrap_or_default()
}

/// The results of an assistant UI message's settled tool parts.
fn tool_results_from(message: &Value) -> Vec<ToolResult> {
    let parts = message.get("parts").and_then(Value::as_array).cloned().unwrap_or_default();
    tool_parts(&parts)
        .filter(|part| matches!(part.get("state").and_then(Value::as_str), Some("output-available" | "output-error" | "output-denied")))
        .map(|part| {
            let result = part.get("output").filter(|v| !v.is_null()).or_else(|| part.get("errorText")).cloned().unwrap_or(Value::Null);
            let mut tool_result = ToolResult::new(tool_call_id(part), tool_name(part), input(part), result);
            tool_result.denied = part.get("state").and_then(Value::as_str) == Some("output-denied");
            tool_result
        })
        .collect()
}

/// A file from a UI file part; malformed client parts are skipped.
fn file_from(part: &Value) -> Option<File> {
    let url = match part.get("url") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(url)) => url.clone(),
        Some(_) => return None,
    };
    let mime = match part.get("mediaType") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(mime)) => mime.to_lowercase(),
        Some(_) => return None,
    };
    let file = if url.trim().is_empty() {
        return None;
    } else if url.starts_with("data:") {
        file_from_data_url(&url, &mime)?
    } else {
        let kind = kind_of(&mime);
        let file = File::new(kind, FileSource::Remote(url));
        if mime.is_empty() { file } else { file.with_mime_type(mime) }
    };
    Some(match part.get("filename").and_then(Value::as_str) {
        Some(name) => file.named(name),
        None => file,
    })
}

fn kind_of(mime: &str) -> FileKind {
    if mime.starts_with("image/") {
        FileKind::Image
    } else if mime.starts_with("audio/") {
        FileKind::Audio
    } else if mime.starts_with("video/") {
        FileKind::Video
    } else {
        FileKind::Document
    }
}

fn file_from_data_url(url: &str, mime: &str) -> Option<File> {
    let mime = if mime.is_empty() {
        url.split_once(';').map(|(head, _)| head.trim_start_matches("data:").to_lowercase()).unwrap_or_default()
    } else {
        mime.to_string()
    };
    let base64 = url.split_once("base64,").map(|(_, data)| data).unwrap_or_default();
    if base64.trim().is_empty() {
        return None;
    }
    let file = File::new(kind_of(&mime), FileSource::Base64(base64.to_string()));
    Some(if mime.is_empty() { file } else { file.with_mime_type(mime) })
}

/// A `useChat` request as prompt input (PHP's `Vercel\Chat`): the newest user message is the
/// prompt, approval responses on the trailing assistant message are the decisions, and the
/// rest is history.
#[derive(Debug, Clone, PartialEq)]
pub struct Chat {
    messages: Vec<Value>,
}

impl Chat {
    /// Every turn before the one this input resolves to.
    pub fn history(&self) -> Vec<Message> {
        Vercel::from_ui_messages(self.preceding_messages())
    }

    /// The id of the assistant message the response continues, if any.
    pub fn message_id(&self) -> Option<String> {
        latest_of_role(&self.messages, "assistant")?.get("id")?.as_str().map(str::to_string)
    }

    /// The stream protocol for the chat, continuing its trailing assistant message.
    pub fn protocol(&self) -> VercelDataProtocol {
        VercelDataProtocol::new(self.message_id())
    }

    fn preceding_messages(&self) -> &[Value] {
        match latest_of_role(&self.messages, "user") {
            Some(_) => &self.messages[..self.messages.len() - 1],
            None => &self.messages,
        }
    }
}

impl AgentInput for Chat {
    fn message(&self) -> Option<UserMessage> {
        match Vercel::from_ui_message(latest_of_role(&self.messages, "user")?) {
            Ok(Message::User(message)) => Some(message),
            _ => None,
        }
    }

    fn decisions(&self) -> Option<Decisions> {
        let responses = Vercel::approval_responses_from(latest_of_role(self.preceding_messages(), "assistant")?);
        if responses.is_empty() {
            return None;
        }
        Decisions::new(responses).ok()
    }
}

fn latest_of_role<'a>(messages: &'a [Value], role: &str) -> Option<&'a Value> {
    messages.last().filter(|message| message.get("role").and_then(Value::as_str) == Some(role))
}

//! Request bodies for the xAI Responses API (PHP's `BuildsTextRequests`, `MapsMessages`,
//! `MapsTools` and `MapsAttachments`).

use serde_json::{Map, Value, json};

use crate::files::{File, FileKind, FileSource, fallback_filename};
use crate::gateway::StepRequest;
use crate::lab::Lab;
use crate::messages::{AssistantMessage, Message, ToolResultMessage, UserMessage};
use crate::object_schema::ObjectSchema;
use crate::provider_tools::ProviderTool;
use crate::providers::Provider;
use crate::responses::data::ToolCall;
use crate::tool::Tool;
use crate::tool_choice::ToolChoice;
use crate::Error;

/// The body for the current step: a continuation carrying only the tool results once the
/// previous step left a response id, otherwise the full conversation.
pub(super) async fn build_step_body(request: &StepRequest) -> Result<Map<String, Value>, Error> {
    let mut body = Map::new();
    body.insert("model".into(), request.model.clone().into());

    match request.context.continuation_token.as_deref().filter(|t| !t.is_empty()) {
        Some(token) => {
            body.insert("previous_response_id".into(), token.into());
            body.insert("input".into(), Value::Array(extract_tool_results_input(&request.messages)));
        }
        None => {
            body.insert("input".into(), Value::Array(map_messages_to_input(&request.messages, request.instructions.as_deref()).await?));
        }
    }

    merge_shared_options(body, request)
}

fn extract_tool_results_input(messages: &[Message]) -> Vec<Value> {
    match messages.last() {
        Some(Message::ToolResult(message)) => tool_result_items(message),
        _ => Vec::new(),
    }
}

fn tool_result_items(message: &ToolResultMessage) -> Vec<Value> {
    message
        .tool_results
        .iter()
        .map(|result| json!({"type": "function_call_output", "call_id": result.result_id, "output": result.text()}))
        .collect()
}

fn merge_shared_options(mut body: Map<String, Value>, request: &StepRequest) -> Result<Map<String, Value>, Error> {
    let provider = &request.provider;
    let options = request.options.as_ref();

    if !request.tools.is_empty() {
        let choice = match options.and_then(|o| o.tool_choice.as_ref()) {
            Some(choice) => map_tool_choice(choice),
            None => "auto".into(),
        };
        body.insert("tool_choice".into(), choice);
        body.insert("tools".into(), Value::Array(map_tools(&request.tools, provider)?));
    }

    if let Some(schema) = request.schema.as_ref().filter(|s| !s.is_empty()) {
        let strict = options.and_then(|o| o.agent.as_ref()).is_some_and(|a| a.strict());
        let mut schema = ObjectSchema::new(schema.iter().cloned()).strict(strict).to_schema();
        let name = schema.as_object_mut().and_then(|map| map.shift_remove("name")).unwrap_or_else(|| "schema_definition".into());
        body.insert("text".into(), json!({"format": {"type": "json_schema", "name": name, "schema": schema, "strict": strict}}));
    }

    if let Some(max_tokens) = options.and_then(|o| o.max_tokens) {
        body.insert("max_output_tokens".into(), max_tokens.into());
    }
    if let Some(temperature) = options.and_then(|o| o.temperature) {
        body.insert("temperature".into(), temperature.into());
    }
    if let Some(top_p) = options.and_then(|o| o.top_p) {
        body.insert("top_p".into(), top_p.into());
    }

    body.extend(options.and_then(|o| o.provider_options(provider.driver())).unwrap_or_default());
    Ok(body)
}

fn map_tool_choice(choice: &ToolChoice) -> Value {
    match choice.tool_name.as_deref() {
        Some(name) if choice.mode == ToolChoice::TOOL => json!({"type": "function", "name": name}),
        _ => choice.mode.clone().into(),
    }
}

/// PHP's xAI `MapsTools::mapTools()`.
pub fn map_tools(tools: &[std::sync::Arc<dyn Tool>], provider: &Provider) -> Result<Vec<Value>, Error> {
    tools
        .iter()
        .map(|tool| match tool.provider_tool() {
            Some(provider_tool) => map_provider_tool(provider_tool, provider),
            None => Ok(map_tool(tool.as_ref())),
        })
        .collect()
}

/// PHP's `XaiProvider` tool options: code interpreter, file search and web search.
fn map_provider_tool(tool: ProviderTool<'_>, provider: &Provider) -> Result<Value, Error> {
    let xai = Lab::XAI.as_str();
    let mut entry = Map::new();
    match tool {
        ProviderTool::CodeExecution(_) => {
            entry.insert("type".into(), "code_interpreter".into());
        }
        ProviderTool::FileSearch(search) => {
            if !search.filters.is_empty() {
                return Err(Error::invalid("xAI does not support file search metadata filters."));
            }
            entry.insert("type".into(), "file_search".into());
            if !search.ids().is_empty() {
                entry.insert("vector_store_ids".into(), json!(search.ids()));
            }
        }
        ProviderTool::WebSearch(search) => {
            entry.insert("type".into(), "web_search".into());
            if !search.allowed_domains.is_empty() {
                entry.insert("allowed_domains".into(), json!(search.allowed_domains));
            }
        }
        _ => return Err(Error::Runtime(format!("Provider [{}] does not support the [{}] tool.", provider.name(), tool.name()))),
    }
    // PHP's `[...mapped] + $options`: the mapped keys win.
    for (key, value) in tool.provider_options(xai) {
        entry.entry(key).or_insert(value);
    }
    Ok(Value::Object(entry))
}

fn map_tool(tool: &dyn Tool) -> Value {
    let strict = tool.strict();
    let schema = tool.schema();
    let schema = if schema.is_empty() { Value::Object(Map::new()) } else { ObjectSchema::new(schema).strict(strict).to_schema() };

    json!({
        "type": "function",
        "name": tool.name(),
        "description": tool.description(),
        "strict": strict,
        "parameters": {
            "type": "object",
            "properties": schema.get("properties").cloned().unwrap_or_else(|| json!({})),
            "required": schema.get("required").cloned().unwrap_or_else(|| json!([])),
            "additionalProperties": false,
        },
    })
}

/// Map the conversation to Responses API input items.
pub(super) async fn map_messages_to_input(messages: &[Message], instructions: Option<&str>) -> Result<Vec<Value>, Error> {
    let mut input = Vec::new();

    if let Some(instructions) = instructions.filter(|i| !i.trim().is_empty()) {
        input.push(json!({"role": "system", "content": instructions}));
    }

    for message in messages {
        match message {
            Message::User(message) => map_user_message(message, &mut input).await?,
            Message::Assistant(message) => map_assistant_message(message, &mut input),
            Message::ToolResult(message) => input.extend(tool_result_items(message)),
        }
    }

    Ok(input)
}

async fn map_user_message(message: &UserMessage, input: &mut Vec<Value>) -> Result<(), Error> {
    let mut content = vec![json!({"type": "input_text", "text": message.content})];
    for attachment in &message.attachments {
        content.push(map_attachment(attachment).await?);
    }
    input.push(json!({"role": "user", "content": content}));
    Ok(())
}

fn map_assistant_message(message: &AssistantMessage, input: &mut Vec<Value>) {
    let mut seen: Vec<&str> = Vec::new();
    for call in &message.tool_calls {
        let Some(reasoning_id) = call.reasoning_id.as_deref() else { continue };
        if seen.contains(&reasoning_id) {
            continue;
        }
        seen.push(reasoning_id);

        input.push(json!({
            "type": "reasoning",
            "id": reasoning_id,
            "summary": call.reasoning_summary.clone().filter(|s| !s.is_null()).unwrap_or_else(|| json!([])),
        }));
        input.extend(message.tool_calls.iter().filter(|c| c.reasoning_id.as_deref() == Some(reasoning_id)).map(function_call_item));
    }
    input.extend(message.tool_calls.iter().filter(|c| c.reasoning_id.is_none()).map(function_call_item));

    if !message.content.trim().is_empty() {
        input.push(json!({"role": "assistant", "content": [{"type": "output_text", "text": message.content}]}));
    }
}

fn function_call_item(call: &ToolCall) -> Value {
    json!({
        "id": call.id,
        "call_id": call.result_id,
        "type": "function_call",
        "name": call.name,
        "arguments": Value::Object(call.arguments.clone()).to_string(),
    })
}

/// PHP's xAI `MapsAttachments`: an `input_image` or `input_file` content part.
async fn map_attachment(file: &File) -> Result<Value, Error> {
    let data_url = |mime: &str, base64: &str| format!("data:{mime};base64,{base64}");

    Ok(match (file.kind, &file.source) {
        (FileKind::Image, FileSource::Base64(data)) => {
            json!({"type": "input_image", "image_url": data_url(file.declared_mime_type().unwrap_or_default(), data)})
        }
        (FileKind::Image, FileSource::Remote(url)) => json!({"type": "input_image", "image_url": url}),
        (FileKind::Image, FileSource::Local { .. } | FileSource::Stored { .. }) => {
            let mime = file.resolve_mime_type().await.unwrap_or_else(|| "image/png".into());
            json!({"type": "input_image", "image_url": data_url(&mime, &file.base64().await?)})
        }
        (FileKind::Document, FileSource::Provider(id)) => {
            let mut part = json!({"type": "input_file", "file_id": id});
            if let Some(name) = file.name().filter(|n| !n.is_empty()) {
                part["filename"] = name.into();
            }
            part
        }
        (FileKind::Document, FileSource::Base64(data)) => {
            let mime = file.declared_mime_type();
            json!({
                "type": "input_file",
                "file_data": data_url(mime.unwrap_or_default(), data),
                "filename": file.name().unwrap_or_else(|| fallback_filename(mime)),
            })
        }
        (FileKind::Document, FileSource::Remote(url)) => {
            let mut part = json!({"type": "input_file", "file_url": url});
            if let Some(name) = file.name().filter(|n| !n.is_empty()) {
                part["filename"] = name.into();
            }
            part
        }
        (FileKind::Document, FileSource::Local { .. } | FileSource::Stored { .. }) => {
            let mime = file.resolve_mime_type().await;
            json!({
                "type": "input_file",
                "file_data": data_url(mime.as_deref().unwrap_or("application/octet-stream"), &file.base64().await?),
                "filename": file.name(),
            })
        }
        _ => return Err(Error::invalid(format!("Unsupported attachment type [{:?} {:?}]", file.kind, file.source))),
    })
}

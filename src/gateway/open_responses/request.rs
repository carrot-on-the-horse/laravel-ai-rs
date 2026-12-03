//! Request bodies for Open Responses servers: OpenAI's `BuildsTextRequests`, `MapsMessages`
//! and `MapsTools`, with `OpenResponsesGateway`'s overrides.

use serde_json::{Map, Value, json};

use super::OpenResponsesGateway;
use crate::gateway::StepRequest;
use crate::messages::{AssistantMessage, Message, ToolResultMessage, UserMessage};
use crate::object_schema::ObjectSchema;
use crate::provider_tools::ProviderTool;
use crate::providers::Provider;
use crate::responses::data::ToolCall;
use crate::tool::Tool;
use crate::tool_choice::ToolChoice;
use crate::Error;

/// The body for the current step: a stateful continuation once the previous step left a
/// response id, otherwise the full conversation.
pub(super) async fn build_step_body(request: &StepRequest) -> Result<Map<String, Value>, Error> {
    let provider = &request.provider;
    let mut body = Map::new();
    body.insert("model".into(), request.model.clone().into());

    match &request.context.continuation_token {
        Some(token) if !token.is_empty() && !OpenResponsesGateway::is_stateless(provider) => {
            body.insert("previous_response_id".into(), token.clone().into());
            body.insert("input".into(), Value::Array(extract_tool_results_input(&request.messages)));
        }
        _ => {
            body.insert(
                "input".into(),
                Value::Array(map_messages_to_input(&request.messages, request.instructions.as_deref(), provider).await?),
            );
        }
    }

    merge_shared_options(body, request)
}

/// The latest tool results, for a stateful continuation request.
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
        let tools = map_tools(&request.tools);
        if !tools.is_empty() {
            let choice = match options.and_then(|o| o.tool_choice.as_ref()) {
                Some(choice) => map_tool_choice(choice),
                None => "auto".into(),
            };
            body.insert("tool_choice".into(), choice);
            body.insert("tools".into(), Value::Array(tools));
        }
    }

    if let Some(schema) = request.schema.as_ref().filter(|s| !s.is_empty()) {
        let strict = options.and_then(|o| o.agent.as_ref()).is_some_and(|a| a.strict());
        let mut schema = ObjectSchema::new(schema.iter().cloned()).strict(strict).to_schema();
        if let Some(map) = schema.as_object_mut() {
            map.shift_remove("name");
        }
        body.insert(
            "text".into(),
            json!({"format": {"type": "json_schema", "name": "schema_definition", "schema": schema, "strict": strict}}),
        );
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

    let mut provider_options = OpenResponsesGateway::provider_options(options, provider);
    if let (Some(Value::Object(text)), Some(Value::Object(overrides))) = (body.get("text"), provider_options.get("text")) {
        let mut merged = text.clone();
        merged.extend(overrides.clone());
        provider_options.insert("text".into(), Value::Object(merged));
    }
    body.extend(provider_options);

    body.insert("store".into(), (!OpenResponsesGateway::is_stateless(provider)).into());

    Ok(body)
}

fn map_tool_choice(choice: &ToolChoice) -> Value {
    match choice.tool_name.as_deref() {
        Some(name) if choice.mode == ToolChoice::TOOL => json!({"type": "function", "name": name}),
        _ => choice.mode.clone().into(),
    }
}

/// PHP's `MapsTools::mapTools()` after `TextGenerationLoop::toolsSupportedBy()`: Open Responses
/// servers run no provider tools, so those are dropped and a tool search is unwrapped into
/// its deferred tools as plain functions.
fn map_tools(tools: &[std::sync::Arc<dyn Tool>]) -> Vec<Value> {
    let mut mapped = Vec::new();
    for tool in tools {
        match tool.provider_tool() {
            Some(ProviderTool::ToolSearch(search)) => mapped.extend(search.tools.iter().map(|deferred| map_tool(deferred.as_ref()))),
            Some(_) => {}
            None => mapped.push(map_tool(tool.as_ref())),
        }
    }
    mapped
}

/// PHP's OpenAI `MapsTools::mapTool()`.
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
pub(super) async fn map_messages_to_input(messages: &[Message], instructions: Option<&str>, provider: &Provider) -> Result<Vec<Value>, Error> {
    let mut input = Vec::new();

    if let Some(instructions) = instructions.filter(|i| !i.trim().is_empty()) {
        input.push(json!({"role": "system", "content": instructions}));
    }

    for message in messages {
        match message {
            Message::User(message) => map_user_message(message, &mut input, provider).await?,
            Message::Assistant(message) => map_assistant_message(message, &mut input, provider),
            Message::ToolResult(message) => input.extend(tool_result_items(message)),
        }
    }

    // Open Responses requires the item type on every message item.
    for item in &mut input {
        if let Some(item) = item.as_object_mut().filter(|item| !item.contains_key("type") && item.contains_key("role")) {
            let mut typed = Map::new();
            typed.insert("type".into(), "message".into());
            typed.extend(std::mem::take(item));
            *item = typed;
        }
    }

    Ok(input)
}

async fn map_user_message(message: &UserMessage, input: &mut Vec<Value>, provider: &Provider) -> Result<(), Error> {
    let mut content = vec![json!({"type": "input_text", "text": message.content})];
    for attachment in &message.attachments {
        content.push(Value::Object(super::attachments::map_attachment(attachment, provider).await?));
    }
    input.push(json!({"role": "user", "content": content}));
    Ok(())
}

fn map_assistant_message(message: &AssistantMessage, input: &mut Vec<Value>, provider: &Provider) {
    if !message.replay_blocks.is_empty() {
        let stateless = OpenResponsesGateway::is_stateless(provider);
        input.extend(
            message
                .replay_blocks
                .iter()
                // file_search_call items are resolved by id, so the API rejects them when store is false.
                .filter(|block| !stateless || block.get("type").and_then(Value::as_str) != Some("file_search_call"))
                .cloned(),
        );
        return;
    }

    if !message.tool_calls.is_empty() {
        let mut seen: Vec<&str> = Vec::new();
        for call in &message.tool_calls {
            let Some(reasoning_id) = call.reasoning_id.as_deref() else { continue };
            if seen.contains(&reasoning_id) {
                continue;
            }
            seen.push(reasoning_id);

            let mut block = Map::new();
            block.insert("type".into(), "reasoning".into());
            block.insert("id".into(), reasoning_id.into());
            block.insert("summary".into(), call.reasoning_summary.clone().filter(|s| !s.is_null()).unwrap_or_else(|| json!([])));
            if let Some(encrypted) = &call.reasoning_encrypted_content {
                block.insert("encrypted_content".into(), encrypted.clone().into());
            }
            input.push(Value::Object(block));

            for call in message.tool_calls.iter().filter(|c| c.reasoning_id.as_deref() == Some(reasoning_id)) {
                input.push(function_call_item(call));
            }
        }

        for call in message.tool_calls.iter().filter(|c| c.reasoning_id.is_none()) {
            input.push(function_call_item(call));
        }
    }

    if !message.content.trim().is_empty() {
        input.push(json!({"role": "assistant", "content": [{"type": "output_text", "text": message.content}]}));
    }
}

/// A function_call input item, keeping the item id only when OpenAI issued it and its
/// reasoning survived: the API rejects an fc_ item with no reasoning item before it.
fn function_call_item(call: &ToolCall) -> Value {
    let mut item = Map::new();
    if call.reasoning_id.is_some() && call.id.starts_with("fc_") {
        item.insert("id".into(), call.id.clone().into());
    }
    if let Some(result_id) = &call.result_id {
        item.insert("call_id".into(), result_id.clone().into());
    }
    item.insert("type".into(), "function_call".into());
    item.insert("name".into(), call.name.clone().into());
    item.insert("arguments".into(), Value::Object(call.arguments.clone()).to_string().into());
    Value::Object(item)
}

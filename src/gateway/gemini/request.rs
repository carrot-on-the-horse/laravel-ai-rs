//! Interactions API request bodies (PHP's Gemini `BuildsTextRequests`, `MapsMessages`, `MapsTools`).

use std::sync::Arc;

use serde_json::{Map, Value, json};

use super::attachments::map_attachment;
use crate::gateway::StepRequest;
use crate::gateway::options::TextGenerationOptions;
use crate::lab::Lab;
use crate::messages::{AssistantMessage, Message, ToolResultMessage, UserMessage};
use crate::object_schema::ObjectSchema;
use crate::provider_tools::{FileSearch, ProviderTool};
use crate::providers::Provider;
use crate::responses::data::ToolResult;
use crate::tool::Tool;
use crate::tool_choice::ToolChoice;
use crate::Error;

/// The request keys Gemini expects beside the generation config rather than within it.
const TOP_LEVEL_INTERACTION_KEYS: &[&str] = &[
    "agent",
    "agent_config",
    "background",
    "environment",
    "labels",
    "previous_interaction_id",
    "response_format",
    "safety_settings",
    "service_tier",
    "store",
    "user_metadata",
    "webhook_config",
];

/// PHP's `buildStepBody()`: a continuation sends only the tool results, against the stored interaction.
pub(super) async fn build_step_body(request: &StepRequest) -> Result<Map<String, Value>, Error> {
    let Some(previous) = request.context.continuation_token.clone().filter(|t| !t.is_empty()) else {
        let input = map_messages_to_input(&request.messages).await?;
        return assemble_body(request, input);
    };
    let input = match request.messages.last() {
        Some(Message::ToolResult(message)) => function_result_steps(&message.tool_results),
        _ => Vec::new(),
    };
    let mut body = assemble_body(request, input)?;
    body.insert("previous_interaction_id".into(), previous.into());
    Ok(body)
}

/// Whether Gemini will retain the interaction this body describes.
pub(super) fn stores_interaction(body: &Map<String, Value>) -> bool {
    body.get("store") == Some(&Value::Bool(true))
}

fn assemble_body(request: &StepRequest, input: Vec<Value>) -> Result<Map<String, Value>, Error> {
    let provider = &request.provider;
    let options: Option<&TextGenerationOptions> = request.options.as_ref();

    let mut body = Map::new();
    body.insert("model".into(), request.model.clone().into());
    body.insert("input".into(), Value::Array(input));
    // Conversation history is replayed from our own store, so Gemini need not retain it...
    body.insert("store".into(), false.into());

    if let Some(instructions) = request.instructions.as_ref().filter(|i| !i.trim().is_empty()) {
        body.insert("system_instruction".into(), instructions.clone().into());
    }

    if !request.tools.is_empty() {
        body.insert("tools".into(), Value::Array(map_tools(&request.tools, provider)?));
    }

    if let Some(schema) = request.schema.as_ref().filter(|s| !s.is_empty()) {
        body.insert(
            "response_format".into(),
            json!({"type": "text", "mime_type": "application/json", "schema": ObjectSchema::new(schema.iter().cloned()).to_schema()}),
        );
    }

    let mut generation_config = Map::new();
    if let Some(max) = options.and_then(|o| o.max_tokens) {
        generation_config.insert("max_output_tokens".into(), max.into());
    }
    if let Some(temperature) = options.and_then(|o| o.temperature) {
        generation_config.insert("temperature".into(), temperature.into());
    }
    if let Some(top_p) = options.and_then(|o| o.top_p) {
        generation_config.insert("top_p".into(), top_p.into());
    }
    if let Some(choice) = options.and_then(|o| o.tool_choice.as_ref()) {
        generation_config.insert("tool_choice".into(), tool_choice_config(choice));
    }

    let mut provider_options = options.and_then(|o| o.provider_options(provider.driver())).unwrap_or_default();
    for key in ["generation_config", "generationConfig"] {
        if let Some(Value::Object(nested)) = provider_options.get(key).cloned() {
            provider_options.remove(key);
            provider_options.extend(nested);
        }
    }

    for (key, value) in provider_options {
        let snake = snake_case(&key);
        if TOP_LEVEL_INTERACTION_KEYS.contains(&snake.as_str()) {
            body.insert(snake, value);
        } else {
            generation_config.insert(key, value);
        }
    }

    if !generation_config.is_empty() {
        body.insert("generation_config".into(), Value::Object(generation_config));
    }

    Ok(body)
}

/// PHP's `Str::snake()` for option keys.
fn snake_case(key: &str) -> String {
    let mut out = String::new();
    let chars: Vec<char> = key.chars().collect();
    for (i, c) in chars.iter().enumerate() {
        if c.is_uppercase() {
            if i > 0 && !chars[i - 1].is_uppercase() && chars[i - 1] != '_' {
                out.push('_');
            }
            out.extend(c.to_lowercase());
        } else {
            out.push(*c);
        }
    }
    out
}

fn tool_choice_config(choice: &ToolChoice) -> Value {
    match choice.mode.as_str() {
        ToolChoice::NONE => "none".into(),
        ToolChoice::REQUIRED => "any".into(),
        ToolChoice::TOOL => json!({"allowed_tools": {"mode": "any", "tools": [choice.tool_name]}}),
        _ => "auto".into(),
    }
}

/// PHP's `buildFunctionResultSteps()`.
fn function_result_steps(results: &[ToolResult]) -> Vec<Value> {
    results
        .iter()
        .map(|result| {
            json!({
                "type": "function_result",
                "name": result.name,
                "call_id": result.id,
                "result": [{"type": "text", "text": result.text()}],
            })
        })
        .collect()
}

/// PHP's `mapMessagesToInput()`.
pub(super) async fn map_messages_to_input(messages: &[Message]) -> Result<Vec<Value>, Error> {
    let mut input = Vec::new();
    for message in messages {
        match message {
            Message::User(message) => input.push(map_user_message(message).await?),
            Message::Assistant(message) => map_assistant_message(message, &mut input),
            Message::ToolResult(message) => map_tool_result_message(message, &mut input),
        }
    }
    Ok(input)
}

async fn map_user_message(message: &UserMessage) -> Result<Value, Error> {
    // Gemini rejects a text block without text, so an attachment-only message sends none...
    let mut content = Vec::new();
    if !message.content.is_empty() {
        content.push(json!({"type": "text", "text": message.content}));
    }
    for attachment in &message.attachments {
        content.push(map_attachment(attachment).await?);
    }
    Ok(json!({"type": "user_input", "content": content}))
}

fn map_assistant_message(message: &AssistantMessage, input: &mut Vec<Value>) {
    // Gemini requires its own steps, thought steps included, replayed exactly as it returned them...
    if !message.replay_blocks.is_empty() {
        for step in &message.replay_blocks {
            let mut step = step.clone();
            if let Some(arguments) = step.get_mut("arguments") {
                *arguments = as_object(arguments);
            }
            input.push(step);
        }
        return;
    }

    // A signature never rides on a function call, so a persisted turn opens with the rebuilt thought step that held it...
    if let Some(signature) = message.tool_calls.first().and_then(|c| c.thought_signature.as_ref()).filter(|s| !s.is_empty()) {
        input.push(json!({"type": "thought", "signature": signature}));
    }

    if !message.content.is_empty() {
        input.push(json!({"type": "model_output", "content": [{"type": "text", "text": message.content}]}));
    }

    for call in &message.tool_calls {
        input.push(json!({"type": "function_call", "id": call.id, "name": call.name, "arguments": call.arguments}));
    }
}

/// PHP's `(object)` cast: Gemini rejects the empty list an argument-less call decodes to.
fn as_object(value: &Value) -> Value {
    match value {
        Value::Object(_) => value.clone(),
        Value::Array(list) => Value::Object(list.iter().enumerate().map(|(i, v)| (i.to_string(), v.clone())).collect()),
        Value::Null => json!({}),
        other => json!({"scalar": other}),
    }
}

fn map_tool_result_message(message: &ToolResultMessage, input: &mut Vec<Value>) {
    input.extend(function_result_steps(&message.tool_results));
}

/// PHP's `MapsTools::mapTools()`.
pub(super) fn map_tools(tools: &[Arc<dyn Tool>], provider: &Provider) -> Result<Vec<Value>, Error> {
    tools
        .iter()
        .map(|tool| match tool.provider_tool() {
            Some(provider_tool) => map_provider_tool(provider_tool, provider),
            None => Ok(map_tool(tool.as_ref())),
        })
        .collect()
}

fn map_tool(tool: &dyn Tool) -> Value {
    let schema = tool.schema();
    let mut definition = json!({"type": "function", "name": tool.name(), "description": tool.description()});
    if !schema.is_empty() {
        let schema = ObjectSchema::new(schema).to_schema();
        definition["parameters"] = convert_nullable_types(json!({
            "type": "object",
            "properties": schema.get("properties").cloned().unwrap_or_else(|| json!({})),
            "required": schema.get("required").cloned().unwrap_or_else(|| json!([])),
        }));
    }
    definition
}

/// Recursively convert JSON Schema nullable types to OpenAPI-style for Gemini.
pub(super) fn convert_nullable_types(schema: Value) -> Value {
    let Value::Object(mut schema) = schema else { return schema };
    schema.remove("additionalProperties");

    if let Some(Value::Array(types)) = schema.get("type") {
        if types.iter().any(|t| t == "null") {
            let remaining: Vec<Value> = types.iter().filter(|t| *t != "null").cloned().collect();
            if remaining.len() == 1 {
                schema.insert("type".into(), remaining[0].clone());
                schema.insert("nullable".into(), true.into());
            }
        }
    }

    if let Some(Value::Object(properties)) = schema.get("properties").cloned() {
        let converted = properties.into_iter().map(|(k, v)| (k, convert_nullable_types(v))).collect();
        schema.insert("properties".into(), Value::Object(converted));
    }
    if let Some(items @ Value::Object(_)) = schema.get("items").cloned() {
        schema.insert("items".into(), convert_nullable_types(items));
    }

    Value::Object(schema)
}

fn map_provider_tool(tool: ProviderTool<'_>, provider: &Provider) -> Result<Value, Error> {
    let (kind, options) = match &tool {
        ProviderTool::CodeExecution(_) => ("code_execution", tool.provider_options(Lab::Gemini.as_str())),
        ProviderTool::FileSearch(search) => ("file_search", file_search_options(search)?),
        ProviderTool::WebFetch(_) => ("url_context", Map::new()),
        ProviderTool::WebSearch(_) => ("google_search", Map::new()),
        _ => {
            return Err(Error::Runtime(format!("Provider [{}] does not support the [{}] tool.", provider.name(), tool.name())));
        }
    };
    let mut mapped = Map::new();
    mapped.insert("type".into(), kind.into());
    mapped.extend(options);
    Ok(Value::Object(mapped))
}

/// PHP's `GeminiProvider::fileSearchToolOptions()`.
fn file_search_options(search: &FileSearch) -> Result<Map<String, Value>, Error> {
    let mut options = Map::new();
    if !search.ids().is_empty() {
        options.insert("file_search_store_names".into(), json!(search.ids()));
    }
    if !search.filters.is_empty() {
        options.insert("metadata_filter".into(), format_metadata_filter(&search.filters)?.into());
    }
    Ok(options)
}

fn format_metadata_filter(filters: &[Value]) -> Result<String, Error> {
    let format_value = |value: &Value| match value {
        Value::Number(n) => n.to_string(),
        Value::String(s) if s.trim().parse::<f64>().is_ok() => s.clone(),
        Value::String(s) => format!("\"{}\"", s.replace('\\', "\\\\").replace('"', "\\\"")),
        Value::Bool(true) => "\"1\"".into(),
        Value::Bool(false) | Value::Null => "\"\"".into(),
        other => format!("\"{}\"", other.to_string().replace('\\', "\\\\").replace('"', "\\\"")),
    };
    let list = |value: &Value| match value {
        Value::Array(values) => values.clone(),
        other => vec![other.clone()],
    };

    let mut clauses = Vec::new();
    for filter in filters {
        let key = filter["key"].as_str().unwrap_or_default();
        let valid = key.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
            && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.');
        if !valid {
            return Err(Error::invalid(format!("Invalid metadata filter key [{key}].")));
        }
        let value = &filter["value"];
        let clause = match filter["type"].as_str().unwrap_or_default() {
            "eq" => format!("{key}={}", format_value(value)),
            "ne" => format!("{key}!={}", format_value(value)),
            "in" => list(value).iter().map(|v| format!("{key}={}", format_value(v))).collect::<Vec<_>>().join(" OR "),
            "nin" => list(value).iter().map(|v| format!("{key}!={}", format_value(v))).collect::<Vec<_>>().join(" AND "),
            other => return Err(Error::invalid(format!("Unsupported metadata filter type [{other}]."))),
        };
        clauses.push(format!("({clause})"));
    }
    Ok(clauses.join(" AND "))
}

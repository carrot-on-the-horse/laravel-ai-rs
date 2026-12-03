//! Converse request bodies (PHP's `BedrockTextGateway::buildStepBody()` and its helpers).

use std::sync::Arc;

use serde_json::{Map, Value, json};

use super::{STRUCTURED_OUTPUT_TOOL, rejects_forced_tool_choice};
use crate::agent::CacheControl;
use crate::gateway::options::TextGenerationOptions;
use crate::gateway::{SchemaProperties, StepRequest};
use crate::json_schema::Type;
use crate::lab::Lab;
use crate::messages::{AssistantMessage, Message, ToolResultMessage, UserMessage};
use crate::object_schema::ObjectSchema;
use crate::tool::Tool;
use crate::Error;

/// PHP's `buildStepBody()`: the Converse parameters for the current step, without the model
/// (which is part of the URL).
pub async fn build_step_body(request: &StepRequest) -> Result<Value, Error> {
    let messages = format_messages(&request.messages).await?;
    let schema = request.schema.as_ref().filter(|s| !s.is_empty());
    let json_schema = schema.filter(|_| rejects_forced_tool_choice(&request.model));
    let schema_tools = schema.filter(|_| json_schema.is_none()).map(|schema| build_schema_tools(schema, &request.tools));
    let formatted_tools = if schema_tools.is_none() && !request.tools.is_empty() { Some(format_tools(&request.tools)) } else { None };

    build_converse_parameters(
        request.instructions.as_deref(),
        messages,
        schema_tools,
        formatted_tools,
        request.tools.is_empty(),
        request.options.as_ref(),
        request.context.is_final_step,
        json_schema,
    )
}

/// PHP's `buildConverseParameters()`, without the model (which is part of the URL); a JSON
/// schema is given for models that reject a forced tool choice.
#[allow(clippy::too_many_arguments)]
pub fn build_converse_parameters(
    instructions: Option<&str>,
    messages: Vec<Value>,
    schema_tools: Option<Vec<Value>>,
    formatted_tools: Option<Vec<Value>>,
    tools_empty: bool,
    options: Option<&TextGenerationOptions>,
    is_final_step: bool,
    json_schema: Option<&SchemaProperties>,
) -> Result<Value, Error> {
    let mut parameters = Map::new();
    parameters.insert("messages".into(), Value::Array(messages));

    let provider_options = options.and_then(|o| o.provider_options(Lab::Bedrock.as_str())).unwrap_or_default();

    if let Some(instructions) = instructions.filter(|i| !i.is_empty() && *i != "0") {
        parameters.insert("system".into(), json!([{"text": instructions}]));
    }

    if let Some(tool_config) = build_tool_config(schema_tools, formatted_tools, tools_empty, is_final_step) {
        parameters.insert("toolConfig".into(), tool_config);
    }

    let inference = build_inference_config(options);
    if !inference.is_empty() {
        parameters.insert("inferenceConfig".into(), Value::Object(inference));
    }

    parameters.extend(provider_options);

    if let Some(schema) = json_schema {
        push(&mut parameters, "system", json!({"text": json_instruction(schema)}));
    }

    let instructions_cache = options.and_then(|o| o.cache_instructions.as_ref());
    let tools_cache = options.and_then(|o| o.cache_tool_definitions.as_ref());
    let one_hour = |cache: &CacheControl| cache.ttl.as_deref() == Some("1h");
    if instructions_cache.is_some_and(one_hour) && tools_cache.is_some_and(|c| !one_hour(c)) {
        return Err(Error::invalid("A one-hour instructions cache requires the tool definitions cache to also use a one-hour TTL."));
    }

    if let Some(cache) = instructions_cache
        && parameters.get("system").is_some_and(|s| !s.is_null())
    {
        push(&mut parameters, "system", cache_point(cache));
    }

    if let Some(cache) = tools_cache
        && let Some(Value::Array(tools)) = parameters.get_mut("toolConfig").and_then(|config| config.get_mut("tools"))
    {
        tools.push(cache_point(cache));
    }

    Ok(Value::Object(parameters))
}

/// PHP's `buildInferenceConfig()`: the token limit and sampling settings that are set.
pub fn build_inference_config(options: Option<&TextGenerationOptions>) -> Map<String, Value> {
    let mut inference = Map::new();
    if let Some(max_tokens) = options.and_then(|o| o.max_tokens) {
        inference.insert("maxTokens".into(), max_tokens.into());
    }
    if let Some(temperature) = options.and_then(|o| o.temperature) {
        inference.insert("temperature".into(), temperature.into());
    }
    if let Some(top_p) = options.and_then(|o| o.top_p) {
        inference.insert("topP".into(), top_p.into());
    }
    inference
}

/// Append to the list at `key`, creating it (PHP's `$parameters[$key][] = ...`).
fn push(parameters: &mut Map<String, Value>, key: &str, value: Value) {
    match parameters.get_mut(key) {
        Some(Value::Array(items)) => items.push(value),
        _ => {
            parameters.insert(key.into(), json!([value]));
        }
    }
}

/// PHP's `cachePoint()`.
fn cache_point(cache: &CacheControl) -> Value {
    let mut point = json!({"type": "default"});
    if let Some(ttl) = &cache.ttl {
        point["ttl"] = ttl.clone().into();
    }
    json!({"cachePoint": point})
}

fn object_schema(properties: &[(String, Type)]) -> Value {
    ObjectSchema::new(properties.iter().cloned()).to_schema()
}

/// PHP's `jsonInstruction()`.
fn json_instruction(schema: &SchemaProperties) -> String {
    format!(
        "JSON schema:\n{}\n\nYou must answer with only a JSON object that matches the JSON schema above. Do not wrap it in markdown fences or include any other text.",
        object_schema(schema)
    )
}

/// PHP's `buildSchemaTools()`: the synthetic structured-output tool, then the real tools.
pub fn build_schema_tools(schema: &SchemaProperties, tools: &[Arc<dyn Tool>]) -> Vec<Value> {
    let mut schema_tools = vec![json!({
        "toolSpec": {
            "name": STRUCTURED_OUTPUT_TOOL,
            "description": "Return the response as a structured JSON object matching the provided schema.",
            "inputSchema": {"json": object_schema(schema)},
        },
    })];
    schema_tools.extend(format_tools(tools));
    schema_tools
}

/// PHP's `buildToolConfig()`: a schema forces the synthetic tool only on the final step, so
/// real tools may run first.
pub fn build_tool_config(schema_tools: Option<Vec<Value>>, formatted_tools: Option<Vec<Value>>, tools_empty: bool, is_final_step: bool) -> Option<Value> {
    if let Some(tools) = schema_tools {
        let choice = if is_final_step || tools_empty { json!({"tool": {"name": STRUCTURED_OUTPUT_TOOL}}) } else { json!({"auto": {}}) };
        return Some(json!({"tools": tools, "toolChoice": choice}));
    }
    formatted_tools.map(|tools| json!({"tools": tools}))
}

/// PHP's `formatTools()`: function tools only.
pub fn format_tools(tools: &[Arc<dyn Tool>]) -> Vec<Value> {
    tools
        .iter()
        .filter(|tool| tool.provider_tool().is_none())
        .map(|tool| {
            json!({
                "toolSpec": {
                    "name": tool.name(),
                    "description": tool.description(),
                    "inputSchema": {"json": object_schema(&tool.schema())},
                },
            })
        })
        .collect()
}

/// PHP's `formatMessages()`.
pub async fn format_messages(messages: &[Message]) -> Result<Vec<Value>, Error> {
    let mut formatted = Vec::with_capacity(messages.len());
    for message in messages {
        formatted.push(match message {
            Message::Assistant(message) => format_assistant_message(message),
            Message::ToolResult(message) => format_tool_result_message(message),
            Message::User(message) => format_user_message(message).await?,
        });
    }
    Ok(formatted)
}

/// PHP's `formatAssistantMessage()`: the replayed content blocks when there are some.
pub fn format_assistant_message(message: &AssistantMessage) -> Value {
    if !message.replay_blocks.is_empty() {
        return json!({"role": "assistant", "content": ensure_tool_input_is_object(&message.replay_blocks)});
    }

    let mut content = Vec::new();
    if !message.content.is_empty() && message.content != "0" {
        content.push(json!({"text": message.content}));
    }
    for call in &message.tool_calls {
        content.push(json!({"toolUse": {"toolUseId": call.id, "name": call.name, "input": call.arguments}}));
    }
    json!({"role": "assistant", "content": content})
}

/// PHP's `ensureToolInputIsObject()`: an empty tool input is sent as an object.
fn ensure_tool_input_is_object(content: &[Value]) -> Vec<Value> {
    content
        .iter()
        .map(|block| {
            let mut block = block.clone();
            if let Some(tool_use) = block.get_mut("toolUse").and_then(Value::as_object_mut)
                && !tool_use.get("input").is_some_and(Value::is_object)
            {
                tool_use.insert("input".into(), json!({}));
            }
            block
        })
        .collect()
}

pub fn format_tool_result_message(message: &ToolResultMessage) -> Value {
    let content: Vec<Value> = message
        .tool_results
        .iter()
        .map(|result| json!({"toolResult": {"toolUseId": result.id, "content": [{"text": result.text()}]}}))
        .collect();
    json!({"role": "user", "content": content})
}

pub async fn format_user_message(message: &UserMessage) -> Result<Value, Error> {
    let mut content = vec![json!({"text": message.content})];
    for attachment in &message.attachments {
        content.push(super::attachments::map_attachment(attachment).await?);
    }
    Ok(json!({"role": "user", "content": content}))
}

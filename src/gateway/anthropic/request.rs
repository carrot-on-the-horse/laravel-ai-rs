//! Request bodies for the Messages API (PHP's `BuildsTextRequests`, `MapsMessages`, `MapsTools`).

use std::sync::Arc;

use serde_json::{Map, Value, json};

use super::attachments::map_attachment;
use super::schema_sanitizer::sanitize;
use crate::agent::CacheControl;
use crate::gateway::options::TextGenerationOptions;
use crate::gateway::{StepContext, StepRequest};
use crate::lab::Lab;
use crate::messages::{AssistantMessage, Message, ToolResultMessage, UserMessage};
use crate::object_schema::ObjectSchema;
use crate::provider_tools::ProviderTool;
use crate::providers::Provider;
use crate::tool::Tool;
use crate::tool_choice::ToolChoice;
use crate::Error;

const TOOL_SEARCH_TOOL_VERSION: &str = "20251119";
const STRUCTURED_OUTPUT_TOOL: &str = "output_structured_data";

/// PHP's `buildTextRequestBody()`.
pub(super) async fn build_body(request: &StepRequest) -> Result<Map<String, Value>, Error> {
    let provider = &request.provider;
    let options = request.options.as_ref();

    let mut body = Map::new();
    body.insert("model".into(), request.model.clone().into());
    body.insert("messages".into(), Value::Array(map_messages(&request.messages).await?));
    body.insert("max_tokens".into(), options.and_then(|o| o.max_tokens).unwrap_or(64_000).into());

    let mut provider_options = options.and_then(|o| o.provider_options(provider.driver())).unwrap_or_default();

    if let Some(instructions) = request.instructions.as_ref().filter(|i| !i.trim().is_empty()) {
        body.insert("system".into(), instructions.clone().into());
    }

    let mut mapped_tools = if request.tools.is_empty() { Vec::new() } else { map_tools(&request.tools, provider)? };
    let schema = request.schema.as_ref().filter(|s| !s.is_empty());
    let tool_choice = options.and_then(|o| o.tool_choice.as_ref());

    if let Some(schema) = schema.filter(|_| supports_native_structured_output(provider)) {
        let schema = sanitize(ObjectSchema::new(schema.iter().cloned()).to_schema());
        body.insert("output_config".into(), json!({"format": {"type": "json_schema", "schema": schema}}));
        if !mapped_tools.is_empty() {
            body.insert("tools".into(), Value::Array(mapped_tools));
            body.insert("tool_choice".into(), resolve_tool_choice(false, &request.tools, &provider_options, tool_choice)?);
        }
    } else {
        if let Some(schema) = schema {
            mapped_tools.push(structured_output_tool(schema));
        }
        if !mapped_tools.is_empty() {
            body.insert("tools".into(), Value::Array(mapped_tools));
            body.insert("tool_choice".into(), resolve_tool_choice(schema.is_some(), &request.tools, &provider_options, tool_choice)?);
        }
    }

    if supports_sampling_parameters(&request.model) {
        let temperature = options.and_then(|o| o.temperature);
        if let Some(temperature) = temperature {
            body.insert("temperature".into(), temperature.into());
        }
        if let Some(top_p) = options.and_then(|o| o.top_p).filter(|_| temperature.is_none()) {
            body.insert("top_p".into(), top_p.into());
        }
    }

    if let (Some(Value::Object(output_config)), Some(Value::Object(overrides))) =
        (body.get("output_config"), provider_options.get("output_config"))
    {
        let mut merged = output_config.clone();
        merged.extend(overrides.clone());
        provider_options.insert("output_config".into(), Value::Object(merged));
    }

    body.extend(provider_options);
    apply_prompt_cache_breakpoints(body, options)
}

fn supports_native_structured_output(provider: &Provider) -> bool {
    match provider.config().get("use_native_structured_output") {
        Some(value) => truthy(value),
        None => true,
    }
}

/// PHP's `(bool)` cast of a config value.
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !s.is_empty() && s != "0",
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Only older models accept `temperature` and `top_p`.
fn supports_sampling_parameters(model: &str) -> bool {
    // PHP: /^claude-(3-|(opus|sonnet|haiku)-4(-[0-6])?(-\d{8})?$)/
    let Some(rest) = model.strip_prefix("claude-") else { return false };
    if rest.starts_with("3-") {
        return true;
    }
    let Some(rest) = ["opus-4", "sonnet-4", "haiku-4"].iter().find_map(|family| rest.strip_prefix(family)) else {
        return false;
    };
    let mut rest = rest;
    if let Some(minor) = rest.strip_prefix('-') {
        let bytes = minor.as_bytes();
        if !bytes.is_empty() && (b'0'..=b'6').contains(&bytes[0]) && (bytes.len() == 1 || bytes[1] == b'-') {
            rest = &minor[1..];
        }
    }
    match rest.strip_prefix('-') {
        None => rest.is_empty(),
        Some(date) => date.len() == 8 && date.bytes().all(|b| b.is_ascii_digit()),
    }
}

fn resolve_tool_choice(
    has_schema: bool,
    tools: &[Arc<dyn Tool>],
    provider_options: &Map<String, Value>,
    choice: Option<&ToolChoice>,
) -> Result<Value, Error> {
    let thinking = provider_options.contains_key("thinking");
    if has_schema {
        if thinking {
            return Ok(json!({"type": "auto"}));
        }
        return Ok(if tools.is_empty() { json!({"type": "tool", "name": STRUCTURED_OUTPUT_TOOL}) } else { json!({"type": "any"}) });
    }
    let Some(choice) = choice else {
        return Ok(json!({"type": "auto"}));
    };
    if thinking && (choice.mode == ToolChoice::REQUIRED || choice.mode == ToolChoice::TOOL) {
        return Err(Error::invalid(
            "Anthropic cannot force tool use while extended thinking is enabled. Use ToolChoice::auto or ToolChoice::none, or disable thinking.",
        ));
    }
    Ok(match choice.mode.as_str() {
        ToolChoice::NONE => json!({"type": "none"}),
        ToolChoice::REQUIRED => json!({"type": "any"}),
        ToolChoice::TOOL => json!({"type": "tool", "name": choice.tool_name}),
        _ => json!({"type": "auto"}),
    })
}

fn structured_output_tool(schema: &[(String, crate::json_schema::Type)]) -> Value {
    let schema = ObjectSchema::new(schema.iter().cloned()).to_schema();
    json!({
        "name": STRUCTURED_OUTPUT_TOOL,
        "description": "Output the structured data matching the required schema.",
        "input_schema": {
            "type": "object",
            "properties": schema.get("properties").cloned().unwrap_or_else(|| json!({})),
            "required": schema.get("required").cloned().unwrap_or_else(|| json!([])),
        },
    })
}

fn cache_control(ttl: Option<&str>) -> Value {
    let mut control = Map::new();
    control.insert("type".into(), "ephemeral".into());
    if let Some(ttl) = ttl.filter(|t| !t.is_empty()) {
        control.insert("ttl".into(), ttl.into());
    }
    Value::Object(control)
}

fn apply_prompt_cache_breakpoints(mut body: Map<String, Value>, options: Option<&TextGenerationOptions>) -> Result<Map<String, Value>, Error> {
    let instructions = options.and_then(|o| o.cache_instructions.as_ref());
    let tools = options.and_then(|o| o.cache_tool_definitions.as_ref());
    ensure_valid_prompt_cache_order(&body, instructions, tools)?;

    if let (Some(system), Some(cache)) = (body.get("system").cloned(), instructions) {
        let mut blocks = match system {
            Value::String(text) => vec![json!({"type": "text", "text": text})],
            Value::Array(blocks) => blocks,
            other => vec![other],
        };
        if let Some(Value::Object(last)) = blocks.last_mut() {
            last.insert("cache_control".into(), cache_control(cache.ttl.as_deref()));
        }
        body.insert("system".into(), Value::Array(blocks));
    }

    if let (Some(Value::Array(definitions)), Some(cache)) = (body.get_mut("tools"), tools) {
        let last = definitions.iter().rposition(|tool| tool.get("defer_loading").and_then(Value::as_bool) != Some(true));
        if let Some(Value::Object(tool)) = last.and_then(|index| definitions.get_mut(index)) {
            tool.insert("cache_control".into(), cache_control(cache.ttl.as_deref()));
        }
    }

    Ok(body)
}

fn ensure_valid_prompt_cache_order(body: &Map<String, Value>, instructions: Option<&CacheControl>, tools: Option<&CacheControl>) -> Result<(), Error> {
    let one_hour = |cache: &CacheControl| cache.ttl.as_deref() == Some("1h");
    if instructions.is_some_and(one_hour) && tools.is_some_and(|t| !one_hour(t)) {
        return Err(Error::invalid("A one-hour instructions cache requires the tool definitions cache to also use a one-hour TTL."));
    }
    let automatic_one_hour = body.get("cache_control").and_then(|c| c.get("ttl")).and_then(Value::as_str) == Some("1h");
    if automatic_one_hour && (instructions.is_some_and(|c| !one_hour(c)) || tools.is_some_and(|c| !one_hour(c))) {
        return Err(Error::invalid("A one-hour automatic cache requires all explicit cache breakpoints to also use a one-hour TTL."));
    }
    Ok(())
}

/// PHP's `withContainer()`: reuse the code execution container a paused step left.
pub(super) fn with_container(mut body: Map<String, Value>, context: &StepContext) -> Map<String, Value> {
    let Some(token) = context.continuation_token.as_ref().filter(|t| !t.is_empty()) else {
        return body;
    };
    match body.get_mut("container") {
        Some(Value::Object(container)) => {
            if container.get("id").is_none_or(Value::is_null) {
                container.insert("id".into(), token.clone().into());
            }
        }
        Some(Value::Null) | None => {
            body.insert("container".into(), token.clone().into());
        }
        Some(_) => {}
    }
    body
}

/// PHP's `withEagerInputStreaming()`: stream function tool input as it is generated.
pub(super) fn with_eager_input_streaming(mut body: Map<String, Value>) -> Map<String, Value> {
    if let Some(Value::Array(tools)) = body.get_mut("tools") {
        for tool in tools.iter_mut() {
            if let Value::Object(tool) = tool
                && !tool.contains_key("type")
            {
                tool.insert("eager_input_streaming".into(), true.into());
            }
        }
    }
    body
}

/// PHP's `mapMessages()`.
pub(super) async fn map_messages(messages: &[Message]) -> Result<Vec<Value>, Error> {
    let mut mapped = Vec::new();
    for message in messages {
        match message {
            Message::User(message) => mapped.push(map_user_message(message).await?),
            Message::Assistant(message) => {
                if let Some(message) = map_assistant_message(message) {
                    mapped.push(message);
                }
            }
            Message::ToolResult(message) => mapped.push(map_tool_result_message(message)),
        }
    }
    Ok(mapped)
}

async fn map_user_message(message: &UserMessage) -> Result<Value, Error> {
    let mut content = Vec::new();
    for attachment in &message.attachments {
        content.push(Value::Object(map_attachment(attachment).await?));
    }
    content.push(json!({"type": "text", "text": message.content}));
    Ok(json!({"role": "user", "content": content}))
}

fn map_assistant_message(message: &AssistantMessage) -> Option<Value> {
    if !message.replay_blocks.is_empty() {
        return Some(json!({"role": "assistant", "content": ensure_tool_input_is_object(&message.replay_blocks)}));
    }

    // Reasoning a step did not replay verbatim is dropped rather than rebuilt as a thinking
    // block, which Anthropic rejects without the signature it issued.
    let mut content = Vec::new();
    if !message.content.is_empty() {
        content.push(json!({"type": "text", "text": message.content}));
    }
    for call in &message.tool_calls {
        content.push(json!({"type": "tool_use", "id": call.id, "name": call.name, "input": call.arguments}));
    }
    (!content.is_empty()).then(|| json!({"role": "assistant", "content": content}))
}

fn map_tool_result_message(message: &ToolResultMessage) -> Value {
    let content: Vec<Value> = message
        .tool_results
        .iter()
        .map(|result| {
            let mut block = json!({"type": "tool_result", "tool_use_id": result.id, "content": result.text()});
            if result.failed {
                block["is_error"] = true.into();
            }
            block
        })
        .collect();
    json!({"role": "user", "content": content})
}

fn ensure_tool_input_is_object(blocks: &[Value]) -> Vec<Value> {
    blocks
        .iter()
        .map(|block| {
            let mut block = block.clone();
            let is_tool_use = matches!(block.get("type").and_then(Value::as_str), Some("tool_use" | "server_tool_use"));
            if is_tool_use && let Value::Object(map) = &mut block {
                let input = match map.get("input") {
                    Some(Value::Object(input)) => Value::Object(input.clone()),
                    Some(Value::Array(list)) => {
                        Value::Object(list.iter().enumerate().map(|(i, v)| (i.to_string(), v.clone())).collect())
                    }
                    _ => json!({}),
                };
                map.insert("input".into(), input);
            }
            block
        })
        .collect()
}

/// PHP's `MapsTools::mapTools()`.
pub(super) fn map_tools(tools: &[Arc<dyn Tool>], provider: &Provider) -> Result<Vec<Value>, Error> {
    let mut mapped = Vec::new();
    for tool in tools {
        match tool.provider_tool() {
            Some(ProviderTool::ToolSearch(search)) => {
                if search.tools.is_empty() {
                    continue;
                }
                let strategy = if search.strategy.as_deref() == Some("bm25") { "bm25" } else { "regex" };
                let mut entry = Map::new();
                entry.insert("type".into(), format!("tool_search_tool_{strategy}_{TOOL_SEARCH_TOOL_VERSION}").into());
                entry.insert("name".into(), format!("tool_search_tool_{strategy}").into());
                let mut options = ProviderTool::ToolSearch(search).provider_options(Lab::Anthropic.as_str());
                for key in ["strategy", "type", "name"] {
                    options.shift_remove(key);
                }
                entry.extend(options);
                mapped.push(Value::Object(entry));
                mapped.extend(search.tools.iter().map(|deferred| map_tool(deferred.as_ref(), provider, true)));
            }
            Some(provider_tool) => mapped.push(map_provider_tool(provider_tool)?),
            None => mapped.push(map_tool(tool.as_ref(), provider, false)),
        }
    }
    Ok(mapped)
}

fn map_tool(tool: &dyn Tool, provider: &Provider, defer: bool) -> Value {
    let strict = tool.strict() && supports_native_structured_output(provider);
    let schema = tool.schema();

    let mut input_schema = Map::new();
    input_schema.insert("type".into(), "object".into());
    input_schema.insert("properties".into(), json!({}));
    if !schema.is_empty() {
        let mut schema = ObjectSchema::new(schema).to_schema();
        if strict {
            schema = sanitize(schema);
        }
        input_schema.insert("properties".into(), schema.get("properties").cloned().unwrap_or_else(|| json!({})));
        input_schema.insert("required".into(), schema.get("required").cloned().unwrap_or_else(|| json!([])));
    }

    if strict {
        input_schema.insert("additionalProperties".into(), false.into());
    }
    let mut definition = Map::new();
    definition.insert("name".into(), tool.name().into());
    definition.insert("description".into(), tool.description().into());
    definition.insert("input_schema".into(), Value::Object(input_schema));
    if strict {
        definition.insert("strict".into(), true.into());
    }
    if defer {
        definition.insert("defer_loading".into(), true.into());
    }
    Value::Object(definition)
}

fn map_provider_tool(tool: ProviderTool<'_>) -> Result<Value, Error> {
    let anthropic = Lab::Anthropic.as_str();
    let (ty, name, options) = match tool {
        ProviderTool::CodeExecution(_) => ("code_execution_20260120", "code_execution", tool.provider_options(anthropic)),
        ProviderTool::WebFetch(fetch) => {
            ("web_fetch_20250910", "web_fetch", search_options(fetch.max_fetches, &fetch.allowed_domains, None, tool.provider_options(anthropic)))
        }
        ProviderTool::WebSearch(search) => {
            let location = search.has_location().then(|| {
                let mut location = Map::new();
                location.insert("type".into(), "approximate".into());
                for (key, value) in [("city", &search.city), ("region", &search.region), ("country", &search.country)] {
                    if let Some(value) = value.as_ref().filter(|v| !v.is_empty()) {
                        location.insert(key.into(), value.clone().into());
                    }
                }
                Value::Object(location)
            });
            (
                "web_search_20250305",
                "web_search",
                search_options(search.max_searches, &search.allowed_domains, location, tool.provider_options(anthropic)),
            )
        }
        _ => return Err(Error::Logic(format!("Provider tool [{}] is not supported by Anthropic.", tool.name()))),
    };
    let mut entry = Map::new();
    entry.insert("type".into(), ty.into());
    entry.insert("name".into(), name.into());
    entry.extend(options);
    Ok(Value::Object(entry))
}

/// `AnthropicProvider::webSearchToolOptions()` / `webFetchToolOptions()`: the mapped keys win
/// over provider options (PHP's `array_filter([...]) + $options`).
fn search_options(max: Option<u32>, domains: &[String], location: Option<Value>, options: Map<String, Value>) -> Map<String, Value> {
    let mut mapped = Map::new();
    if let Some(max) = max.filter(|m| *m != 0) {
        mapped.insert("max_uses".into(), max.into());
    }
    if !domains.is_empty() {
        mapped.insert("allowed_domains".into(), json!(domains));
    }
    if let Some(location) = location {
        mapped.insert("user_location".into(), location);
    }
    for (key, value) in options {
        mapped.entry(key).or_insert(value);
    }
    mapped
}

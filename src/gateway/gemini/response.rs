//! Interactions API responses (PHP's Gemini `ParsesTextResponses`).

use serde_json::{Map, Value};

use crate::gateway::{StepResponse, decode_structured_output};
use crate::gateway::text_loop::join_reasoning;
use crate::providers::Provider;
use crate::responses::data::{FinishReason, Meta, ProviderToolCall, TextUsage, ToolCall, UrlCitation};
use crate::Error;

/// The step types Gemini derives from our own request rather than the model's turn.
const REQUEST_STEP_TYPES: &[&str] = &["user_input", "function_result"];

fn step_type(step: &Value) -> &str {
    step.get("type").and_then(Value::as_str).unwrap_or_default()
}

pub(super) fn validate_text_response(data: &Value) -> Result<(), Error> {
    let empty = match data {
        Value::Null => true,
        Value::Object(map) => map.is_empty(),
        Value::Array(list) => list.is_empty(),
        _ => false,
    };
    if empty || data.get("error").is_some() {
        return Err(Error::Ai(format!(
            "Gemini Error: [{}] {}",
            data.pointer("/error/code").map(scalar).unwrap_or_else(|| "unknown".into()),
            data.pointer("/error/message").and_then(Value::as_str).unwrap_or("Unknown Gemini error."),
        )));
    }

    let errors = data.get("errors").and_then(Value::as_array).cloned().unwrap_or_default();
    let status = data.get("status").and_then(Value::as_str).unwrap_or_default();
    // A withheld answer is reported as a finish reason rather than thrown...
    if matches!(status, "failed" | "cancelled") && !was_blocked(&errors) {
        return Err(Error::Ai(format!(
            "Gemini Error: [{}] {}",
            errors.first().and_then(|e| e.get("code")).map(scalar).unwrap_or_else(|| status.to_string()),
            errors.first().and_then(|e| e.get("message")).and_then(Value::as_str).unwrap_or("The Gemini interaction did not complete."),
        )));
    }
    Ok(())
}

fn scalar(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

pub(super) fn steps_of(data: &Value) -> Vec<Value> {
    data.get("steps").and_then(Value::as_array).cloned().unwrap_or_default()
}

pub(super) fn parse_text_response(data: &Value, provider: &Provider, model: &str, structured: bool, stored: bool) -> StepResponse {
    let steps = steps_of(data);
    let text = extract_text(&steps);
    let function_calls = function_call_steps(&steps);
    StepResponse {
        structured: structured.then(|| decode_structured_output(Some(&text))),
        continuation_token: continuation_token(data, stored),
        replay_blocks: replayable_steps(&steps),
        reasoning: extract_reasoning(&steps),
        provider_tool_calls: extract_provider_tool_calls(&steps),
        ..StepResponse::new(
            text,
            map_tool_calls(&function_calls, thought_signature(&steps)),
            extract_finish_reason(data, &function_calls),
            extract_usage(data),
            Meta { citations: extract_citations(&steps), ..Meta::new(provider.name(), model) },
        )
    }
}

/// Only a stored interaction can be continued from.
pub(super) fn continuation_token(data: &Value, stored: bool) -> Option<String> {
    stored.then(|| data.get("id").and_then(Value::as_str).map(str::to_string)).flatten()
}

pub(super) fn replayable_steps(steps: &[Value]) -> Vec<Value> {
    steps.iter().filter(|s| !REQUEST_STEP_TYPES.contains(&step_type(s))).cloned().collect()
}

/// The `_call` / `_result` suffix of a provider tool step, if it is one.
pub(super) fn provider_tool_kind(step: &Value) -> Option<String> {
    let ty = step_type(step);
    if matches!(ty, "function_call" | "function_result") {
        return None;
    }
    ty.strip_suffix("_call").or_else(|| ty.strip_suffix("_result")).map(str::to_string)
}

pub(super) fn extract_provider_tool_calls(steps: &[Value]) -> Vec<ProviderToolCall> {
    steps
        .iter()
        .filter_map(|step| {
            let kind = provider_tool_kind(step)?;
            Some(ProviderToolCall {
                id: step.get("id").map(scalar).unwrap_or_default(),
                kind,
                data: step.as_object().cloned().unwrap_or_default(),
            })
        })
        .collect()
}

fn is_thinking_step(step: &Value) -> bool {
    step_type(step) == "thought"
}

pub(super) fn extract_reasoning(steps: &[Value]) -> String {
    let texts: Vec<String> = steps.iter().filter(|s| is_thinking_step(s)).map(text_of).collect();
    join_reasoning(texts.iter().map(String::as_str))
}

pub(super) fn extract_text(steps: &[Value]) -> String {
    steps.iter().filter(|s| step_type(s) == "model_output").map(text_of).collect()
}

/// The step's text blocks, which thought steps carry as a summary.
fn text_of(step: &Value) -> String {
    let blocks = step.get("summary").or_else(|| step.get("content"));
    blocks
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|block| block.get("text"))
        .map(scalar)
        .collect()
}

pub(super) fn function_call_steps(steps: &[Value]) -> Vec<Value> {
    steps.iter().filter(|s| step_type(s) == "function_call").cloned().collect()
}

pub(super) fn map_tool_calls(steps: &[Value], thought_signature: Option<String>) -> Vec<ToolCall> {
    steps
        .iter()
        .map(|step| {
            let id = step.get("id").and_then(Value::as_str).map(str::to_string).unwrap_or_else(crate::support::uuid);
            ToolCall {
                id: id.clone(),
                name: step.get("name").and_then(Value::as_str).unwrap_or_default().to_string(),
                arguments: decode_arguments(step.get("arguments")),
                result_id: Some(id),
                thought_signature: thought_signature.clone(),
                ..ToolCall::default()
            }
        })
        .collect()
}

/// The signature of the turn's last thought step, which the next request must replay beside its calls.
pub(super) fn thought_signature(steps: &[Value]) -> Option<String> {
    steps
        .iter()
        .filter(|s| is_thinking_step(s))
        .filter_map(|s| s.get("signature").and_then(Value::as_str))
        .filter(|s| !s.is_empty())
        .last()
        .map(str::to_string)
}

/// Function call arguments, which stream as a partial JSON string.
pub(super) fn decode_arguments(arguments: Option<&Value>) -> Map<String, Value> {
    match arguments {
        Some(Value::Object(map)) => map.clone(),
        Some(Value::String(s)) if !s.trim().is_empty() => {
            serde_json::from_str::<Value>(s).ok().and_then(|v| v.as_object().cloned()).unwrap_or_default()
        }
        _ => Map::new(),
    }
}

pub(super) fn extract_citations(steps: &[Value]) -> Vec<UrlCitation> {
    let mut citations: Vec<UrlCitation> = Vec::new();
    for step in steps {
        // A stream parks its annotations on the step rather than on the text block they belong to...
        let mut annotations: Vec<Value> = step.get("annotations").and_then(Value::as_array).cloned().unwrap_or_default();
        for block in step.get("content").and_then(Value::as_array).into_iter().flatten() {
            annotations.extend(block.get("annotations").and_then(Value::as_array).cloned().unwrap_or_default());
        }
        for annotation in annotations {
            if step_type(&annotation) != "url_citation" {
                continue;
            }
            let url = annotation.get("url").and_then(Value::as_str).unwrap_or_default();
            if citations.iter().any(|c| c.url == url) {
                continue;
            }
            citations.push(UrlCitation::new(url, annotation.get("title").and_then(Value::as_str)));
        }
    }
    citations
}

pub(super) fn extract_usage(data: &Value) -> TextUsage {
    let usage = data.get("usage").cloned().unwrap_or_default();
    let number = |key: &str| usage.get(key).and_then(Value::as_u64);
    let reasoning = number("total_thought_tokens");
    // Gemini reports thought tokens outside the output token count...
    TextUsage {
        input_tokens: number("total_input_tokens").unwrap_or(0),
        output_tokens: number("total_output_tokens").unwrap_or(0) + reasoning.unwrap_or(0),
        cache_read_input_tokens: number("total_cached_tokens"),
        cache_write_input_tokens: None,
        reasoning_tokens: reasoning,
    }
}

pub(super) fn extract_finish_reason(data: &Value, function_calls: &[Value]) -> FinishReason {
    if !function_calls.is_empty() {
        return FinishReason::ToolCalls;
    }
    if was_blocked(data.get("errors").and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default()) {
        return FinishReason::ContentFilter;
    }
    match data.get("status").and_then(Value::as_str).unwrap_or_default() {
        "completed" => FinishReason::Stop,
        "incomplete" => FinishReason::Length,
        "requires_action" => FinishReason::ToolCalls,
        _ => FinishReason::Unknown,
    }
}

/// Whether the interaction failed because Gemini withheld the content.
fn was_blocked(errors: &[Value]) -> bool {
    errors.iter().any(|error| {
        let haystack = format!(
            "{} {}",
            error.get("code").map(scalar).unwrap_or_default(),
            error.get("message").and_then(Value::as_str).unwrap_or_default()
        )
        .to_lowercase();
        ["safety", "blocked", "blocklist", "prohibited", "recitation"].iter().any(|needle| haystack.contains(needle))
    })
}

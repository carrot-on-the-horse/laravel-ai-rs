//! Parsing Open Responses results (OpenAI's `ParsesTextResponses` with
//! `OpenResponsesGateway`'s overrides).

use serde_json::{Map, Value};

use crate::gateway::StepResponse;
use crate::gateway::decode_structured_output;
use crate::gateway::text_loop::join_reasoning;
use crate::providers::Provider;
use crate::responses::data::{FinishReason, Meta, ProviderToolCall, TextUsage, ToolCall, UrlCitation};
use crate::Error;

/// PHP's `OpenResponsesGateway::validateTextResponse()`: reject a body that is not a JSON
/// object, reports an error, or a response that failed.
pub(super) fn validate_text_response(data: &Value) -> Result<(), Error> {
    let empty = data.as_object().is_none_or(Map::is_empty);
    let error = data.get("error").filter(|e| !e.is_null());
    if empty || error.is_some() {
        let error = error.and_then(Value::as_object);
        let filled = |key: &str| error.and_then(|e| e.get(key)).and_then(Value::as_str).filter(|v| !v.is_empty());
        let (code, message) = match error {
            Some(e) => (
                filled("code").or_else(|| filled("type")).unwrap_or("unknown"),
                e.get("message").and_then(Value::as_str).unwrap_or("Unknown Open Responses error."),
            ),
            None => ("unknown", "Unknown Open Responses error."),
        };
        return Err(Error::Ai(format!("Open Responses Error: [{code}] {message}")));
    }
    if data.get("status").and_then(Value::as_str) == Some("failed") {
        return Err(Error::Ai("Open Responses Error: [unknown] The response failed without an error message.".into()));
    }
    Ok(())
}

fn str_at<'a>(data: &'a Value, pointer: &str) -> Option<&'a str> {
    data.pointer(pointer).and_then(Value::as_str)
}

fn output_items(data: &Value) -> &[Value] {
    data.get("output").and_then(Value::as_array).map(Vec::as_slice).unwrap_or_default()
}

fn item_type(item: &Value) -> &str {
    item.get("type").and_then(Value::as_str).unwrap_or_default()
}

/// Parse a response into a single step.
pub(super) fn parse_text_response(data: &Value, provider: &Provider, structured: bool) -> StepResponse {
    let output = output_items(data);
    let text = extract_text(output);
    let mut meta = Meta::new(provider.name(), data.get("model").and_then(Value::as_str).unwrap_or_default());
    meta.citations = extract_citations(output);

    StepResponse {
        structured: structured.then(|| decode_structured_output(Some(&text))),
        continuation_token: Some(data.get("id").and_then(Value::as_str).unwrap_or_default().to_string()),
        replay_blocks: output.iter().filter(|item| item.is_object()).cloned().collect(),
        reasoning: extract_reasoning(output),
        provider_tool_calls: extract_provider_tool_calls(output),
        ..StepResponse::new(text, map_tool_calls_with_reasoning(output), extract_finish_reason(data), extract_usage(data), meta)
    }
}

/// The text of every output text part, since Open Responses servers may split a reply across
/// several message items.
pub(super) fn extract_text(output: &[Value]) -> String {
    output
        .iter()
        .filter(|item| item.is_object() && item.get("type").and_then(Value::as_str).unwrap_or("message") == "message")
        .flat_map(|item| item.get("content").and_then(Value::as_array).into_iter().flatten())
        .filter(|part| part.is_object() && part.get("type").and_then(Value::as_str).unwrap_or("output_text") == "output_text")
        .map(|part| match part.get("text") {
            Some(Value::String(text)) => text.clone(),
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        })
        .collect()
}

fn joined_texts(item: &Value, key: &str) -> String {
    item.get(key)
        .and_then(Value::as_array)
        .map(|parts| parts.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).collect())
        .unwrap_or_default()
}

pub(super) fn extract_reasoning(output: &[Value]) -> String {
    let blocks: Vec<String> = output
        .iter()
        .filter(|item| item_type(item) == "reasoning")
        .flat_map(|item| [joined_texts(item, "summary"), joined_texts(item, "content")])
        .collect();
    join_reasoning(blocks.iter().map(String::as_str))
}

fn extract_citations(output: &[Value]) -> Vec<UrlCitation> {
    let mut citations = Vec::new();
    for item in output.iter().filter(|item| item_type(item) == "message") {
        for content in item.get("content").and_then(Value::as_array).into_iter().flatten() {
            for annotation in content.get("annotations").and_then(Value::as_array).into_iter().flatten() {
                if item_type(annotation) != "url_citation" {
                    continue;
                }
                citations.push(UrlCitation {
                    url: annotation.get("url").and_then(Value::as_str).unwrap_or_default().to_string(),
                    title: annotation.get("title").and_then(Value::as_str).map(str::to_string),
                    start_index: annotation.get("start_index").and_then(Value::as_u64),
                    end_index: annotation.get("end_index").and_then(Value::as_u64),
                });
            }
        }
    }
    citations
}

/// Provider-hosted tool items, such as web searches the API ran itself.
pub(super) fn extract_provider_tool_calls(output: &[Value]) -> Vec<ProviderToolCall> {
    output
        .iter()
        .filter_map(Value::as_object)
        .filter(|item| {
            let kind = item.get("type").and_then(Value::as_str).unwrap_or_default();
            kind != "function_call" && kind.ends_with("_call")
        })
        .map(|item| ProviderToolCall {
            id: item.get("id").and_then(Value::as_str).unwrap_or_default().to_string(),
            kind: item.get("type").and_then(Value::as_str).unwrap_or_default().to_string(),
            data: item.clone(),
        })
        .collect()
}

pub(crate) fn extract_usage(data: &Value) -> TextUsage {
    let usage = data.get("usage").cloned().unwrap_or_default();
    let n = |pointer: &str| usage.pointer(pointer).and_then(Value::as_u64);
    TextUsage {
        input_tokens: n("/input_tokens").unwrap_or(0),
        output_tokens: n("/output_tokens").unwrap_or(0),
        cache_read_input_tokens: n("/input_tokens_details/cached_tokens"),
        cache_write_input_tokens: n("/input_tokens_details/cache_write_tokens"),
        reasoning_tokens: n("/output_tokens_details/reasoning_tokens"),
    }
}

/// The finish reason, ignoring trailing extension items such as `acme:trace`.
pub(super) fn extract_finish_reason(data: &Value) -> FinishReason {
    let mut data = data.clone();
    if let Some(Value::Array(output)) = data.get_mut("output") {
        output.retain(|item| !item.is_object() || !item_type(item).contains(':'));
    }
    parse_finish_reason(&data)
}

fn parse_finish_reason(data: &Value) -> FinishReason {
    let status = data.get("status").and_then(Value::as_str).unwrap_or_default();
    if status == "incomplete" {
        return match str_at(data, "/incomplete_details/reason") {
            Some("max_output_tokens") => FinishReason::Length,
            Some("content_filter") => FinishReason::ContentFilter,
            _ => FinishReason::Unknown,
        };
    }

    let last = output_items(data).last();
    let status = last.and_then(|item| item.get("status")).and_then(Value::as_str).unwrap_or(status);
    let kind = last.map(item_type).unwrap_or_default();

    match status {
        "incomplete" => FinishReason::Length,
        "failed" => FinishReason::Error,
        "completed" => match kind {
            "function_call" => FinishReason::ToolCalls,
            "message" => FinishReason::Stop,
            kind if kind.ends_with("_call") => FinishReason::ToolCalls,
            _ => FinishReason::Unknown,
        },
        _ => FinishReason::Unknown,
    }
}

/// Function calls, each carrying the reasoning item that preceded it.
fn map_tool_calls_with_reasoning(output: &[Value]) -> Vec<ToolCall> {
    let mut calls = Vec::new();
    let mut latest_reasoning: Option<&Value> = None;

    for item in output {
        match item_type(item) {
            "reasoning" => latest_reasoning = Some(item),
            "function_call" => {
                let arguments = item
                    .get("arguments")
                    .and_then(Value::as_str)
                    .and_then(|a| serde_json::from_str::<Value>(a).ok())
                    .and_then(|v| v.as_object().cloned())
                    .unwrap_or_default();
                calls.push(ToolCall {
                    id: item.get("id").and_then(Value::as_str).unwrap_or_default().to_string(),
                    name: item.get("name").and_then(Value::as_str).unwrap_or_default().to_string(),
                    arguments,
                    result_id: item.get("call_id").and_then(Value::as_str).map(str::to_string),
                    reasoning_id: latest_reasoning.and_then(|r| r.get("id")).and_then(Value::as_str).map(str::to_string),
                    reasoning_summary: latest_reasoning.and_then(|r| r.get("summary")).cloned(),
                    reasoning_encrypted_content: latest_reasoning
                        .and_then(|r| r.get("encrypted_content"))
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    thought_signature: None,
                });
            }
            _ => {}
        }
    }

    calls
}

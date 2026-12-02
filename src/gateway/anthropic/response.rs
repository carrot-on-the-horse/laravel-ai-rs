//! PHP's Anthropic `ParsesTextResponses`.

use serde_json::{Map, Value};

use crate::gateway::StepResponse;
use crate::gateway::decode_structured_output;
use crate::gateway::text_loop::join_reasoning;
use crate::providers::Provider;
use crate::responses::data::{FinishReason, Meta, ProviderToolCall, TextUsage, ToolCall, UrlCitation};
use crate::Error;

pub(super) const STRUCTURED_OUTPUT_TOOL: &str = "output_structured_data";

pub(super) fn validate_text_response(data: &Value) -> Result<(), Error> {
    let empty = data.as_object().is_none_or(Map::is_empty);
    if empty || data.get("type").and_then(Value::as_str) == Some("error") {
        return Err(Error::Ai(format!(
            "Anthropic Error: [{}] {}",
            data.pointer("/error/type").and_then(Value::as_str).unwrap_or("unknown"),
            data.pointer("/error/message").and_then(Value::as_str).unwrap_or("Unknown Anthropic error."),
        )));
    }
    Ok(())
}

pub(super) fn parse_text_response(data: &Value, provider: &Provider, structured: bool) -> StepResponse {
    let content = data.get("content").and_then(Value::as_array).cloned().unwrap_or_default();
    build_step_response(
        content,
        provider,
        data.get("model").and_then(Value::as_str).unwrap_or_default(),
        extract_usage(data.get("usage")),
        extract_finish_reason(data.get("stop_reason").and_then(Value::as_str).unwrap_or_default()),
        structured,
        data.pointer("/container/id").and_then(Value::as_str).map(str::to_string),
    )
}

pub(super) fn build_step_response(
    content: Vec<Value>,
    provider: &Provider,
    model: &str,
    usage: TextUsage,
    mut finish_reason: FinishReason,
    structured: bool,
    container: Option<String>,
) -> StepResponse {
    let text = extract_text(&content);
    let tool_calls = extract_tool_calls(&content);
    let total_calls = tool_calls.len();
    let real_calls: Vec<ToolCall> = tool_calls.into_iter().filter(|call| call.name != STRUCTURED_OUTPUT_TOOL).collect();
    let has_structured_call = real_calls.len() < total_calls;

    let mut structured_data = None;
    if structured || has_structured_call {
        let mut data = extract_structured_output(&content);
        if is_empty(&data) && !text.is_empty() {
            data = decode_structured_output(Some(&text));
        }
        structured_data = Some(data);
    }

    // If the only tool call was the synthetic structured output, this is really a stop.
    if finish_reason == FinishReason::ToolCalls && real_calls.is_empty() {
        finish_reason = FinishReason::Stop;
    }
    // Claude can end a message holding tool_use blocks with end_turn, so the tool calls still need to run.
    if finish_reason == FinishReason::Stop && !real_calls.is_empty() {
        finish_reason = FinishReason::ToolCalls;
    }

    let text = match &structured_data {
        Some(data) if has_structured_call && !is_empty(data) => data.to_string(),
        _ => text,
    };

    let mut meta = Meta::new(provider.name(), model);
    meta.citations = extract_citations(&content);

    let mut step = StepResponse::new(text, real_calls, finish_reason, usage, meta);
    step.structured = structured_data;
    step.continuation_token = container;
    step.reasoning = extract_reasoning(&content);
    step.provider_tool_calls = extract_provider_tool_calls(&content);
    step.replay_blocks = content;
    step
}

/// PHP's `empty()` on the decoded structured output.
fn is_empty(value: &Value) -> bool {
    match value {
        Value::Null => true,
        Value::Object(map) => map.is_empty(),
        Value::Array(list) => list.is_empty(),
        _ => false,
    }
}

fn block_type(block: &Value) -> &str {
    block.get("type").and_then(Value::as_str).unwrap_or_default()
}

pub(super) fn is_tool_block(ty: &str) -> bool {
    ty == "server_tool_use" || is_provider_tool_result_block(ty)
}

pub(super) fn is_provider_tool_result_block(ty: &str) -> bool {
    ty.ends_with("_tool_result")
}

/// Text blocks joined, with a paragraph break where a provider tool ran between them.
fn extract_text(content: &[Value]) -> String {
    let mut text = String::new();
    let mut after_tool = false;
    for block in content {
        let ty = block_type(block);
        if ty == "text" {
            let block_text = block.get("text").and_then(Value::as_str).unwrap_or_default();
            if after_tool && !text.is_empty() {
                text.push_str(text_separator(&text, block_text));
            }
            text.push_str(block_text);
            after_tool = false;
        } else if is_tool_block(ty) {
            after_tool = true;
        }
    }
    text
}

pub(super) fn text_separator(before: &str, after: &str) -> &'static str {
    if before.ends_with('\n') || after.starts_with('\n') { "" } else { "\n\n" }
}

fn extract_reasoning(content: &[Value]) -> String {
    join_reasoning(
        content
            .iter()
            .filter(|block| block_type(block) == "thinking")
            .map(|block| block.get("thinking").and_then(Value::as_str).unwrap_or_default()),
    )
}

fn extract_provider_tool_calls(content: &[Value]) -> Vec<ProviderToolCall> {
    content
        .iter()
        .filter(|block| is_tool_block(block_type(block)))
        .map(|block| ProviderToolCall {
            id: block
                .get("tool_use_id")
                .or_else(|| block.get("id"))
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            kind: block_type(block).to_string(),
            data: block.as_object().cloned().unwrap_or_default(),
        })
        .collect()
}

fn extract_tool_calls(content: &[Value]) -> Vec<ToolCall> {
    content
        .iter()
        .filter(|block| block_type(block) == "tool_use")
        .map(|block| {
            let id = block.get("id").and_then(Value::as_str).unwrap_or_default();
            let arguments = block.get("input").and_then(Value::as_object).cloned().unwrap_or_default();
            ToolCall::new(id, block.get("name").and_then(Value::as_str).unwrap_or_default(), arguments).with_result_id(id)
        })
        .collect()
}

fn extract_citations(content: &[Value]) -> Vec<UrlCitation> {
    let mut citations: Vec<UrlCitation> = Vec::new();
    let mut push = |citation: UrlCitation| {
        if !citations.iter().any(|c| c.url == citation.url) {
            citations.push(citation);
        }
    };
    for block in content {
        match block_type(block) {
            "web_fetch_tool_result" => {
                let result = block.get("content").cloned().unwrap_or_default();
                if let Some(url) = result.get("url").and_then(Value::as_str).filter(|u| !u.is_empty())
                    && result.get("type").and_then(Value::as_str) == Some("web_fetch_result")
                {
                    push(UrlCitation::new(url, result.pointer("/content/title").and_then(Value::as_str)));
                }
            }
            "text" => {
                for citation in block.get("citations").and_then(Value::as_array).into_iter().flatten() {
                    if citation.get("type").and_then(Value::as_str) == Some("web_search_result_location") {
                        push(UrlCitation::new(
                            citation.get("url").and_then(Value::as_str).unwrap_or_default(),
                            citation.get("title").and_then(Value::as_str),
                        ));
                    }
                }
            }
            _ => {}
        }
    }
    citations
}

/// Anthropic reports input tokens exclusive of the cache buckets, so they are added back.
pub(super) fn extract_usage(usage: Option<&Value>) -> TextUsage {
    let get = |key: &str| usage.and_then(|u| u.get(key)).and_then(Value::as_u64);
    let cache_read = get("cache_read_input_tokens");
    let cache_write = get("cache_creation_input_tokens");
    let mut result =
        TextUsage::new(get("input_tokens").unwrap_or(0) + cache_read.unwrap_or(0) + cache_write.unwrap_or(0), get("output_tokens").unwrap_or(0));
    result.cache_read_input_tokens = cache_read;
    result.cache_write_input_tokens = cache_write;
    result.reasoning_tokens = usage.and_then(|u| u.pointer("/output_tokens_details/thinking_tokens")).and_then(Value::as_u64);
    result
}

pub(super) fn extract_finish_reason(stop_reason: &str) -> FinishReason {
    match stop_reason {
        "end_turn" | "stop_sequence" => FinishReason::Stop,
        "tool_use" => FinishReason::ToolCalls,
        "pause_turn" => FinishReason::Continue,
        "max_tokens" | "model_context_window_exceeded" => FinishReason::Length,
        "refusal" => FinishReason::ContentFilter,
        _ => FinishReason::Unknown,
    }
}

fn extract_structured_output(content: &[Value]) -> Value {
    content
        .iter()
        .find(|block| block_type(block) == "tool_use" && block.get("name").and_then(Value::as_str) == Some(STRUCTURED_OUTPUT_TOOL))
        .and_then(|block| block.get("input").cloned())
        .unwrap_or_else(|| Value::Object(Map::new()))
}

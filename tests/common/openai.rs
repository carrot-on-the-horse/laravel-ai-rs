//! Ports of the OpenAI helpers in tests/Helpers.php, plus app setup for provider tests.

use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use serde_json::{Value, json};

/// The app with an OpenAI key configured (each file's `beforeEach`).
pub fn app() -> Application {
    app_with(|_| {})
}

/// The app with an OpenAI key and further settings for the `openai` provider.
pub fn app_with(configure: impl FnOnce(&mut serde_json::Map<String, Value>) + 'static) -> Application {
    super::configure()
        .with_config(move |config, _| {
            let settings = config.section_mut::<AiConfig>().providers.get_mut("openai").expect("openai is configured");
            settings.insert("key".into(), "test-key".into());
            configure(settings);
        })
        .create()
}

/// A request's JSON body (PHP's `json_decode($request->body(), true)`).
pub fn body(request: &Request) -> Value {
    request.json().unwrap_or_default()
}

pub fn response_json(text: &str) -> Value {
    json!({
        "id": "resp_123",
        "status": "completed",
        "model": "gpt-5.4",
        "output": [{
            "type": "message",
            "status": "completed",
            "content": [{"type": "output_text", "text": text}],
        }],
        "usage": {"input_tokens": 1, "output_tokens": 1},
    })
}

/// `fakeOpenAiResponse()`.
pub fn fake_response(text: &str) -> FakeResponse {
    client::response().json(response_json(text))
}

/// `fakeOpenAiToolCallResponse()`.
pub fn fake_tool_call_response() -> FakeResponse {
    client::response().json(tool_call_json("resp_tool_123", "fc_123", "call_123", "FixedNumberGenerator", "{}"))
}

pub fn tool_call_json(id: &str, item_id: &str, call_id: &str, name: &str, arguments: &str) -> Value {
    json!({
        "id": id,
        "status": "completed",
        "model": "gpt-5.4",
        "output": [{
            "type": "function_call",
            "id": item_id,
            "call_id": call_id,
            "name": name,
            "arguments": arguments,
            "status": "completed",
        }],
        "usage": {"input_tokens": 10, "output_tokens": 5},
    })
}

/// `uniqid()`.
pub fn uniqid() -> String {
    format!("{:013x}", rand::random::<u64>() >> 12)
}

/// `openAiReasoningItem()`.
pub fn reasoning_item(id: &str, summaries: &[&str]) -> Value {
    json!({
        "type": "reasoning",
        "id": id,
        "summary": summaries.iter().map(|text| json!({"type": "summary_text", "text": text})).collect::<Vec<_>>(),
    })
}

/// `openAiReasoningItemWithBoth()`.
pub fn reasoning_item_with_both(id: &str, summary: &str, text: &str) -> Value {
    json!({
        "type": "reasoning",
        "id": id,
        "summary": [{"type": "summary_text", "text": summary}],
        "content": [{"type": "reasoning_text", "text": text}],
    })
}

/// `fakeOpenAiReasonedResponse()`.
pub fn fake_reasoned_response(items: Vec<Value>, text: &str) -> FakeResponse {
    let mut output = items;
    output.push(json!({"type": "message", "status": "completed", "content": [{"type": "output_text", "text": text}]}));
    let mut data = response_json(text);
    data["output"] = Value::Array(output);
    client::response().json(data)
}

/// `fakeOpenAiReasonedToolCallResponse()`.
pub fn fake_reasoned_tool_call_response(items: Vec<Value>) -> FakeResponse {
    let mut data = tool_call_json("resp_tool_123", "fc_123", "call_123", "FixedNumberGenerator", "{}");
    let mut output = items;
    output.push(data["output"][0].clone());
    data["output"] = Value::Array(output);
    client::response().json(data)
}

/// `ssePayload()`: each event as a `data:` line.
pub fn sse_payload(events: &[Value]) -> String {
    events.iter().map(|e| format!("data: {e}")).collect::<Vec<_>>().join("\n\n") + "\n\n"
}

/// A streamed response of the given events.
pub fn sse_response(events: &[Value]) -> FakeResponse {
    client::response().header("Content-Type", "text/event-stream").body(sse_payload(events))
}

pub fn response_created() -> Value {
    json!({"type": "response.created", "response": {"id": "resp_1", "model": "gpt-5.4", "status": "in_progress", "output": []}})
}

pub fn output_text_delta(text: &str) -> Value {
    json!({"type": "response.output_text.delta", "delta": text, "item_id": "msg_1", "output_index": 0, "content_index": 0})
}

pub fn output_text_done(text: &str) -> Value {
    json!({"type": "response.output_text.done", "text": text, "item_id": "msg_1", "output_index": 0, "content_index": 0})
}

pub fn output_item_added(id: &str, call_id: &str, name: &str) -> Value {
    json!({
        "type": "response.output_item.added",
        "output_index": 0,
        "item": {"type": "function_call", "id": id, "call_id": call_id, "name": name, "arguments": "", "status": "in_progress"},
    })
}

pub fn function_call_arguments_delta(item_id: &str, delta: &str) -> Value {
    json!({"type": "response.function_call_arguments.delta", "item_id": item_id, "delta": delta, "output_index": 0})
}

pub fn function_call_arguments_done(item_id: &str, arguments: &str) -> Value {
    json!({"type": "response.function_call_arguments.done", "item_id": item_id, "arguments": arguments, "output_index": 0})
}

/// `responseCompleted()`.
pub fn response_completed(input: u64, output: u64, cached: u64, reasoning: u64, cache_write: u64, items: Option<Value>) -> Value {
    json!({
        "type": "response.completed",
        "response": {
            "id": "resp_1",
            "model": "gpt-5.4",
            "status": "completed",
            "output": items.unwrap_or_else(|| json!([{
                "type": "message", "status": "completed", "role": "assistant",
                "content": [{"type": "output_text", "text": ""}],
            }])),
            "usage": {
                "input_tokens": input,
                "output_tokens": output,
                "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": cache_write},
                "output_tokens_details": {"reasoning_tokens": reasoning},
            },
        },
    })
}

pub fn completed(input: u64, output: u64) -> Value {
    response_completed(input, output, 0, 0, 0, None)
}

/// `responseIncomplete()`.
pub fn response_incomplete(reason: &str, input: u64, output: u64, items: Option<Value>) -> Value {
    let mut event = response_completed(input, output, 0, 0, 0, items);
    event["type"] = "response.incomplete".into();
    event["response"]["status"] = "incomplete".into();
    event["response"]["incomplete_details"] = json!({"reason": reason});
    event
}

/// `openAiReasoningTextItem()`.
pub fn reasoning_text_item(id: &str, texts: &[&str]) -> Value {
    json!({
        "type": "reasoning",
        "id": id,
        "summary": [],
        "content": texts.iter().map(|text| json!({"type": "reasoning_text", "text": text})).collect::<Vec<_>>(),
    })
}

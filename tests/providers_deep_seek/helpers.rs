//! Ports of tests/Feature/Providers/DeepSeek/DeepSeekHelpers.php and the DeepSeek helpers in
//! tests/Helpers.php, plus app setup.

use laravel::http::client::{self, FakeResponse, HttpFake};
use laravel::testing::prelude::*;
use laravel_ai_rs::agent::ProviderSelection;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::Agent;
use serde_json::{Map, Value, json};

pub const HOST: &str = "api.deepseek.com/*";

/// The app with a DeepSeek key configured (each file's `beforeEach`).
pub fn app() -> Application {
    app_with(|_| {})
}

/// The app with a DeepSeek key and further settings for the `deepseek` provider.
pub fn app_with(configure: impl FnOnce(&mut Map<String, Value>) + 'static) -> Application {
    crate::common::configure()
        .with_config(move |config, _| {
            let settings = config.section_mut::<AiConfig>().providers.get_mut("deepseek").expect("deepseek is configured");
            settings.insert("key".into(), "test-key".into());
            configure(settings);
        })
        .create()
}

/// A request's JSON body.
pub fn body(request: &client::Request) -> Value {
    request.json().unwrap_or_default()
}

/// `requestMessages()`: the messages of the nth request sent.
pub fn request_messages(http: &HttpFake, index: usize) -> Vec<Value> {
    body(&http.sent()[index])["messages"].as_array().cloned().unwrap_or_default()
}

/// `findMessage()`: the first message with the role, and the key when given.
pub fn find_message<'a>(messages: &'a [Value], role: &str, has: Option<&str>) -> Option<&'a Value> {
    messages.iter().find(|m| m["role"] == role && has.is_none_or(|key| m.get(key).is_some_and(|v| !v.is_null())))
}

/// `filterMessages()`.
pub fn filter_messages<'a>(messages: &'a [Value], role: &str) -> Vec<&'a Value> {
    messages.iter().filter(|m| m["role"] == role).collect()
}

pub fn completion_json(text: &str) -> Value {
    json!({
        "id": "chatcmpl-deepseek-123",
        "object": "chat.completion",
        "model": "deepseek-chat",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    })
}

/// `fakeDeepSeekResponse()`.
pub fn fake_response(text: &str) -> FakeResponse {
    client::response().json(completion_json(text))
}

pub fn tool_call_json(id: &str, call_id: &str) -> Value {
    json!({
        "id": id,
        "object": "chat.completion",
        "model": "deepseek-chat",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{"id": call_id, "type": "function", "function": {"name": "FixedNumberGenerator", "arguments": "{}"}}],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    })
}

/// `fakeDeepSeekToolCallResponse()`.
pub fn fake_tool_call_response() -> FakeResponse {
    client::response().json(tool_call_json("chatcmpl-deepseek-tool-123", "call_123"))
}

/// `ssePayload()`: each chunk as a `data:` line, `"[DONE]"` passing through.
pub fn sse_payload(chunks: &[Value]) -> String {
    chunks
        .iter()
        .map(|chunk| match chunk.as_str() {
            Some("[DONE]") => "data: [DONE]".to_string(),
            _ => format!("data: {chunk}"),
        })
        .collect::<Vec<_>>()
        .join("\n\n")
        + "\n\n"
}

/// A streamed response of the given chunks.
pub fn sse_response(chunks: &[Value]) -> FakeResponse {
    client::response().header("Content-Type", "text/event-stream").body(sse_payload(chunks))
}

pub fn done() -> Value {
    Value::from("[DONE]")
}

/// `chatChunk()`.
pub fn chunk(delta: Value) -> Value {
    json!({
        "id": "chatcmpl-123",
        "object": "chat.completion.chunk",
        "model": "deepseek-chat",
        "choices": [{"index": 0, "delta": delta, "finish_reason": null}],
    })
}

/// `chatChunkFinish()`.
pub fn chunk_finish(finish_reason: &str, usage: Option<Value>) -> Value {
    let mut chunk = json!({
        "id": "chatcmpl-123",
        "object": "chat.completion.chunk",
        "model": "deepseek-chat",
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    });
    if let Some(usage) = usage {
        chunk["usage"] = usage;
    }
    chunk
}

/// `chatChunkToolCallStart()`.
pub fn chunk_tool_call_start(index: u64, id: &str, name: &str) -> Value {
    chunk(json!({"tool_calls": [{"index": index, "id": id, "type": "function", "function": {"name": name, "arguments": ""}}]}))
}

/// `chatChunkToolCallDelta()`.
pub fn chunk_tool_call_delta(index: u64, arguments: &str) -> Value {
    chunk(json!({"tool_calls": [{"index": index, "function": {"arguments": arguments}}]}))
}

pub fn usage(input: u64, output: u64) -> Option<Value> {
    Some(json!({"prompt_tokens": input, "completion_tokens": output}))
}

/// `Tests\Fixtures\Agents\DeepSeekAgent`: `#[Provider('deepseek')]`.
pub struct DeepSeekAgent;

impl Agent for DeepSeekAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn provider(&self) -> Option<ProviderSelection> {
        Some("deepseek".into())
    }
}

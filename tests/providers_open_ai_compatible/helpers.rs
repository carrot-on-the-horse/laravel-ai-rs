//! Ports of the OpenAI-compatible helpers in tests/Helpers.php and the test files, plus app setup.

#![allow(dead_code)]

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use serde_json::{Map, Value, json};

pub const URL: &str = "http://localhost:1234/v1";

/// `configureOpenAiCompatible()`.
pub fn settings() -> Value {
    json!({"driver": "openai-compatible", "url": URL, "key": "test-key", "models": {"text": {"default": "local-model"}}})
}

/// The app with `configureOpenAiCompatible()` applied.
pub fn app() -> Application {
    app_with(settings())
}

/// The app with the `openai-compatible` provider's settings replaced by the given ones.
pub fn app_with(settings: Value) -> Application {
    app_with_providers(vec![("openai-compatible", settings)])
}

/// The app with each named provider's settings replaced by the given ones.
pub fn app_with_providers(providers: Vec<(&'static str, Value)>) -> Application {
    crate::common::configure()
        .with_config(move |config, _| {
            let config = config.section_mut::<AiConfig>();
            for (name, settings) in providers {
                let entry = config.provider_mut(name);
                entry.clear();
                entry.insert("name".into(), name.into());
                entry.extend(settings.as_object().cloned().unwrap_or_default());
            }
        })
        .create()
}

/// `settings()` with the given keys changed (a null value removes the key).
pub fn settings_with(changes: Value) -> Value {
    let mut settings = settings();
    let map: &mut Map<String, Value> = settings.as_object_mut().unwrap();
    for (key, value) in changes.as_object().cloned().unwrap_or_default() {
        if value.is_null() {
            map.shift_remove(&key);
        } else {
            map.insert(key, value);
        }
    }
    settings
}

/// A request's JSON body.
pub fn body(request: &client::Request) -> Value {
    request.json().unwrap_or_default()
}

pub fn completion(content: &str) -> Value {
    json!({
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "model": "local-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    })
}

/// `fakeOpenAiCompatibleResponse()`.
pub fn fake_response(content: &str) -> FakeResponse {
    client::response().json(completion(content))
}

/// One `data:` line of a Chat Completions stream.
pub fn chunk(delta: Value, finish: Option<&str>) -> String {
    let chunk = json!({
        "id": "chatcmpl-123",
        "object": "chat.completion.chunk",
        "model": "local-model",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    });
    format!("data: {chunk}")
}

/// A streamed response of the given `data:` lines, then `data: [DONE]`.
pub fn sse(lines: Vec<String>) -> FakeResponse {
    let mut lines = lines;
    lines.push("data: [DONE]".into());
    client::response().header("Content-Type", "text/event-stream").body(lines.join("\n\n") + "\n\n")
}

/// `fakeOpenAiCompatibleStream()`.
pub fn fake_stream() -> FakeResponse {
    sse(vec![chunk(json!({"role": "assistant", "content": "Hello"}), None), chunk(json!({}), Some("stop"))])
}

/// `fakeOpenAiCompatibleToolCall()`.
pub fn tool_call(id: &str, arguments: &str) -> Value {
    json!({"id": id, "type": "function", "function": {"name": "FixedNumberGenerator", "arguments": arguments}})
}

/// `fakeOpenAiCompatibleToolCallStream()`.
pub fn tool_call_stream(deltas: Vec<Value>, finish: &str) -> FakeResponse {
    let mut lines: Vec<String> = deltas.into_iter().map(|tool_calls| chunk(json!({"tool_calls": tool_calls}), None)).collect();
    lines.push(chunk(json!({}), Some(finish)));
    sse(lines)
}

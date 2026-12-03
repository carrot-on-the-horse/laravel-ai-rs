//! Ports of the Groq helpers in tests/Helpers.php.

use laravel::http::client::{self, FakeResponse};
use serde_json::{Map, Value, json};

fn sse(chunks: &[Value]) -> FakeResponse {
    let body: String = chunks.iter().map(|chunk| format!("data: {chunk}\n\n")).collect::<String>() + "data: [DONE]\n\n";
    client::response().header("Content-Type", "text/event-stream").body(body)
}

fn chunk(delta: Value, finish_reason: Option<&str>) -> Value {
    json!({
        "id": "chatcmpl-123",
        "object": "chat.completion.chunk",
        "model": "openai/gpt-oss-20b",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    })
}

/// `fakeGroqResponse()`.
pub fn response(text: &str) -> FakeResponse {
    client::response().json(json!({
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "model": "openai/gpt-oss-20b",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }))
}

/// `fakeGroqStreamResponse()`.
pub fn stream_response(text: &str) -> FakeResponse {
    sse(&[chunk(json!({"role": "assistant", "content": text}), None), chunk(json!({}), Some("stop"))])
}

/// `fakeGroqStreamErrorResponse()`.
pub fn stream_error_response(message: &str) -> FakeResponse {
    sse(&[json!({"error": {"code": "server_error", "message": message}})])
}

/// `fakeGroqStreamToolCallResponse()`.
pub fn stream_tool_call_response(name: &str, id: &str) -> FakeResponse {
    sse(&[
        chunk(json!({"role": "assistant", "tool_calls": [{"index": 0, "id": id, "type": "function", "function": {"name": name, "arguments": ""}}]}), None),
        chunk(json!({"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}), None),
        chunk(json!({}), Some("tool_calls")),
    ])
}

/// `fakeGroqToolCallResponse()`.
pub fn tool_call_response(name: &str, arguments: Value, id: &str) -> FakeResponse {
    let arguments = match &arguments {
        Value::Object(map) if map.is_empty() => "{}".to_string(),
        Value::Null => "{}".to_string(),
        other => other.to_string(),
    };
    client::response().json(json!({
        "id": "chatcmpl-tool-123",
        "object": "chat.completion",
        "model": "openai/gpt-oss-20b",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }))
}

/// `fakeGroqToolCallResponse()` with its defaults.
pub fn default_tool_call_response() -> FakeResponse {
    tool_call_response("FixedNumberGenerator", Value::Object(Map::new()), "call_123")
}

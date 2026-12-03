//! Ported from tests/Feature/Providers/Cohere, one module per PHP test file, with the
//! `CohereHelpers` trait below.

#[path = "../common/mod.rs"]
mod common;

mod base_url;
mod embedding;
mod error_handling;
mod message_mapping;
mod provider_options;
mod raw_response;
mod reasoning;
mod request_mapping;
mod reranking;
mod streaming;
mod tool_call_loop;

use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::{Agent, Error};
use serde_json::{Map, Value, json};

/// The app with the `cohere` provider keyed, and any other settings applied.
pub fn app_with(configure: impl FnOnce(&mut Map<String, Value>) + 'static) -> Application {
    common::configure()
        .with_config(move |config, _| {
            let settings = config.section_mut::<AiConfig>().provider_mut("cohere");
            settings.insert("key".into(), "test-key".into());
            configure(settings);
        })
        .create()
}

pub fn text_app() -> Application {
    app_with(|_| {})
}

pub fn request_body(request: &Request) -> Value {
    request.json().unwrap_or_default()
}

pub fn base64(bytes: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// `fakeTextResponse()`: a string, or content blocks.
pub fn text_response(text: impl Into<Value>, finish_reason: &str) -> FakeResponse {
    let content = match text.into() {
        Value::String(text) => json!([{"type": "text", "text": text}]),
        blocks => blocks,
    };
    client::response().json(json!({
        "id": "08067b1d-d35b-427c-a287-d913f35bd6ca",
        "message": {"role": "assistant", "content": content},
        "finish_reason": finish_reason,
        "usage": {
            "billed_units": {"input_tokens": 20, "output_tokens": 5},
            "tokens": {"input_tokens": 557, "output_tokens": 8},
            "cached_tokens": 480,
        },
    }))
}

/// `fakeTextResponse($text)` with the default finish reason.
pub fn text(text: impl Into<Value>) -> FakeResponse {
    text_response(text, "COMPLETE")
}

/// `fakeToolCallResponse()`.
pub fn tool_call_response(tool_name: &str, call_id: &str, arguments: &str) -> FakeResponse {
    client::response().json(json!({
        "id": "e8ffabdc-7ab2-4b05-bf50-fdae51da355a",
        "message": {
            "role": "assistant",
            "tool_plan": "I will use the tool.",
            "tool_calls": [{"id": call_id, "type": "function", "function": {"name": tool_name, "arguments": arguments}}],
        },
        "finish_reason": "TOOL_CALL",
        "usage": {
            "billed_units": {"input_tokens": 38, "output_tokens": 17},
            "tokens": {"input_tokens": 1439, "output_tokens": 47},
        },
    }))
}

/// `fakeToolCallResponse()` with the defaults.
pub fn default_tool_call_response() -> FakeResponse {
    tool_call_response("FixedNumberGenerator", "call_1", "{}")
}

/// `fakeStreamResponse()`: each event with its type as the SSE event name.
pub fn stream_response(events: &[Value]) -> FakeResponse {
    let payload = events
        .iter()
        .map(|event| format!("event: {}\ndata: {event}", event["type"].as_str().unwrap_or_default()))
        .collect::<Vec<_>>()
        .join("\n\n")
        + "\n\n";
    client::response().header("Content-Type", "text/event-stream").body(payload)
}

fn message_start() -> Value {
    json!({"type": "message-start", "id": "msg_1", "delta": {"message": {"role": "assistant", "content": [], "tool_plan": "", "tool_calls": [], "citations": []}}})
}

/// `streamTextEvents()`.
pub fn stream_text_events(deltas: &[&str]) -> Vec<Value> {
    let mut events = vec![
        message_start(),
        json!({"type": "content-start", "index": 0, "delta": {"message": {"content": {"type": "text", "text": ""}}}}),
    ];
    events.extend(deltas.iter().map(|delta| json!({"type": "content-delta", "index": 0, "delta": {"message": {"content": {"text": delta}}}})));
    events.push(json!({"type": "content-end", "index": 0}));
    events.push(json!({"type": "message-end", "delta": {"finish_reason": "COMPLETE", "usage": {"tokens": {"input_tokens": 20, "output_tokens": 10}}}}));
    events
}

/// `streamToolCallEvents()`.
pub fn stream_tool_call_events(tool_name: &str, call_id: &str, argument_chunks: &[&str]) -> Vec<Value> {
    let mut events = vec![
        message_start(),
        json!({"type": "tool-plan-delta", "delta": {"message": {"tool_plan": "I will use the tool."}}}),
        json!({"type": "tool-call-start", "index": 0, "delta": {"message": {"tool_calls": {"id": call_id, "type": "function", "function": {"name": tool_name, "arguments": ""}}}}}),
    ];
    events.extend(
        argument_chunks
            .iter()
            .map(|chunk| json!({"type": "tool-call-delta", "index": 0, "delta": {"message": {"tool_calls": {"function": {"arguments": chunk}}}}})),
    );
    events.push(json!({"type": "tool-call-end", "index": 0}));
    events.push(json!({"type": "message-end", "delta": {"finish_reason": "TOOL_CALL", "usage": {"tokens": {"input_tokens": 10, "output_tokens": 5}}}}));
    events
}

/// `collectStreamEvents()`.
pub async fn collect_stream_events(agent: impl Agent) -> Result<Vec<StreamEvent>, Error> {
    common::streaming::collect_stream_events(agent, "cohere").await
}

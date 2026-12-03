//! Port of tests/Feature/Providers/Xai/XaiHelpers.php, plus app setup.

#![allow(dead_code)]

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::agent::ProviderSelection;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::Agent;
use serde_json::{Map, Value, json};

pub use crate::common::openai::uniqid;

pub const HOST: &str = "api.x.ai/*";
pub const MODEL: &str = "grok-4-1-fast-reasoning";

/// The app with an xAI key configured (each file's `beforeEach`).
pub fn app() -> Application {
    app_with(|_| {})
}

/// The app with an xAI key and further settings for the `xai` provider.
pub fn app_with(configure: impl FnOnce(&mut Map<String, Value>) + 'static) -> Application {
    crate::common::configure()
        .with_config(move |config, _| {
            let settings = config.section_mut::<AiConfig>().providers.get_mut("xai").expect("xai is configured");
            settings.insert("key".into(), "test-key".into());
            configure(settings);
        })
        .create()
}

/// A request's JSON body.
pub fn body(request: &client::Request) -> Value {
    request.json().unwrap_or_default()
}

fn usage(reasoning_tokens: u64) -> Value {
    json!({
        "input_tokens": 10,
        "output_tokens": 5,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
    })
}

fn message_item(text: &str) -> Value {
    json!({
        "type": "message",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    })
}

pub fn text_response_json(text: &str) -> Value {
    json!({
        "id": "resp_123",
        "object": "response",
        "status": "completed",
        "model": MODEL,
        "output": [message_item(text)],
        "usage": usage(0),
    })
}

/// `fakeTextResponse()`.
pub fn fake_text_response(text: &str) -> FakeResponse {
    client::response().json(text_response_json(text))
}

/// `fakeReasonedTextResponse()`.
pub fn fake_reasoned_text_response(items: Vec<Value>, text: &str, reasoning_first: bool) -> FakeResponse {
    let output = if reasoning_first {
        items.into_iter().chain([message_item(text)]).collect::<Vec<_>>()
    } else {
        [message_item(text)].into_iter().chain(items).collect()
    };
    client::response().json(json!({
        "id": "resp_123",
        "object": "response",
        "status": "completed",
        "model": MODEL,
        "output": output,
        "usage": usage(3),
    }))
}

pub fn tool_call_response_json(name: &str, call_id: Option<&str>) -> Value {
    json!({
        "id": format!("resp_tool_{}", uniqid()),
        "object": "response",
        "status": "completed",
        "model": MODEL,
        "output": [{
            "type": "function_call",
            "id": format!("fc_{}", uniqid()),
            "call_id": call_id.unwrap_or("call_123"),
            "name": name,
            "arguments": "{}",
            "status": "completed",
        }],
        "usage": usage(0),
    })
}

/// `fakeToolCallResponse()`.
pub fn fake_tool_call_response(name: &str, call_id: Option<&str>) -> FakeResponse {
    client::response().json(tool_call_response_json(name, call_id))
}

/// `fakeStructuredResponse()`.
pub fn fake_structured_response(json: &str) -> FakeResponse {
    fake_text_response(json)
}

/// `ssePayload()`: each event as a `data:` line, then `data: [DONE]`.
pub fn sse_payload(events: &[Value]) -> String {
    events.iter().map(|e| format!("data: {e}")).chain(["data: [DONE]".to_string()]).collect::<Vec<_>>().join("\n\n") + "\n\n"
}

/// A streamed response of the given events.
pub fn sse_response(events: &[Value]) -> FakeResponse {
    client::response().header("Content-Type", "text/event-stream").body(sse_payload(events))
}

/// `Tests\Fixtures\Agents\XaiAgent`: `#[Provider('xai')]`.
pub struct XaiAgent;

impl Agent for XaiAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn provider(&self) -> Option<ProviderSelection> {
        Some("xai".into())
    }
}

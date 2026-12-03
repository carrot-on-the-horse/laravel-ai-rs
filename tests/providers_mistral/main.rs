//! Ported from tests/Feature/Providers/Mistral, one module per PHP test file, with the
//! `MistralHelpers` trait below.

#[path = "../common/mod.rs"]
mod common;

mod agent_fake;
mod audio;
mod base_url;
mod embedding;
mod error_handling;
mod message_mapping;
mod provider_options;
mod raw_response;
mod reasoning;
mod request_mapping;
mod streaming;
mod tool_call_loop;
mod tool_mapping;
mod transcription;

use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::agent::ProviderSelection;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::{Agent, Error};
use serde_json::{Map, Value, json};

/// The app with the `mistral` provider keyed, and any other settings applied.
pub fn app_with(configure: impl FnOnce(&mut Map<String, Value>) + 'static) -> Application {
    common::configure()
        .with_config(move |config, _| {
            let settings = config.section_mut::<AiConfig>().provider_mut("mistral");
            settings.insert("key".into(), "test-key".into());
            configure(settings);
        })
        .create()
}

pub fn app() -> Application {
    app_with(|_| {})
}

pub fn body(request: &Request) -> Value {
    request.json().unwrap_or_default()
}

pub fn base64(bytes: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// `Tests\Fixtures\Agents\MistralAgent`: `#[Provider('mistral')]`.
pub struct MistralAgent;

impl Agent for MistralAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn provider(&self) -> Option<ProviderSelection> {
        Some("mistral".into())
    }
}

fn completion(content: Value, message: Map<String, Value>, finish_reason: &str, id: &str) -> Value {
    let mut message_value = json!({"role": "assistant", "content": content});
    message_value.as_object_mut().unwrap().extend(message);
    json!({
        "id": id,
        "object": "chat.completion",
        "model": "mistral-medium-latest",
        "choices": [{"index": 0, "message": message_value, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    })
}

/// `fakeTextResponse()`: a string, or content chunks.
pub fn text_response(content: impl Into<Value>) -> FakeResponse {
    client::response().json(completion(content.into(), Map::new(), "stop", "chatcmpl-123"))
}

/// `fakeToolCallResponse()`.
pub fn tool_call_response(tool_name: &str, call_id: &str) -> FakeResponse {
    let calls = json!({"tool_calls": [{"id": call_id, "type": "function", "function": {"name": tool_name, "arguments": "{}"}}]});
    client::response().json(completion(Value::Null, calls.as_object().cloned().unwrap(), "tool_calls", "chatcmpl-tool-123"))
}

/// `fakeToolCallResponse()` with the default tool name and call id.
pub fn default_tool_call_response() -> FakeResponse {
    tool_call_response("FixedNumberGenerator", "call_123")
}

/// `fakeToolCallResponse('FixedNumberGenerator', 'call_'.uniqid())`.
pub fn unique_tool_call_response(tool_name: &str) -> FakeResponse {
    tool_call_response(tool_name, &format!("call_{:013x}", rand::random::<u64>() >> 12))
}

/// `ssePayload()` as an event stream response.
pub fn sse_response(events: &[Value]) -> FakeResponse {
    let payload = events.iter().map(|e| format!("data: {e}")).chain(["data: [DONE]".to_string()]).collect::<Vec<_>>().join("\n\n") + "\n\n";
    client::response().header("Content-Type", "text/event-stream").body(payload)
}

/// `collectStreamEvents()`.
pub async fn collect_stream_events(agent: impl Agent) -> Result<Vec<StreamEvent>, Error> {
    common::streaming::collect_stream_events(agent, "mistral").await
}

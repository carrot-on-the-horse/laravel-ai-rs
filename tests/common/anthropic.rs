//! Ports of tests/Feature/Providers/Anthropic/AnthropicHelpers.php, plus app setup.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::{Agent, Error, Promptable};
use laravel_ai_rs::streaming::StreamEvent;
use serde_json::{Value, json};

use super::agents::AssistantAgent;

/// The default test app.
pub fn app() -> Application {
    super::create()
}

/// The app with further settings for the `anthropic` provider.
pub fn app_with(configure: impl FnOnce(&mut serde_json::Map<String, Value>) + 'static) -> Application {
    super::configure()
        .with_config(move |config, _| {
            let settings = config.section_mut::<AiConfig>().providers.get_mut("anthropic").expect("anthropic is configured");
            configure(settings);
        })
        .create()
}

fn message(content: Value, stop_reason: &str) -> Value {
    json!({
        "id": "msg_123",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": content,
        "stop_reason": stop_reason,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    })
}

/// `fakeTextResponse()`.
pub fn text_response(text: &str) -> FakeResponse {
    client::response().json(text_json(text))
}

pub fn text_json(text: &str) -> Value {
    message(json!([{"type": "text", "text": text}]), "end_turn")
}

/// `fakeThinkingResponse()`.
pub fn thinking_response(content: Value) -> FakeResponse {
    client::response().json(message(content, "end_turn"))
}

/// `fakeToolCallResponse()`.
pub fn tool_call_response(tool_name: &str) -> FakeResponse {
    let mut data = message(json!([{"type": "tool_use", "id": "toolu_123", "name": tool_name, "input": {}}]), "tool_use");
    data["id"] = "msg_tool_123".into();
    client::response().json(data)
}

/// `fakeStructuredResponse()`.
pub fn structured_response(data: Value) -> FakeResponse {
    client::response().json(message(json!([{"type": "text", "text": data.to_string()}]), "end_turn"))
}

/// `fakeSyntheticStructuredResponse()`.
pub fn synthetic_structured_response(data: Value) -> FakeResponse {
    client::response().json(message(
        json!([{"type": "tool_use", "id": "toolu_123", "name": "output_structured_data", "input": data}]),
        "tool_use",
    ))
}

/// `fakeUniqueToolCallResponse()`.
pub fn unique_tool_call_response() -> FakeResponse {
    let mut data = message(
        json!([{"type": "tool_use", "id": format!("toolu_{}", super::openai::uniqid()), "name": "FixedNumberGenerator", "input": {}}]),
        "tool_use",
    );
    data["id"] = format!("msg_tool_{}", super::openai::uniqid()).into();
    client::response().json(data)
}

/// `collectStreamEvents()`.
pub async fn collect_stream_events(agent: impl Agent) -> Result<Vec<StreamEvent>, Error> {
    let mut response = agent.stream("Hello").provider("anthropic").await?;
    response.collect_events().await
}

/// `collectStreamEvents()` with the default agent.
pub async fn collect_default_stream_events() -> Result<Vec<StreamEvent>, Error> {
    collect_stream_events(AssistantAgent).await
}

/// A streamed response of the given events.
pub fn sse_response(events: &[Value]) -> FakeResponse {
    super::openai::sse_response(events)
}

pub fn message_start() -> Value {
    json!({
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "model": "claude-sonnet-4-6",
            "role": "assistant",
            "content": [],
            "usage": {"input_tokens": 10, "output_tokens": 0},
        },
    })
}

pub fn content_block_start(index: u64, block: Value) -> Value {
    json!({"type": "content_block_start", "index": index, "content_block": block})
}

pub fn content_block_delta(index: u64, delta: Value) -> Value {
    json!({"type": "content_block_delta", "index": index, "delta": delta})
}

pub fn content_block_stop(index: u64) -> Value {
    json!({"type": "content_block_stop", "index": index})
}

pub fn message_delta(stop_reason: &str, output_tokens: u64, thinking_tokens: Option<u64>) -> Value {
    let mut usage = json!({"output_tokens": output_tokens});
    if let Some(thinking) = thinking_tokens {
        usage["output_tokens_details"] = json!({"thinking_tokens": thinking});
    }
    json!({"type": "message_delta", "delta": {"stop_reason": stop_reason}, "usage": usage})
}

/// A request's JSON body (PHP's `$request->data()`).
pub fn body(request: &client::Request) -> Value {
    request.json().unwrap_or_default()
}

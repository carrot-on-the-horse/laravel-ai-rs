//! Ports of tests/Feature/Providers/Gemini/GeminiHelpers.php, plus app setup.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::{Agent, Error, Promptable};
use serde_json::{Map, Value, json};

use super::agents::AssistantAgent;

/// The default test app.
pub fn app() -> Application {
    super::create()
}

/// The app with further settings for the `gemini` provider.
pub fn app_with(configure: impl FnOnce(&mut Map<String, Value>) + 'static) -> Application {
    super::configure()
        .with_config(move |config, _| {
            let settings = config.section_mut::<AiConfig>().providers.get_mut("gemini").expect("gemini is configured");
            configure(settings);
        })
        .create()
}

/// `fakeInteraction()`.
pub fn interaction(steps: Value, usage: Value, status: &str) -> Value {
    let mut merged = json!({"total_input_tokens": 10, "total_output_tokens": 5, "total_tokens": 15});
    if let (Some(merged), Some(usage)) = (merged.as_object_mut(), usage.as_object()) {
        merged.extend(usage.clone());
    }
    json!({"id": "int_123", "model": "gemini-3.7-flash", "status": status, "steps": steps, "usage": merged})
}

/// `fakeInteraction($steps)` with the default usage and status.
pub fn completed(steps: Value) -> Value {
    interaction(steps, json!({}), "completed")
}

/// `modelOutput()`.
pub fn model_output(text: &str) -> Value {
    json!({"type": "model_output", "status": "done", "content": [{"type": "text", "text": text}]})
}

/// `modelOutput()` with annotations.
pub fn model_output_with(text: &str, annotations: Value) -> Value {
    json!({"type": "model_output", "status": "done", "content": [{"type": "text", "text": text, "annotations": annotations}]})
}

/// `thoughtStep()`.
pub fn thought_step(text: &str) -> Value {
    json!({"type": "thought", "status": "done", "summary": [{"type": "text", "text": text}]})
}

/// `functionCallStep()`.
pub fn function_call_step(name: &str, arguments: Value, id: &str) -> Value {
    json!({"type": "function_call", "status": "done", "id": id, "name": name, "arguments": arguments})
}

/// `fakeTextResponse()`.
pub fn text_response(text: &str) -> FakeResponse {
    client::response().json(completed(json!([model_output(text)])))
}

/// `fakeThinkingResponse()`.
pub fn thinking_response(steps: Value) -> FakeResponse {
    client::response().json(interaction(steps, json!({"total_thought_tokens": 3, "total_tokens": 18}), "completed"))
}

/// `fakeToolCallResponse()`.
pub fn tool_call_response(tool_name: &str, call_id: Option<&str>) -> FakeResponse {
    client::response().json(completed(json!([function_call_step(tool_name, json!({}), call_id.unwrap_or("call_123"))])))
}

/// `fakeStructuredResponse()`.
pub fn structured_response(data: Value) -> FakeResponse {
    client::response().json(completed(json!([model_output(&data.to_string())])))
}

/// `fakeUniqueToolCallResponse()`.
pub fn unique_tool_call_response() -> FakeResponse {
    let id = format!("call_{}", laravel_ai_rs::support::uuid());
    client::response().json(completed(json!([function_call_step("FixedNumberGenerator", json!({}), &id)])))
}

/// `collectStreamEvents()`.
pub async fn collect_stream_events(agent: impl Agent) -> Result<Vec<StreamEvent>, Error> {
    let mut response = agent.stream("Hello").provider("gemini").await?;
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

pub fn step_start(index: u64, step: Value) -> Value {
    json!({"event_type": "step.start", "index": index, "step": step})
}

pub fn step_delta(index: u64, ty: &str, text: &str) -> Value {
    json!({"event_type": "step.delta", "index": index, "delta": {"type": ty, "text": text}})
}

pub fn arguments_delta(index: u64, partial: &str) -> Value {
    json!({"event_type": "step.delta", "index": index, "delta": {"type": "arguments_delta", "arguments": partial}})
}

pub fn step_stop(index: u64) -> Value {
    json!({"event_type": "step.stop", "index": index})
}

/// `interactionCompleted()`: the usage and status only, never the steps.
pub fn interaction_completed(usage: Value, status: &str) -> Value {
    let mut interaction = interaction(json!([]), usage, status);
    interaction.as_object_mut().unwrap().remove("steps");
    json!({"event_type": "interaction.completed", "interaction": interaction})
}

/// A request's JSON body (PHP's `$request->data()`).
pub fn body(request: &client::Request) -> Value {
    request.json().unwrap_or_default()
}

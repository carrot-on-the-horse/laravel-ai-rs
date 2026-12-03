//! Ported from tests/Feature/Providers/TimeoutInToolLoopTest.php.
//!
//! PHP swaps a spy gateway into the manager with `extend()` and prompts a `#[Timeout(300)]`
//! agent. The Rust manager has no `extend()`, and the HTTP fake does not record a request's
//! timeout, so each test runs the text generation loop itself with the 300 second timeout that
//! attribute gives, on a provider whose gateway is a spy around the real one. The spy records
//! the timeout of each step it is asked to run, then lets the real gateway send it.

mod common;

use std::sync::{Arc, Mutex};

use common::tools::FixedNumberGenerator;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::gateway::text_loop::{LoopInput, TextGenerationLoop};
use laravel_ai_rs::gateway::{StepRequest, StepResponse, TextGateway};
use laravel_ai_rs::messages::Message;
use laravel_ai_rs::providers::Provider;
use laravel_ai_rs::{Error, Tool};
use serde_json::{Value, json};

struct SpyGateway {
    inner: Arc<dyn TextGateway>,
    captured_timeouts: Mutex<Vec<Option<u64>>>,
}

#[async_trait::async_trait]
impl TextGateway for SpyGateway {
    async fn generate_text_step(&self, request: StepRequest) -> Result<StepResponse, Error> {
        self.captured_timeouts.lock().unwrap().push(request.timeout);
        self.inner.generate_text_step(request).await
    }
}

/// Run a tool-using prompt with a 300 second timeout and return the timeouts each step had.
async fn captured_timeouts(driver: &str, model: &str, inner: Arc<dyn TextGateway>) -> Vec<Option<u64>> {
    let spy = Arc::new(SpyGateway { inner, captured_timeouts: Mutex::default() });
    let provider = Arc::new(Provider::new(json!({"name": driver, "driver": driver, "key": "test-key"}).as_object().cloned().unwrap(), spy.clone()));
    let tools: Vec<Arc<dyn Tool>> = vec![Arc::new(FixedNumberGenerator::default())];

    TextGenerationLoop::new(spy.clone())
        .generate(LoopInput {
            instructions: Some("You are a helpful assistant.".into()),
            messages: vec![Message::user("Give me a number")],
            tools,
            timeout: Some(300),
            ..LoopInput::new(provider, model)
        })
        .await
        .unwrap();

    spy.captured_timeouts.lock().unwrap().clone()
}

fn respond(responses: [Value; 2]) -> client::HttpFake {
    let [first, second] = responses;
    client::fake().with("*", client::sequence().push(client::response().json(first)).push(client::response().json(second)))
}

fn gemini_interaction(steps: Value) -> Value {
    json!({
        "id": "int_timeout",
        "model": "gemini-3.5-flash",
        "status": "completed",
        "steps": steps,
        "usage": {"total_input_tokens": 10, "total_output_tokens": 5, "total_tokens": 15},
    })
}

#[laravel::test(app = common::create)]
async fn openai_timeout_is_preserved_in_tool_call_follow_up(_app: Application) {
    let _http = respond([
        json!({
            "id": "resp_tool_123",
            "status": "completed",
            "model": "gpt-5.4",
            "output": [{"type": "function_call", "id": "fc_123", "call_id": "call_123", "name": "FixedNumberGenerator", "arguments": "{}", "status": "completed"}],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }),
        json!({
            "id": "resp_123",
            "status": "completed",
            "model": "gpt-5.4",
            "output": [{"type": "message", "status": "completed", "content": [{"type": "output_text", "text": "The number is 72019"}]}],
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }),
    ]);

    let timeouts = captured_timeouts("openai", "gpt-5.4", Arc::new(laravel_ai_rs::gateway::openai::OpenAiGateway::new())).await;

    assert_eq!(timeouts, [Some(300), Some(300)]);
}

#[laravel::test(app = common::create)]
async fn anthropic_timeout_is_preserved_in_tool_call_follow_up(_app: Application) {
    let _http = respond([
        json!({
            "id": "msg_tool_123",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "content": [{"type": "tool_use", "id": "toolu_123", "name": "FixedNumberGenerator", "input": {}}],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }),
        json!({
            "id": "msg_123",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-6",
            "content": [{"type": "text", "text": "The number is 72019"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 10, "output_tokens": 5},
        }),
    ]);

    let timeouts = captured_timeouts("anthropic", "claude-sonnet-4-6", Arc::new(laravel_ai_rs::gateway::anthropic::AnthropicGateway::new())).await;

    assert_eq!(timeouts, [Some(300), Some(300)]);
}

#[laravel::test(app = common::create)]
async fn groq_timeout_is_preserved_in_tool_call_follow_up(_app: Application) {
    let _http = respond([
        json!({
            "id": "chatcmpl-tool-123",
            "object": "chat.completion",
            "model": "openai/gpt-oss-20b",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{"id": "call_123", "type": "function", "function": {"name": "FixedNumberGenerator", "arguments": "{}"}}],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }),
        json!({
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "model": "openai/gpt-oss-20b",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "The number is 72019"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }),
    ]);

    let timeouts = captured_timeouts("groq", "openai/gpt-oss-20b", Arc::new(laravel_ai_rs::gateway::groq::GroqGateway::new())).await;

    assert_eq!(timeouts, [Some(300), Some(300)]);
}

#[laravel::test(app = common::create)]
async fn gemini_timeout_is_preserved_in_tool_call_follow_up(_app: Application) {
    let _http = respond([
        gemini_interaction(json!([{"type": "function_call", "id": "call_123", "name": "FixedNumberGenerator", "arguments": {}}])),
        gemini_interaction(json!([{"type": "model_output", "content": [{"type": "text", "text": "The number is 72019"}]}])),
    ]);

    let timeouts = captured_timeouts("gemini", "gemini-3.5-flash", Arc::new(laravel_ai_rs::gateway::gemini::GeminiGateway::new())).await;

    assert_eq!(timeouts, [Some(300), Some(300)]);
}

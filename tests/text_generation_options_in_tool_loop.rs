//! Ported from tests/Feature/Providers/TextGenerationOptionsInToolLoopTest.php.
//!
//! PHP swaps a fresh gateway into the manager with `extend()`; the Rust manager builds the
//! provider's own gateway, so the agent is prompted through the configured provider directly.

mod common;

use std::sync::Arc;

use common::tools::FixedNumberGenerator;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::{Agent, Promptable, Tool};
use serde_json::{Value, json};

/// PHP's `TextGenOptionsToolAgent`: `#[Temperature(0.2)]` and `#[MaxTokens(1024)]`.
struct TextGenOptionsToolAgent;

impl Agent for TextGenOptionsToolAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(FixedNumberGenerator::default())]
    }

    fn temperature(&self) -> Option<f64> {
        Some(0.2)
    }

    fn max_tokens(&self) -> Option<u32> {
        Some(1024)
    }
}

fn app() -> Application {
    common::configure()
        .with_config(|config, _| {
            let ai = config.section_mut::<AiConfig>();
            for provider in ["openai", "groq"] {
                ai.provider_mut(provider).insert("key".into(), "test-key".into());
            }
        })
        .create()
}

fn respond(first: Value, second: Value) -> client::HttpFake {
    client::fake().with("*", client::sequence().push(client::response().json(first)).push(client::response().json(second)))
}

fn sent(http: &client::HttpFake) -> Vec<Value> {
    http.sent().iter().map(|r| r.json::<Value>().unwrap_or_default()).collect()
}

#[laravel::test(app = app)]
async fn openai_temperature_and_max_tokens_are_preserved_in_tool_call_follow_up(_app: Application) {
    let http = respond(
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
    );

    TextGenOptionsToolAgent.prompt("Give me a number").provider("openai").await.unwrap();

    let requests = sent(&http);
    assert_eq!(requests.len(), 2);
    for request in &requests {
        assert_eq!(request["temperature"].as_f64(), Some(0.2));
        assert_eq!(request["max_output_tokens"].as_u64(), Some(1024));
    }
    assert!(requests[1].get("previous_response_id").is_some());
}

#[laravel::test(app = app)]
async fn groq_temperature_and_max_tokens_are_preserved_in_tool_call_follow_up(_app: Application) {
    let http = respond(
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
    );

    TextGenOptionsToolAgent.prompt("Give me a number").provider("groq").await.unwrap();

    let requests = sent(&http);
    assert_eq!(requests.len(), 2);
    for request in &requests {
        assert_eq!(request["temperature"].as_f64(), Some(0.2));
        assert_eq!(request["max_completion_tokens"].as_u64(), Some(1024));
    }
}

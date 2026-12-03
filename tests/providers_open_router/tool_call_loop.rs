//! Ported from tests/Feature/Providers/OpenRouter/ToolCallLoopTest.php.

use std::sync::Arc;

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Agent, Error, Promptable, Tool, agent};
use serde_json::json;

use crate::common::agents::MultiStepToolAgent;
use crate::common::tools::FixedNumberGenerator;
use crate::helpers::{self, HOST, body, fake_response, fake_tool_call_response};

fn tools() -> [Arc<dyn Tool>; 1] {
    [Arc::new(FixedNumberGenerator::default())]
}

#[laravel::test(app = helpers::app)]
async fn tool_calls_trigger_follow_up_request(_app: Application) {
    let http = client::fake().with("*", client::sequence().push(fake_tool_call_response()).push(fake_response("The number is 72019")));

    let response = agent().with_tools(tools()).prompt("Give me a number").provider("openrouter").await.unwrap();

    assert_eq!(response.text, "The number is 72019");
    let sent = http.sent();
    assert!(sent.len() >= 2);
    let messages = body(&sent[1])["messages"].as_array().cloned().unwrap_or_default();
    let assistant = messages.iter().find(|m| m["role"] == "assistant").expect("an assistant message");
    assert!(assistant.get("tool_calls").is_some());
    let tool = messages.iter().find(|m| m["role"] == "tool").expect("a tool message");
    assert_eq!(tool["tool_call_id"], "call_123");
}

/// The anonymous `#[MaxSteps(3)]` agent of the PHP test.
struct MaxStepsAgent;

impl Agent for MaxStepsAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        tools().into()
    }

    fn max_steps(&self) -> Option<u32> {
        Some(3)
    }
}

#[laravel::test(app = helpers::app)]
async fn max_steps_limits_tool_call_depth(_app: Application) {
    let http = client::fake().with(
        "*",
        client::sequence()
            .push(fake_tool_call_response())
            .push(fake_tool_call_response())
            .push(fake_tool_call_response())
            .push(fake_response("Done")),
    );

    let _ = MaxStepsAgent.prompt("Keep calling tools").provider("openrouter").await;

    assert!(http.sent().len() <= 3);
}

#[laravel::test(app = helpers::app)]
async fn multi_step_tool_loop_returns_accumulated_response_shape(_app: Application) {
    let _http = client::fake().with("*", client::sequence().push(fake_tool_call_response()).push(fake_tool_call_response()).push(fake_response("Done")));

    let response = MultiStepToolAgent.prompt("Generate numbers").provider("openrouter").await.unwrap();

    assert_eq!(response.to_string(), "Done");
    assert_eq!(response.messages.len(), 5);
    assert_eq!(response.steps.len(), 3);
    assert_eq!(response.tool_calls.len(), 2);
    assert_eq!(response.tool_results.len(), 2);
    assert_eq!(response.usage.input_tokens, 21);
    assert_eq!(response.usage.output_tokens, 11);
}

#[laravel::test(app = helpers::app)]
async fn unregistered_tool_call_throws_no_such_tool_exception(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::response().json(json!({
            "id": "chatcmpl-tool-123",
            "object": "chat.completion",
            "model": "anthropic/claude-sonnet-4.6",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{"id": "call_123", "type": "function", "function": {"name": "UnregisteredTool", "arguments": "{}"}}],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        })),
    );

    let error = agent().with_tools(tools()).prompt("Give me a number").provider("openrouter").await.expect_err("the tool is unknown");

    assert!(matches!(error, Error::NoSuchTool(_)), "{error:?}");
}

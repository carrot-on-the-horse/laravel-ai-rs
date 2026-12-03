//! Ported from tests/Feature/Providers/DeepSeek/ToolCallLoopTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Error, Promptable};
use serde_json::json;

use crate::common::agents::{MultiStepToolAgent, ToolUsingAgent};
use crate::common::openai::uniqid;
use crate::helpers::{self, HOST, body, fake_response, tool_call_json};

/// `fakeUniqueDeepSeekToolCallResponse()`.
fn unique_tool_call_response() -> FakeResponse {
    client::response().json(tool_call_json(&format!("chatcmpl-tool-{}", uniqid()), &format!("call_{}", uniqid())))
}

#[laravel::test(app = helpers::app)]
async fn tool_calls_trigger_follow_up_request(_app: Application) {
    let http = client::fake().with(HOST, client::sequence().push(unique_tool_call_response()).push(fake_response("The number is 72019")));

    ToolUsingAgent::fixed().prompt("Generate a random number").provider("deepseek").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    let messages = body(&sent[1])["messages"].as_array().cloned().unwrap_or_default();
    assert!(messages.iter().any(|m| m["role"] == "assistant" && m.get("tool_calls").is_some()));
    assert!(messages.iter().any(|m| m["role"] == "tool"));
}

#[laravel::test(app = helpers::app)]
async fn max_steps_limits_tool_call_depth(_app: Application) {
    let http = client::fake().with(
        HOST,
        client::sequence()
            .push(unique_tool_call_response())
            .push(unique_tool_call_response())
            .push(unique_tool_call_response())
            .push(fake_response("Done")),
    );

    let _ = ToolUsingAgent::fixed().prompt("Generate numbers").provider("deepseek").await;

    assert!(http.sent().len() <= 3);
}

#[laravel::test(app = helpers::app)]
async fn multi_step_tool_loop_returns_accumulated_response_shape(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::sequence().push(unique_tool_call_response()).push(unique_tool_call_response()).push(fake_response("Done")),
    );

    let response = MultiStepToolAgent.prompt("Generate numbers").provider("deepseek").await.unwrap();

    assert_eq!(response.to_string(), "Done");
    assert_eq!(response.messages.len(), 5);
    assert_eq!(response.steps.len(), 3);
    assert_eq!(response.tool_calls.len(), 2);
    assert_eq!(response.tool_results.len(), 2);
    assert_eq!(response.usage.input_tokens, 21);
    assert_eq!(response.usage.output_tokens, 11);
}

#[laravel::test(app = helpers::app)]
async fn unknown_tool_call_throws_no_such_tool_exception(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::response().json(json!({
            "id": "chatcmpl-tool-unknown",
            "object": "chat.completion",
            "model": "deepseek-chat",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{"id": "call_unknown", "type": "function", "function": {"name": "UnregisteredTool", "arguments": "{}"}}],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        })),
    );

    let error = MultiStepToolAgent.prompt("Generate numbers").provider("deepseek").await.expect_err("the tool is unknown");

    assert!(matches!(error, Error::NoSuchTool(_)), "{error:?}");
}

//! Ported from tests/Feature/Providers/Ollama/ToolCallLoopTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Error, Promptable};
use serde_json::Value;

use crate::common::agents::{MultiStepToolAgent, ToolUsingAgent};
use crate::{app, body, text_response, tool_call_response, unique_tool_call_response};

/// The follow-up request's messages after the given tool call response.
async fn follow_up_messages(first: client::FakeResponse) -> Vec<Value> {
    let http = client::fake().with("*", client::sequence().push(first).push(text_response("The number is 72019")));

    ToolUsingAgent::fixed().prompt("Generate a random number").provider("ollama").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    body(&sent[1])["messages"].as_array().cloned().unwrap()
}

#[laravel::test(app = app)]
async fn tool_calls_trigger_follow_up_request(_app: Application) {
    let messages = follow_up_messages(unique_tool_call_response()).await;

    assert!(messages.iter().any(|m| m["role"] == "assistant" && m.get("tool_calls").is_some()));
    assert!(messages.iter().any(|m| m["role"] == "tool"));
}

#[laravel::test(app = app)]
async fn tool_result_message_uses_tool_name_field(_app: Application) {
    let messages = follow_up_messages(unique_tool_call_response()).await;

    let tool = messages.iter().find(|m| m["role"] == "tool").expect("a tool message");
    assert_eq!(tool["tool_name"], "FixedNumberGenerator");
    assert!(tool.get("tool_call_id").is_none());
}

#[laravel::test(app = app)]
async fn max_steps_limits_tool_call_depth(_app: Application) {
    let http = client::fake().with(
        "*",
        client::sequence()
            .push(unique_tool_call_response())
            .push(unique_tool_call_response())
            .push(unique_tool_call_response())
            .push(text_response("Done")),
    );

    let _ = ToolUsingAgent::fixed().prompt("Generate numbers").provider("ollama").await;

    assert!(http.sent().len() <= 3);
}

#[laravel::test(app = app)]
async fn tool_calls_without_id_are_executed_with_a_generated_id(_app: Application) {
    let messages = follow_up_messages(tool_call_response("FixedNumberGenerator", None, "tool_calls")).await;

    let tool = messages.iter().find(|m| m["role"] == "tool").expect("a tool message");
    assert_eq!(tool["tool_name"], "FixedNumberGenerator");
}

#[laravel::test(app = app)]
async fn tool_calls_are_executed_even_when_done_reason_is_stop(_app: Application) {
    let http = client::fake().with(
        "*",
        client::sequence().push(tool_call_response("FixedNumberGenerator", Some("call_123"), "stop")).push(text_response("The number is 72019")),
    );

    let response = ToolUsingAgent::fixed().prompt("Generate a number").provider("ollama").await.unwrap();

    assert_eq!(http.sent().len(), 2);
    assert_eq!(response.text, "The number is 72019");
}

#[laravel::test(app = app)]
async fn multi_step_tool_loop_returns_accumulated_response_shape(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::sequence().push(unique_tool_call_response()).push(unique_tool_call_response()).push(text_response("Done")),
    );

    let response = MultiStepToolAgent.prompt("Generate numbers").provider("ollama").await.unwrap();

    assert_eq!(response.to_string(), "Done");
    assert_eq!(response.messages.len(), 5);
    assert_eq!(response.steps.len(), 3);
    assert_eq!(response.tool_calls.len(), 2);
    assert_eq!(response.tool_results.len(), 2);
    assert_eq!(response.usage.input_tokens, 21);
    assert_eq!(response.usage.output_tokens, 11);
}

#[laravel::test(app = app)]
async fn unregistered_tool_call_throws_nosuchtoolexception(_app: Application) {
    let _http = client::fake().with("*", tool_call_response("UnregisteredTool", Some("call_123"), "tool_calls"));

    let error = MultiStepToolAgent.prompt("Generate a number").provider("ollama").await.unwrap_err();

    assert!(matches!(error, Error::NoSuchTool(_)), "{error:?}");
}

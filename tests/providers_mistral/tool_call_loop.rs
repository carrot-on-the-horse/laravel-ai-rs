//! Ported from tests/Feature/Providers/Mistral/ToolCallLoopTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Error, Promptable};
use serde_json::json;

use crate::common::agents::{MultiStepToolAgent, ToolUsingAgent};
use crate::{app, body, text_response, unique_tool_call_response};

#[laravel::test(app = app)]
async fn tool_calls_trigger_follow_up_request(_app: Application) {
    let http = client::fake().with(
        "*",
        client::sequence().push(unique_tool_call_response("FixedNumberGenerator")).push(text_response("The number is 72019")),
    );

    ToolUsingAgent::fixed().prompt("Generate a random number").provider("mistral").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    let messages = body(&sent[1])["messages"].as_array().cloned().unwrap();
    assert!(messages.iter().any(|m| m["role"] == "assistant" && m["tool_calls"].as_array().is_some_and(|calls| !calls.is_empty())));
    assert!(messages.iter().any(|m| m["role"] == "tool"));
}

#[laravel::test(app = app)]
async fn max_steps_limits_tool_call_depth(_app: Application) {
    let http = client::fake().with(
        "*",
        client::sequence()
            .push(unique_tool_call_response("FixedNumberGenerator"))
            .push(unique_tool_call_response("FixedNumberGenerator"))
            .push(unique_tool_call_response("FixedNumberGenerator"))
            .push(text_response("Done")),
    );

    let _ = ToolUsingAgent::fixed().prompt("Generate numbers").provider("mistral").await;

    assert!(http.sent().len() <= 3);
}

#[laravel::test(app = app)]
async fn multi_step_tool_loop_returns_accumulated_response_shape(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::sequence()
            .push(unique_tool_call_response("FixedNumberGenerator"))
            .push(unique_tool_call_response("FixedNumberGenerator"))
            .push(text_response("Done")),
    );

    let response = MultiStepToolAgent.prompt("Generate numbers").provider("mistral").await.unwrap();

    assert_eq!(response.to_string(), "Done");
    assert_eq!(response.messages.len(), 5);
    assert_eq!(response.steps.len(), 3);
    assert_eq!(response.tool_calls.len(), 2);
    assert_eq!(response.tool_results.len(), 2);
    assert_eq!(response.usage.input_tokens, 30);
    assert_eq!(response.usage.output_tokens, 15);
}

#[laravel::test(app = app)]
async fn unregistered_tool_call_throws(_app: Application) {
    let _http = client::fake().with("*", client::sequence().push(unique_tool_call_response("NonExistentTool")));

    let error = MultiStepToolAgent.prompt("Generate numbers").provider("mistral").await.unwrap_err();

    assert!(matches!(error, Error::NoSuchTool(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn follow_up_request_includes_original_messages(_app: Application) {
    let http = client::fake().with(
        "*",
        client::sequence().push(unique_tool_call_response("FixedNumberGenerator")).push(text_response("The number is 72019")),
    );

    ToolUsingAgent::fixed().prompt("Generate a number").provider("mistral").await.unwrap();

    let messages = body(&http.sent()[1])["messages"].as_array().cloned().unwrap();
    assert!(messages.iter().any(|m| m["role"] == "user"));
}

#[laravel::test(app = app)]
async fn follow_up_response_with_block_content_is_flattened_to_text(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::sequence().push(unique_tool_call_response("FixedNumberGenerator")).push(text_response(json!([
            {"type": "text", "text": "The number is 72019"},
            {"type": "reference", "reference_ids": ["search_documents"]},
        ]))),
    );

    let response = ToolUsingAgent::fixed().prompt("Generate a number").provider("mistral").await.unwrap();

    assert_eq!(response.text, "The number is 72019");
}

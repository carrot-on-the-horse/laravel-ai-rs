//! Ported from tests/Feature/Providers/Cohere/ToolCallLoopTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::responses::data::FinishReason;
use laravel_ai_rs::{Error, Promptable};
use serde_json::{Value, json};

use crate::common::agents::{MultiStepToolAgent, ToolUsingAgent};
use crate::{text, text_app as app, tool_call_response};

#[laravel::test(app = app)]
async fn tool_calls_trigger_follow_up_request(_app: Application) {
    let http = client::fake().with(
        "*",
        client::sequence().push(tool_call_response("FixedNumberGenerator", "call_1", "{}")).push(text("The random number generated is 72019.")),
    );

    let response = ToolUsingAgent::fixed().prompt("Generate a random number").provider("cohere").await.unwrap();

    assert_eq!(http.sent().len(), 2);
    assert_eq!(response.text, "The random number generated is 72019.");
    assert_eq!(response.tool_calls.len(), 1);
    assert_eq!(response.tool_calls[0].name, "FixedNumberGenerator");
    assert_eq!(response.tool_results[0].result, json!("72019"));
    assert_eq!(response.steps[0].finish_reason, FinishReason::ToolCalls);
}

#[laravel::test(app = app)]
async fn tool_call_arguments_are_decoded(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::sequence().push(tool_call_response("RandomNumberGenerator", "call_1", r#"{"min":1,"max":10}"#)).push(text("Done")),
    );

    let response = ToolUsingAgent::default().prompt("Generate a random number").provider("cohere").await.unwrap();

    assert_eq!(Value::Object(response.tool_calls[0].arguments.clone()), json!({"min": 1, "max": 10}));
}

#[laravel::test(app = app)]
async fn empty_tool_call_arguments_decode_to_an_empty_array(_app: Application) {
    let _http =
        client::fake().with("*", client::sequence().push(tool_call_response("FixedNumberGenerator", "call_1", "")).push(text("Done")));

    let response = ToolUsingAgent::fixed().prompt("Generate a random number").provider("cohere").await.unwrap();

    assert!(response.tool_calls[0].arguments.is_empty());
}

#[laravel::test(app = app)]
async fn multi_step_tool_loop_accumulates_usage(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::sequence().push(tool_call_response("FixedNumberGenerator", "call_1", "{}")).push(text("The number is 72019")),
    );

    let response = MultiStepToolAgent.prompt("Generate a number").provider("cohere").await.unwrap();

    assert_eq!(response.steps.len(), 2);
    assert_eq!(response.usage.input_tokens, 1439 + 557);
    assert_eq!(response.usage.output_tokens, 47 + 8);
}

#[laravel::test(app = app)]
async fn unregistered_tool_call_throws(_app: Application) {
    let _http = client::fake().with("*", tool_call_response("UnknownTool", "call_1", "{}"));

    let error = ToolUsingAgent::fixed().prompt("Generate a number").provider("cohere").await.unwrap_err();

    assert!(matches!(error, Error::NoSuchTool(_)), "{error:?}");
}

//! Ported from tests/Feature/Providers/Bedrock/ToolCallLoopTest.php.

use std::sync::Arc;

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::gateway::TextGenerationOptions;
use laravel_ai_rs::gateway::text_loop::LoopInput;
use laravel_ai_rs::json_schema::JsonSchema;
use laravel_ai_rs::messages::Message;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::{Error, Tool};
use serde_json::{Value, json};

use crate::common::tools::{ApprovableNumberGenerator, FixedNumberGenerator};
use crate::helpers::{
    self, MODEL, body, content_block_delta, content_block_start, content_block_stop, generate, input, message_stop, result, stream, stream_result,
    text_result,
};

/// `bedrockToolCallResponse()`.
fn tool_call_response(id: &str) -> FakeResponse {
    tool_call_named(id, "FixedNumberGenerator")
}

fn tool_call_named(id: &str, name: &str) -> FakeResponse {
    result(json!({
        "output": {"message": {"content": [{"toolUse": {"toolUseId": id, "name": name, "input": []}}]}},
        "usage": {"inputTokens": 7, "outputTokens": 3},
        "stopReason": "tool_use",
    }))
}

/// `bedrockTextResponse()`.
fn text_response(text: &str) -> FakeResponse {
    text_result(text, 7, 5)
}

fn fixed() -> Vec<Arc<dyn Tool>> {
    vec![Arc::new(FixedNumberGenerator::default())]
}

fn max_steps(steps: u32) -> Option<TextGenerationOptions> {
    Some(TextGenerationOptions { max_steps: Some(steps), ..Default::default() })
}

#[laravel::test(app = helpers::app)]
async fn multi_step_tool_loop_returns_accumulated_response_shape(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::sequence().push(tool_call_response("t1")).push(tool_call_response("t2")).push(text_response("Done")),
    );

    let response = generate(LoopInput {
        messages: vec![Message::user("Generate numbers")],
        tools: fixed(),
        options: max_steps(5),
        ..input(MODEL)
    })
    .await
    .unwrap();

    assert_eq!(response.text, "Done");
    assert_eq!(response.messages.len(), 5);
    assert_eq!(response.steps.len(), 3);
    assert_eq!(response.tool_calls.len(), 2);
    assert_eq!(response.tool_results.len(), 2);
    assert_eq!(response.usage.input_tokens, 21);
    assert_eq!(response.usage.output_tokens, 11);
}

#[laravel::test(app = helpers::app)]
async fn max_steps_limits_tool_call_depth(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::sequence()
            .push(tool_call_response("t1"))
            .push(tool_call_response("t2"))
            .push(tool_call_response("t3"))
            .push(text_response("Done")),
    );

    let response = generate(LoopInput {
        messages: vec![Message::user("Generate numbers")],
        tools: fixed(),
        options: max_steps(2),
        ..input(MODEL)
    })
    .await
    .unwrap();

    assert_eq!(response.steps.len(), 2);
}

#[laravel::test(app = helpers::app)]
async fn unknown_tool_call_throws_nosuchtoolexception(_app: Application) {
    let _http = client::fake().with("*", tool_call_named("t1", "NonExistentTool"));

    let error = generate(LoopInput { tools: fixed(), ..input(MODEL) }).await.unwrap_err();

    assert!(matches!(error, Error::NoSuchTool(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn structured_output_is_parsed_from_the_synthetic_tool_call(_app: Application) {
    let http = client::fake().with(
        "*",
        result(json!({
            "output": {"message": {"content": [{"toolUse": {"toolUseId": "s1", "name": "structured_output", "input": {"symbol": "Fe"}}}]}},
            "usage": {"inputTokens": 8, "outputTokens": 4},
            "stopReason": "tool_use",
        })),
    );

    let response = generate(LoopInput { schema: Some(vec![("symbol".into(), JsonSchema::string())]), ..input(MODEL) }).await.unwrap();

    let request = body(&http.sent()[0]);
    assert_eq!(response.structured.as_ref().unwrap()["symbol"], "Fe");
    assert_eq!(response.steps.len(), 1);
    assert_eq!(response.usage.input_tokens, 8);
    assert_eq!(response.usage.output_tokens, 4);
    assert_eq!(request["toolConfig"]["toolChoice"], json!({"tool": {"name": "structured_output"}}));
    assert!(request.get("system").is_none());
}

#[laravel::test(app = helpers::app)]
async fn structured_output_is_parsed_from_the_json_answer_of_models_that_reject_forced_tool_choice(_app: Application) {
    let http = client::fake().with("*", text_response(r#"{"symbol": "Fe"}"#));

    let response = generate(LoopInput {
        instructions: Some("You are a helpful assistant.".into()),
        schema: Some(vec![("symbol".into(), JsonSchema::string())]),
        ..input("us.anthropic.claude-sonnet-5-5")
    })
    .await
    .unwrap();

    let request = body(&http.sent()[0]);
    assert_eq!(response.structured, Some(json!({"symbol": "Fe"})));
    assert!(request.get("toolConfig").is_none());
    let system = request["system"].as_array().unwrap();
    assert_eq!(system.len(), 2);
    assert_eq!(system[0], json!({"text": "You are a helpful assistant."}));
    assert!(system[1]["text"].as_str().unwrap().contains("\"symbol\""));
}

#[laravel::test(app = helpers::app)]
async fn models_that_reject_forced_tool_choice_keep_real_tools_on_auto_selection_before_the_json_answer(_app: Application) {
    let http = client::fake().with("*", client::sequence().push(tool_call_response("t1")).push(text_response(r#"{"number": 42}"#)));

    let response = generate(LoopInput {
        messages: vec![Message::user("Generate a number")],
        tools: fixed(),
        schema: Some(vec![("number".into(), JsonSchema::integer())]),
        options: max_steps(2),
        ..input("us.anthropic.claude-opus-5-5")
    })
    .await
    .unwrap();

    assert_eq!(response.structured, Some(json!({"number": 42})));
    assert_eq!(response.tool_results.len(), 1);
    assert_eq!(http.sent().len(), 2);
    for request in http.sent() {
        let config = &body(&request)["toolConfig"];
        assert!(config.get("toolChoice").is_none());
        let names: Vec<Value> = config["tools"].as_array().unwrap().iter().map(|tool| tool["toolSpec"]["name"].clone()).collect();
        assert_eq!(names, [json!("FixedNumberGenerator")]);
    }
}

#[laravel::test(app = helpers::app)]
async fn structured_runs_paused_for_tool_approval_keep_the_structured_response_shape(_app: Application) {
    let _http = client::fake().with("*", tool_call_named("t1", "ApprovableNumberGenerator"));

    let response = generate(LoopInput {
        messages: vec![Message::user("Generate a number")],
        tools: vec![Arc::new(ApprovableNumberGenerator)],
        schema: Some(vec![("number".into(), JsonSchema::integer())]),
        options: max_steps(2),
        ..input(MODEL)
    })
    .await
    .unwrap();

    assert_eq!(response.structured, Some(json!({})));
    assert_eq!(response.pending_approvals.len(), 1);
    assert_eq!(response.pending_approvals[0].id, "t1");
}

#[laravel::test(app = helpers::app)]
async fn streaming_tool_loop_emits_a_single_stream_end_with_accumulated_usage(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::sequence()
            .push(stream_result(&[
                content_block_start(0, Some(json!({"toolUse": {"toolUseId": "t1", "name": "FixedNumberGenerator"}}))),
                content_block_delta(0, json!({"toolUse": {"input": "{}"}})),
                content_block_stop(0),
                message_stop("tool_use"),
                json!({"metadata": {"usage": {"inputTokens": 5, "outputTokens": 2}}}),
            ]))
            .push(stream_result(&[
                content_block_start(0, None),
                content_block_delta(0, json!({"text": "Done"})),
                content_block_stop(0),
                message_stop("end_turn"),
                json!({"metadata": {"usage": {"inputTokens": 5, "outputTokens": 2}}}),
            ])),
    );

    let events = stream(LoopInput { tools: fixed(), ..input(MODEL) }).await.unwrap();

    let ends: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::StreamEnd(end) => Some(end),
            _ => None,
        })
        .collect();
    assert_eq!(ends.len(), 1);
    assert_eq!(ends[0].reason, "stop");
    assert_eq!(ends[0].usage.input_tokens, 10);
    assert_eq!(ends[0].usage.output_tokens, 4);
    assert_eq!(events.iter().filter(|event| matches!(event, StreamEvent::ToolResult(_))).count(), 1);
    assert!(matches!(events.last(), Some(StreamEvent::StreamEnd(_))));
}

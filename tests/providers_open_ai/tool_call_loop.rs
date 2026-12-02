//! Ported from tests/Feature/Providers/OpenAi/ToolCallLoopTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Promptable, ToolChoice};

use crate::common::agents::{MultiStepToolAgent, ToolChoiceAgent, ToolUsingAgent};
use crate::common::openai::{self, body, fake_response, uniqid};

/// `fakeUniqueOpenAiToolCallResponse()`.
fn unique_tool_call_response() -> FakeResponse {
    let id = uniqid();
    client::response().json(openai::tool_call_json(&format!("resp_tool_{id}"), &format!("fc_{id}"), &format!("call_{id}"), "FixedNumberGenerator", "{}"))
}

/// `fakeOpenAiRandomNumberToolCallResponse()`.
fn random_number_tool_call_response() -> FakeResponse {
    let id = uniqid();
    client::response().json(openai::tool_call_json(
        &format!("resp_tool_{id}"),
        &format!("fc_{id}"),
        &format!("call_{id}"),
        "RandomNumberGenerator",
        r#"{"min":1,"max":10}"#,
    ))
}

#[laravel::test(app = openai::app)]
async fn tool_calls_trigger_follow_up_request(_app: Application) {
    let http = client::fake().with(
        "api.openai.com/*",
        client::sequence().push(unique_tool_call_response()).push(fake_response("The number is 72019")),
    );

    ToolUsingAgent::fixed().prompt("Generate a random number").provider("openai").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    let follow_up = body(&sent[1]);
    assert!(follow_up.get("previous_response_id").is_some());
    assert!(follow_up["input"].as_array().unwrap().iter().any(|item| item["type"] == "function_call_output"));
}

#[laravel::test(app = openai::app)]
async fn max_steps_limits_tool_call_depth(_app: Application) {
    let http = client::fake().with(
        "api.openai.com/*",
        client::sequence()
            .push(unique_tool_call_response())
            .push(unique_tool_call_response())
            .push(unique_tool_call_response())
            .push(fake_response("Done")),
    );

    let _ = ToolUsingAgent::fixed().prompt("Generate numbers").provider("openai").await;

    assert!(http.sent().len() <= 3);
}

#[laravel::test(app = openai::app)]
async fn multi_step_tool_loop_returns_accumulated_response_shape(_app: Application) {
    let _http = client::fake().with(
        "api.openai.com/*",
        client::sequence().push(unique_tool_call_response()).push(unique_tool_call_response()).push(fake_response("Done")),
    );

    let response = MultiStepToolAgent.prompt("Generate numbers").provider("openai").await.unwrap();

    assert_eq!(response.to_string(), "Done");
    assert_eq!(response.messages.len(), 5);
    assert_eq!(response.steps.len(), 3);
    assert_eq!(response.tool_calls.len(), 2);
    assert_eq!(response.tool_results.len(), 2);
    assert_eq!(response.usage.input_tokens, 21);
    assert_eq!(response.usage.output_tokens, 11);
}

#[laravel::test(app = openai::app)]
async fn a_forced_tool_choice_is_released_on_the_follow_up_request(_app: Application) {
    let http = client::fake().with(
        "api.openai.com/*",
        client::sequence().push(random_number_tool_call_response()).push(fake_response("The number is 7")),
    );

    ToolChoiceAgent::new(ToolChoice::required()).prompt("Generate a random number").provider("openai").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    assert_eq!(body(&sent[0])["tool_choice"], "required");
    assert_eq!(body(&sent[1])["tool_choice"], "auto");
}

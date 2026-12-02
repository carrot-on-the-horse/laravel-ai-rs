//! Ported from tests/Feature/Providers/Anthropic/RawResponseTest.php.
//! The event and serialization cases are ported with events and conversation storage.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;

use crate::common::agents::{AssistantAgent, StructuredAgent, ToolUsingAgent};
use crate::common::anthropic::{self, structured_response, text_response, unique_tool_call_response};

#[laravel::test(app = anthropic::app)]
async fn text_responses_expose_the_raw_http_response(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", text_response("Hello there"));

    let response = AssistantAgent.prompt("Hi").provider("anthropic").await.unwrap();

    assert_eq!(response.raw.as_ref().expect("the raw response is kept").json()["content"][0]["text"], "Hello there");
}

#[laravel::test(app = anthropic::app)]
async fn structured_responses_expose_the_raw_http_response(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", structured_response(serde_json::json!({"name": "Taylor", "age": 30})));

    let response = StructuredAgent.prompt("Tell me about Taylor").provider("anthropic").await.unwrap();

    assert_eq!(response.raw.as_ref().expect("the raw response is kept").json()["id"], "msg_123");
}

fn tool_loop() -> client::Sequence {
    client::sequence().push(unique_tool_call_response()).push(text_response("The number is 72019"))
}

#[laravel::test(app = anthropic::app)]
async fn tool_call_loops_expose_the_raw_http_response_of_the_final_step(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", tool_loop());

    let response = ToolUsingAgent::fixed().prompt("Generate a random number").provider("anthropic").await.unwrap();

    assert_eq!(response.raw.as_ref().expect("the raw response is kept").json()["content"][0]["text"], "The number is 72019");
}

#[laravel::test(app = anthropic::app)]
async fn each_step_exposes_the_raw_http_response_of_its_own_request(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", tool_loop());

    let response = ToolUsingAgent::fixed().prompt("Generate a random number").provider("anthropic").await.unwrap();

    assert_eq!(response.steps.len(), 2);
    assert_eq!(response.steps[0].raw.as_ref().unwrap().json()["stop_reason"], "tool_use");
    assert_eq!(response.steps[1].raw.as_ref().unwrap().json()["content"][0]["text"], "The number is 72019");
}

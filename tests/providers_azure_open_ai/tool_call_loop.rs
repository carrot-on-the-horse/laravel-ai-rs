//! Ported from tests/Feature/Providers/AzureOpenAi/ToolCallLoopTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use serde_json::json;

use crate::common::agents::{MultiStepToolAgent, ToolUsingAgent};
use crate::common::openai::uniqid;
use crate::helpers::{self, PROVIDER, body, fake_azure_response};

const HOST: &str = "my-resource.cognitiveservices.azure.com/*";

/// `fakeUniqueAzureToolCallResponse()`.
fn unique_tool_call_response() -> FakeResponse {
    let id = uniqid();
    client::response().json(json!({
        "id": format!("resp_azure_tool_{id}"),
        "status": "completed",
        "model": "gpt-4o",
        "output": [{
            "type": "function_call",
            "id": format!("fc_{id}"),
            "call_id": format!("call_{id}"),
            "name": "FixedNumberGenerator",
            "arguments": "{}",
            "status": "completed",
        }],
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }))
}

#[laravel::test(app = helpers::app)]
async fn tool_calls_trigger_follow_up_request(_app: Application) {
    let http = client::fake().with(HOST, client::sequence().push(unique_tool_call_response()).push(fake_azure_response("The number is 72019")));

    ToolUsingAgent::fixed().prompt("Generate a random number").provider(PROVIDER).await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    let follow_up = body(&sent[1]);
    assert!(follow_up.get("previous_response_id").is_some());
    assert!(follow_up["input"].as_array().unwrap().iter().any(|item| item["type"] == "function_call_output"));
}

#[laravel::test(app = helpers::app)]
async fn max_steps_limits_tool_call_depth(_app: Application) {
    let http = client::fake().with(
        HOST,
        client::sequence()
            .push(unique_tool_call_response())
            .push(unique_tool_call_response())
            .push(unique_tool_call_response())
            .push(fake_azure_response("Done")),
    );

    let _ = ToolUsingAgent::fixed().prompt("Generate numbers").provider(PROVIDER).await;

    assert!(http.sent().len() <= 3);
}

#[laravel::test(app = helpers::app)]
async fn multi_step_tool_loop_returns_accumulated_response_shape(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::sequence().push(unique_tool_call_response()).push(unique_tool_call_response()).push(fake_azure_response("Done")),
    );

    let response = MultiStepToolAgent.prompt("Generate numbers").provider(PROVIDER).await.unwrap();

    assert_eq!(response.to_string(), "Done");
    assert_eq!(response.messages.len(), 5);
    assert_eq!(response.steps.len(), 3);
    assert_eq!(response.tool_calls.len(), 2);
    assert_eq!(response.tool_results.len(), 2);
    assert_eq!(response.usage.input_tokens, 21);
    assert_eq!(response.usage.output_tokens, 11);
}

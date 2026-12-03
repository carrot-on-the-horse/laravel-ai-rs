//! Ported from tests/Feature/Providers/Xai/ToolCallLoopTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;

use crate::common::agents::ToolUsingAgent;
use crate::helpers::{self, body, fake_text_response, fake_tool_call_response, uniqid};

#[laravel::test(app = helpers::app)]
async fn tool_calls_trigger_follow_up_request(_app: Application) {
    let http = client::fake().with(
        "*",
        client::sequence().push(fake_tool_call_response("FixedNumberGenerator", None)).push(fake_text_response("The number is 72019")),
    );

    ToolUsingAgent::fixed().prompt("Generate a random number").provider("xai").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    let follow_up = body(&sent[1]);
    assert!(follow_up.get("previous_response_id").is_some());
    assert!(
        follow_up["input"].as_array().unwrap().iter().any(|item| item["type"] == "function_call_output"),
        "Follow-up request should include function_call_output"
    );
}

#[laravel::test(app = helpers::app)]
async fn max_steps_limits_tool_call_depth(_app: Application) {
    let call = || fake_tool_call_response("FixedNumberGenerator", Some(&format!("call_{}", uniqid())));
    let http = client::fake().with("*", client::sequence().push(call()).push(call()).push(call()).push(fake_text_response("Done")));

    let _ = ToolUsingAgent::fixed().prompt("Generate numbers").provider("xai").await;

    assert!(http.sent().len() <= 3);
}

#[laravel::test(app = helpers::app)]
async fn follow_up_request_preserves_tools(_app: Application) {
    let http = client::fake().with(
        "*",
        client::sequence().push(fake_tool_call_response("FixedNumberGenerator", None)).push(fake_text_response("The number is 72019")),
    );

    ToolUsingAgent::fixed().prompt("Generate a number").provider("xai").await.unwrap();

    let follow_up = body(&http.sent()[1]);
    assert!(follow_up["tools"].as_array().is_some_and(|tools| !tools.is_empty()));
}

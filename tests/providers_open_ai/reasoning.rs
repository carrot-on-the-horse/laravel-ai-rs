//! Ported from tests/Feature/Providers/OpenAi/ReasoningTest.php.
//! Cases comparing with streams, and the approval case, are ported with those features.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use serde_json::json;

use crate::common::agents::{OpenAiAgent, StructuredAgent, ToolUsingAgent};
use crate::common::openai::{self, fake_reasoned_response, fake_reasoned_tool_call_response, reasoning_item, reasoning_item_with_both};

#[laravel::test(app = openai::app)]
async fn a_summary_and_the_raw_reasoning_of_one_item_stay_separate_blocks(_app: Application) {
    let _http = client::fake().with(
        "api.openai.com/*",
        fake_reasoned_response(vec![reasoning_item_with_both("rs_1", "I weighed the options.", "Raw thoughts.")], "Answer"),
    );

    let response = OpenAiAgent.prompt("Hello").await.unwrap();

    assert_eq!(response.reasoning, "I weighed the options.\n\nRaw thoughts.");
}

#[laravel::test(app = openai::app)]
async fn reasoning_is_joined_across_every_step_of_a_tool_calling_turn(_app: Application) {
    let _http = client::fake().with(
        "api.openai.com/*",
        client::sequence()
            .push(fake_reasoned_tool_call_response(vec![reasoning_item("rs_0", &["I need a number."])]))
            .push(fake_reasoned_response(vec![reasoning_item("rs_1", &["The tool answered."])], "The number is 72019")),
    );

    let response = ToolUsingAgent::fixed().prompt("Generate a number").provider("openai").await.unwrap();

    assert_eq!(response.reasoning, "I need a number.\n\nThe tool answered.");
    assert_eq!(response.steps.iter().map(|s| s.reasoning.as_str()).collect::<Vec<_>>(), ["I need a number.", "The tool answered."]);
}

#[laravel::test(app = openai::app)]
async fn a_structured_response_carries_the_reasoning_that_produced_it(_app: Application) {
    let _http = client::fake().with(
        "api.openai.com/*",
        fake_reasoned_response(vec![reasoning_item("rs_1", &["Gold is Au."])], r#"{"symbol": "Au"}"#),
    );

    let response = StructuredAgent.prompt("Symbol for gold?").provider("openai").await.unwrap();

    assert_eq!(response.reasoning, "Gold is Au.");
    assert_eq!(response.structured, Some(json!({"symbol": "Au"})));
}

//! Ported from tests/Feature/Providers/OpenAi/ReasoningTest.php.
//! The approval case is ported with approvals.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use serde_json::json;

use crate::common::agents::{OpenAiAgent, StructuredAgent, ToolUsingAgent};
use crate::common::openai::{self, fake_reasoned_response, fake_reasoned_tool_call_response, reasoning_item, reasoning_item_with_both, reasoning_text_item};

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

#[laravel::test(app = openai::app)]
async fn prompt_joins_reasoning_blocks_exactly_as_a_stream_of_the_same_reasoning_does(_app: Application) {
    let items = vec![reasoning_item("rs_1", &["Let me ", "think..."]), reasoning_item("rs_2", &["Now I am sure."])];
    let _http = client::fake().with(
        "api.openai.com/*",
        client::sequence().push(fake_reasoned_response(items.clone(), "Answer")).push(openai::sse_response(&[
            openai::response_created(),
            json!({"type": "response.reasoning_summary_text.delta", "delta": "Let me ", "item_id": "rs_1"}),
            json!({"type": "response.reasoning_summary_text.delta", "delta": "think...", "item_id": "rs_1"}),
            json!({"type": "response.output_item.done", "item": items[0]}),
            json!({"type": "response.reasoning_summary_text.delta", "delta": "Now I am sure.", "item_id": "rs_2"}),
            json!({"type": "response.output_item.done", "item": items[1]}),
            openai::output_text_delta("Answer"),
            openai::output_text_done("Answer"),
            openai::completed(1, 1),
        ])),
    );

    let prompted = OpenAiAgent.prompt("Hello").await.unwrap();
    let mut streamed = OpenAiAgent.stream("Hello").await.unwrap();
    streamed.collect_events().await.unwrap();

    assert_eq!(prompted.reasoning, "Let me think...\n\nNow I am sure.");
    assert_eq!(prompted.reasoning, streamed.streamed().unwrap().reasoning);
}

#[laravel::test(app = openai::app)]
async fn prompt_reads_raw_reasoning_text_exactly_as_a_stream_of_the_same_reasoning_does(_app: Application) {
    let item = reasoning_text_item("rs_1", &["Raw ", "thoughts."]);
    let _http = client::fake().with(
        "api.openai.com/*",
        client::sequence().push(fake_reasoned_response(vec![item.clone()], "Answer")).push(openai::sse_response(&[
            openai::response_created(),
            json!({"type": "response.reasoning_text.delta", "delta": "Raw ", "item_id": "rs_1"}),
            json!({"type": "response.reasoning_text.delta", "delta": "thoughts.", "item_id": "rs_1"}),
            json!({"type": "response.output_item.done", "item": item}),
            openai::output_text_delta("Answer"),
            openai::output_text_done("Answer"),
            openai::completed(1, 1),
        ])),
    );

    let prompted = OpenAiAgent.prompt("Hello").await.unwrap();
    let mut streamed = OpenAiAgent.stream("Hello").await.unwrap();
    streamed.collect_events().await.unwrap();

    assert_eq!(prompted.reasoning, "Raw thoughts.");
    assert_eq!(prompted.reasoning, streamed.streamed().unwrap().reasoning);
}

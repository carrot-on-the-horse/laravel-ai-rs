//! Ported from tests/Feature/Providers/Xai/ReasoningTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use laravel_ai_rs::responses::data::FinishReason;
use serde_json::{Value, json};

use crate::common::agents::AssistantAgent;
use crate::helpers::{self, fake_reasoned_text_response};

async fn reasoning_of(items: Vec<Value>) -> String {
    let _http = client::fake().with("*", fake_reasoned_text_response(items, "Answer", false));

    AssistantAgent.prompt("Hi").provider("xai").await.unwrap().reasoning.clone()
}

#[laravel::test(app = helpers::app)]
async fn prompt_reads_reasoning_off_the_response(app: Application) {
    let cases = [
        (
            "reasoning summary",
            json!({"type": "reasoning", "id": "rs_1", "summary": [
                {"type": "summary_text", "text": "Let me "},
                {"type": "summary_text", "text": "think..."},
            ]}),
            "Let me think...",
        ),
        (
            "reasoning text",
            json!({"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": "Raw thoughts."}]}),
            "Raw thoughts.",
        ),
    ];

    for (name, item, expected) in cases {
        let reasoning = app.scope(async || reasoning_of(vec![item]).await).await;

        assert_eq!(reasoning, expected, "{name}");
    }
}

#[laravel::test(app = helpers::app)]
async fn prompt_reads_the_answer_and_finish_reason_whichever_side_of_the_message_the_reasoning_sits_on(app: Application) {
    for reasoning_first in [false, true] {
        app.scope(async || {
            let _http = client::fake().with(
                "*",
                fake_reasoned_text_response(
                    vec![json!({"type": "reasoning", "id": "rs_1", "status": "completed", "summary": [{"type": "summary_text", "text": "Let me think..."}]})],
                    "The answer is 303.",
                    reasoning_first,
                ),
            );

            let response = AssistantAgent.prompt("Hi").provider("xai").await.unwrap();

            assert_eq!(response.text, "The answer is 303.", "{reasoning_first}");
            assert_eq!(response.reasoning, "Let me think...", "{reasoning_first}");
            assert_eq!(response.steps.last().unwrap().finish_reason, FinishReason::Stop, "{reasoning_first}");
        })
        .await;
    }
}

#[laravel::test(app = helpers::app)]
async fn a_summary_and_the_raw_reasoning_of_one_item_stay_separate_blocks(_app: Application) {
    let reasoning = reasoning_of(vec![json!({
        "type": "reasoning",
        "id": "rs_1",
        "summary": [{"type": "summary_text", "text": "I weighed the options."}],
        "content": [{"type": "reasoning_text", "text": "Raw thoughts."}],
    })])
    .await;

    assert_eq!(reasoning, "I weighed the options.\n\nRaw thoughts.");
}

#[laravel::test(app = helpers::app)]
async fn prompt_separates_each_reasoning_block_with_a_blank_line(_app: Application) {
    let reasoning = reasoning_of(vec![
        json!({"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "First."}]}),
        json!({"type": "reasoning", "id": "rs_2", "summary": [{"type": "summary_text", "text": "   "}]}),
        json!({"type": "reasoning", "id": "rs_3", "summary": [{"type": "summary_text", "text": "Second."}]}),
    ])
    .await;

    assert_eq!(reasoning, "First.\n\nSecond.");
}

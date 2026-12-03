//! Ported from tests/Feature/Providers/Cohere/ReasoningTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use serde_json::json;

use crate::common::agents::AssistantAgent;
use crate::{text, text_app as app};

#[laravel::test(app = app)]
async fn prompt_reads_the_thinking_blocks_off_the_response(_app: Application) {
    let _http = client::fake().with("*", text(json!([{"type": "thinking", "thinking": "Let me think..."}, {"type": "text", "text": "Hello"}])));

    let response = AssistantAgent.prompt("Hi").provider("cohere").await.unwrap();

    assert_eq!(response.reasoning, "Let me think...");
    assert_eq!(response.text, "Hello");
}

#[laravel::test(app = app)]
async fn prompt_separates_each_thinking_block_with_a_blank_line(_app: Application) {
    let _http = client::fake().with(
        "*",
        text(json!([
            {"type": "thinking", "thinking": "First."},
            {"type": "thinking", "thinking": "   "},
            {"type": "thinking", "thinking": "Second."},
            {"type": "text", "text": "Hello"},
        ])),
    );

    assert_eq!(AssistantAgent.prompt("Hi").provider("cohere").await.unwrap().reasoning, "First.\n\nSecond.");
}

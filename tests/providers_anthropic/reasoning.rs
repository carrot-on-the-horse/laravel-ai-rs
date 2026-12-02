//! Ported from tests/Feature/Providers/Anthropic/ReasoningTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use serde_json::json;

use crate::common::agents::AssistantAgent;
use crate::common::anthropic::{self, thinking_response};

#[laravel::test(app = anthropic::app)]
async fn prompt_reads_thinking_blocks_off_the_response(_app: Application) {
    let _http = client::fake().with(
        "*",
        thinking_response(json!([
            {"type": "thinking", "thinking": "Let me think...", "signature": "sig-1"},
            {"type": "text", "text": "Hello"},
        ])),
    );

    assert_eq!(AssistantAgent.prompt("Hi").provider("anthropic").await.unwrap().reasoning, "Let me think...");
}

#[laravel::test(app = anthropic::app)]
async fn prompt_separates_each_thinking_block_with_a_blank_line(_app: Application) {
    let _http = client::fake().with(
        "*",
        thinking_response(json!([
            {"type": "thinking", "thinking": "First.", "signature": "sig-1"},
            {"type": "thinking", "thinking": "   ", "signature": "sig-2"},
            {"type": "thinking", "thinking": "Second.", "signature": "sig-3"},
            {"type": "text", "text": "Hello"},
        ])),
    );

    assert_eq!(AssistantAgent.prompt("Hi").provider("anthropic").await.unwrap().reasoning, "First.\n\nSecond.");
}

#[laravel::test(app = anthropic::app)]
async fn redacted_thinking_contributes_no_reasoning_text(_app: Application) {
    let _http = client::fake().with(
        "*",
        thinking_response(json!([
            {"type": "redacted_thinking", "data": "encrypted-blob"},
            {"type": "text", "text": "Hello"},
        ])),
    );

    assert_eq!(AssistantAgent.prompt("Hi").provider("anthropic").await.unwrap().reasoning, "");
}

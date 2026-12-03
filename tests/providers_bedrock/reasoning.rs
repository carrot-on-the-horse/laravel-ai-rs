//! Ported from tests/Feature/Providers/Bedrock/ReasoningTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::messages::Message;
use serde_json::json;

use crate::helpers::{self, MODEL, generate, input, result};

#[laravel::test(app = helpers::app)]
async fn joins_reasoning_blocks_into_the_response_reasoning(_app: Application) {
    let _http = client::fake().with(
        "*",
        result(json!({
            "output": {"message": {"content": [
                {"reasoningContent": {"reasoningText": {"text": "First.", "signature": "sig-1"}}},
                {"reasoningContent": {"redactedContent": "encrypted-blob"}},
                {"reasoningContent": {"reasoningText": {"text": "Second.", "signature": "sig-2"}}},
                {"text": "Hello"},
            ]}},
            "usage": {"inputTokens": 10, "outputTokens": 5},
            "stopReason": "end_turn",
        })),
    );

    let response = generate(input(MODEL)).await.unwrap();

    assert_eq!(response.reasoning, "First.\n\nSecond.");
}

#[laravel::test(app = helpers::app)]
async fn captures_reasoning_content_into_replayblocks(_app: Application) {
    let _http = client::fake().with(
        "*",
        result(json!({
            "output": {"message": {"content": [
                {"reasoningContent": {"reasoningText": {"text": "thinking...", "signature": "sig-1"}}},
                {"text": "Hello"},
            ]}},
            "usage": {"inputTokens": 10, "outputTokens": 5},
            "stopReason": "end_turn",
        })),
    );

    let response = generate(input(MODEL)).await.unwrap();

    let assistant = response
        .messages
        .iter()
        .find_map(|message| match message {
            Message::Assistant(assistant) => Some(assistant),
            _ => None,
        })
        .unwrap();
    assert_eq!(
        assistant.replay_blocks,
        [json!({"reasoningContent": {"reasoningText": {"text": "thinking...", "signature": "sig-1"}}}), json!({"text": "Hello"})]
    );
    assert_eq!(assistant.content, "Hello");
}

//! Ported from tests/Feature/Providers/AzureOpenAi/ReasoningTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use serde_json::json;

use crate::common::agents::AssistantAgent;
use crate::common::openai::reasoning_item;
use crate::helpers::{self, PROVIDER};

#[laravel::test(app = helpers::app)]
async fn prompt_reads_reasoning_items_off_the_response(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "id": "resp_azure_123",
            "status": "completed",
            "model": "o4-mini",
            "output": [
                reasoning_item("rs_1", &["Let me ", "think..."]),
                {"type": "message", "status": "completed", "content": [{"type": "output_text", "text": "Hello"}]},
            ],
            "usage": {"input_tokens": 1, "output_tokens": 1},
        })),
    );

    let response = AssistantAgent.prompt("Hi").provider(PROVIDER).await.unwrap();

    assert_eq!(response.reasoning, "Let me think...");
    assert_eq!(response.text, "Hello");
}

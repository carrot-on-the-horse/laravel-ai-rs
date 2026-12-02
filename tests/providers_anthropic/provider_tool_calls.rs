//! Ported from tests/Feature/Providers/Anthropic/ProviderToolCallsTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use serde_json::{Value, json};

use crate::common::agents::AssistantAgent;
use crate::common::anthropic;

fn message(content: Value) -> client::FakeResponse {
    client::response().json(json!({
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": content,
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }))
}

async fn prompt(content: Value, text: &str) -> laravel_ai_rs::responses::AgentResponse {
    let _http = client::fake().with("api.anthropic.com/*", message(content));
    AssistantAgent.prompt(text).provider("anthropic").await.unwrap()
}

#[laravel::test(app = anthropic::app)]
async fn server_tool_use_and_result_blocks_land_on_the_step_keyed_by_the_tool_use(_app: Application) {
    let response = prompt(
        json!([
            {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "laravel ai"}},
            {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []},
            {"type": "text", "text": "Found it."},
        ]),
        "Search",
    )
    .await;

    let calls = &response.steps[0].provider_tool_calls;
    let pairs: Vec<(&str, &str)> = calls.iter().map(|c| (c.id.as_str(), c.kind.as_str())).collect();
    assert_eq!(pairs, [("srvtoolu_1", "server_tool_use"), ("srvtoolu_1", "web_search_tool_result")]);
    assert_eq!(calls[0].data["input"], json!({"query": "laravel ai"}));
}

#[laravel::test(app = anthropic::app)]
async fn text_before_and_after_a_server_tool_is_separated_by_a_blank_line_while_citation_split_text_stays_joined(_app: Application) {
    let response = prompt(
        json!([
            {"type": "text", "text": "Let me check."},
            {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "laravel ai"}},
            {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []},
            {"type": "text", "text": "The latest stable version is "},
            {"type": "text", "text": "Laravel 13", "citations": [{"type": "web_search_result_location", "url": "https://laravel.com", "title": "Laravel", "cited_text": "Laravel 13"}]},
        ]),
        "Search",
    )
    .await;

    assert_eq!(response.text, "Let me check.\n\nThe latest stable version is Laravel 13");
}

#[laravel::test(app = anthropic::app)]
async fn text_around_a_redacted_thinking_block_is_not_separated(_app: Application) {
    let response = prompt(
        json!([
            {"type": "text", "text": "First"},
            {"type": "redacted_thinking", "data": "encrypted"},
            {"type": "text", "text": "Second"},
        ]),
        "Hello",
    )
    .await;

    assert_eq!(response.text, "FirstSecond");
}

#[laravel::test(app = anthropic::app)]
async fn text_after_a_server_tool_is_not_separated_when_the_model_already_ended_the_line(_app: Application) {
    let response = prompt(
        json!([
            {"type": "text", "text": "Let me check.\n"},
            {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "laravel ai"}},
            {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []},
            {"type": "text", "text": "Done"},
        ]),
        "Search",
    )
    .await;

    assert_eq!(response.text, "Let me check.\nDone");
}

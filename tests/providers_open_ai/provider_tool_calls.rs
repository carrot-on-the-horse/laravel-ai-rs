//! Ported from tests/Feature/Providers/OpenAi/ProviderToolCallsTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use laravel_ai_rs::streaming::StreamEvent;
use serde_json::json;

use crate::common::agents::OpenAiAgent;
use crate::common::openai;

#[laravel::test(app = openai::app)]
async fn provider_tool_output_items_land_on_the_step(_app: Application) {
    let _http = client::fake().with(
        "api.openai.com/*",
        client::response().json(json!({
            "id": "resp_1",
            "status": "completed",
            "model": "gpt-5.4",
            "output": [
                {"type": "web_search_call", "id": "ws_1", "status": "completed", "action": {"type": "search", "query": "laravel ai"}},
                {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "ignored", "arguments": "{}"},
                {"type": "message", "status": "completed", "content": [{"type": "output_text", "text": "Found it."}]},
            ],
            "usage": {"input_tokens": 1, "output_tokens": 1},
        })),
    );

    let response = OpenAiAgent.prompt("Search").await.unwrap();

    let calls = &response.steps[0].provider_tool_calls;
    assert_eq!(calls.len(), 1);
    assert_eq!(
        serde_json::to_value(&calls[0]).unwrap(),
        json!({
            "id": "ws_1",
            "type": "web_search_call",
            "data": {"type": "web_search_call", "id": "ws_1", "status": "completed", "action": {"type": "search", "query": "laravel ai"}},
        })
    );
}

#[laravel::test(app = openai::app)]
async fn streamed_provider_tool_items_land_on_the_step(_app: Application) {
    let _http = client::fake().with(
        "api.openai.com/*",
        openai::sse_response(&[
            openai::response_created(),
            json!({"type": "response.output_item.done", "output_index": 0, "item": {"type": "web_search_call", "id": "ws_1", "status": "completed"}}),
            openai::output_text_delta("Found it."),
            openai::output_text_done("Found it."),
            json!({"type": "response.completed", "response": {
                "id": "resp_1",
                "model": "gpt-5.4",
                "status": "completed",
                "output": [{"type": "web_search_call", "id": "ws_1", "status": "completed"}],
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }}),
        ]),
    );

    let mut response = OpenAiAgent.stream("Search").await.unwrap();
    let events = response.collect_events().await.unwrap();

    let Some(StreamEvent::StreamEnd(end)) = events.iter().find(|e| e.kind() == "stream_end") else {
        panic!("no stream_end event");
    };
    let ids: Vec<&str> = end.steps[0].provider_tool_calls.iter().map(|c| c.id.as_str()).collect();
    assert_eq!(ids, ["ws_1"]);
}

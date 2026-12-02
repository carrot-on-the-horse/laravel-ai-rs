//! Ported from tests/Feature/Providers/OpenAi/ProviderToolCallsTest.php.
//! The streaming case is ported with streaming.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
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

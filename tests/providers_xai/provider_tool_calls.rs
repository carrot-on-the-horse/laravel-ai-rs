//! Ported from tests/Feature/Providers/Xai/ProviderToolCallsTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use serde_json::json;

use crate::common::agents::AssistantAgent;
use crate::helpers;

#[laravel::test(app = helpers::app)]
async fn provider_tool_output_items_land_on_the_step(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "id": "resp_1",
            "status": "completed",
            "model": "grok-4",
            "output": [
                {"type": "code_execution_call", "id": "ce_1", "status": "completed", "code": "print(1)"},
                {"type": "message", "status": "completed", "content": [{"type": "output_text", "text": "1"}]},
            ],
            "usage": {"input_tokens": 1, "output_tokens": 1},
        })),
    );

    let response = AssistantAgent.prompt("Run it").provider("xai").await.unwrap();

    let calls: Vec<(&str, &str)> = response.steps[0].provider_tool_calls.iter().map(|c| (c.id.as_str(), c.kind.as_str())).collect();
    assert_eq!(calls, [("ce_1", "code_execution_call")]);
}

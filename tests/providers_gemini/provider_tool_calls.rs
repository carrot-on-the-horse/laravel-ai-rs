//! Ported from tests/Feature/Providers/Gemini/ProviderToolCallsTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use serde_json::{Value, json};

use crate::common::agents::AssistantAgent;
use crate::common::gemini::{self, completed, model_output};

#[laravel::test(app = gemini::app)]
async fn code_execution_steps_land_on_the_step(_app: Application) {
    let call = json!({"type": "code_execution_call", "id": "ce_1", "content": [{"type": "text", "text": "print(1)"}]});
    let result = json!({"type": "code_execution_result", "id": "ce_1", "content": [{"type": "text", "text": "1"}]});
    let _http = client::fake().with(
        "generativelanguage.googleapis.com/*",
        client::response().json(completed(json!([call, result, model_output("The answer is 1.")]))),
    );

    let response = AssistantAgent.prompt("Run it").provider("gemini").await.unwrap();

    let calls = &response.steps[0].provider_tool_calls;
    let data: Vec<Value> = calls.iter().map(|c| Value::Object(c.data.clone())).collect();
    assert_eq!(data, [call, result]);
    assert_eq!(calls[0].kind, "code_execution");
    assert_eq!(calls[1].kind, "code_execution");
    assert_eq!(response.text, "The answer is 1.");
}

#[laravel::test(app = gemini::app)]
async fn google_search_steps_are_reported_as_provider_tool_calls(_app: Application) {
    let _http = client::fake().with(
        "generativelanguage.googleapis.com/*",
        client::response().json(completed(json!([
            {"type": "google_search_call", "content": [{"type": "text", "text": "euro 2024 winner"}]},
            {"type": "google_search_result", "content": [{"type": "text", "text": "Spain won."}]},
            model_output("Spain won Euro 2024."),
        ]))),
    );

    let response = AssistantAgent.prompt("Who won?").provider("gemini").await.unwrap();

    let kinds: Vec<&str> = response.steps[0].provider_tool_calls.iter().map(|c| c.kind.as_str()).collect();
    assert_eq!(kinds, ["google_search", "google_search"]);
}

//! Ported from tests/Feature/Providers/Anthropic/ProviderOptionsTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use serde_json::json;

use crate::common::agents::{AssistantAgent, ProviderOptionsAgent, ProviderOptionsWithToolsAgent};
use crate::common::anthropic::{self, body, text_response, tool_call_response};

#[laravel::test(app = anthropic::app)]
async fn provider_options_are_included_in_anthropic_request_body(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    ProviderOptionsAgent.prompt("Hi").provider("anthropic").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["thinking"]["type"] == "enabled" && body["thinking"]["budget_tokens"] == 10000
    });
}

#[laravel::test(app = anthropic::app)]
async fn request_body_does_not_contain_provider_options_when_agent_does_not_implement_interface(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    AssistantAgent.prompt("Hi").provider("anthropic").await.unwrap();

    http.assert_sent(|request| body(request).get("thinking").is_none());
}

#[laravel::test(app = anthropic::app)]
async fn provider_options_are_persisted_in_tool_call_follow_up_requests(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence().push(tool_call_response("FixedNumberGenerator")).push(text_response("The number is 72019")),
    );

    let response = ProviderOptionsWithToolsAgent.prompt("Generate a random number").provider("anthropic").await.unwrap();

    assert_eq!(response.text, "The number is 72019");
    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    for request in &sent {
        let thinking = &body(request)["thinking"];
        assert_eq!(thinking["type"], json!("enabled"));
        assert_eq!(thinking["budget_tokens"], json!(10000));
    }
}

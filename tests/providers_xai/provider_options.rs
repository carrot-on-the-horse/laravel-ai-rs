//! Ported from tests/Feature/Providers/Xai/ProviderOptionsTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Promptable, agent};
use serde_json::json;

use crate::common::agents::{ProviderOptionsAgent, ProviderOptionsWithToolsAgent};
use crate::helpers::{self, body};

/// `fakeXaiProviderOptionsToolCallResponse()`.
fn tool_call_response() -> FakeResponse {
    client::response().json(json!({
        "id": "resp_tool_123",
        "object": "response",
        "status": "completed",
        "model": helpers::MODEL,
        "output": [{"type": "function_call", "id": "fc_123", "call_id": "call_123", "name": "FixedNumberGenerator", "arguments": "{}", "status": "completed"}],
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }))
}

/// `fakeXaiProviderOptionsResponse()`.
fn text_response(text: &str) -> FakeResponse {
    client::response().json(json!({
        "id": "resp_123",
        "object": "response",
        "status": "completed",
        "model": helpers::MODEL,
        "output": [{"type": "message", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": text}]}],
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }))
}

#[laravel::test(app = helpers::app)]
async fn provider_options_are_included_in_xai_request_body(_app: Application) {
    let http = client::fake().with("*", text_response("Hello"));

    ProviderOptionsAgent.prompt("Hello").provider("xai").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["frequency_penalty"] == 0.5 && body["presence_penalty"] == 0.3
    });
}

#[laravel::test(app = helpers::app)]
async fn request_body_does_not_contain_provider_options_when_agent_does_not_implement_interface(_app: Application) {
    let http = client::fake().with("*", text_response("Hello"));

    agent().prompt("Hello").provider("xai").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body.get("frequency_penalty").is_none() && body.get("presence_penalty").is_none()
    });
}

#[laravel::test(app = helpers::app)]
async fn provider_options_are_persisted_in_tool_call_follow_up_requests(_app: Application) {
    let http = client::fake().with("*", client::sequence().push(tool_call_response()).push(text_response("The number is 72019")));

    ProviderOptionsWithToolsAgent.prompt("Give me a number").provider("xai").await.unwrap();

    let sent = http.sent();
    assert!(sent.len() >= 2);
    assert_eq!(body(&sent[1])["frequency_penalty"], 0.5);
}

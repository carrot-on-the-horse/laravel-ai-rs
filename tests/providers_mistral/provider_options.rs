//! Ported from tests/Feature/Providers/Mistral/ProviderOptionsTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Promptable, agent};

use crate::common::agents::{ProviderOptionsAgent, ProviderOptionsWithToolsAgent};
use crate::{app, body, default_tool_call_response, text_response};

#[laravel::test(app = app)]
async fn provider_options_are_included_in_mistral_request_body(_app: Application) {
    let http = client::fake().with("*", text_response("Hello"));

    ProviderOptionsAgent.prompt("Hello").provider("mistral").await.unwrap();

    let data = body(&http.sent()[0]);
    assert_eq!(data["frequency_penalty"], 0.5);
    assert_eq!(data["presence_penalty"], 0.3);
}

#[laravel::test(app = app)]
async fn request_body_does_not_contain_provider_options_when_agent_does_not_implement_interface(_app: Application) {
    let http = client::fake().with("*", text_response("Hello"));

    agent().prompt("Hello").provider("mistral").await.unwrap();

    let data = body(&http.sent()[0]);
    assert!(data.get("frequency_penalty").is_none());
    assert!(data.get("presence_penalty").is_none());
}

#[laravel::test(app = app)]
async fn provider_options_are_persisted_in_tool_call_follow_up_requests(_app: Application) {
    let http =
        client::fake().with("*", client::sequence().push(default_tool_call_response()).push(text_response("The number is 72019")));

    ProviderOptionsWithToolsAgent.prompt("Give me a number").provider("mistral").await.unwrap();

    let sent = http.sent();
    assert!(sent.len() >= 2);
    assert_eq!(body(&sent[1])["frequency_penalty"], 0.5);
}

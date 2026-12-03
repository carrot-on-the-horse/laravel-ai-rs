//! Ported from tests/Feature/Providers/Cohere/ProviderOptionsTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Promptable, agent};

use crate::common::agents::{ProviderOptionsAgent, ProviderOptionsWithToolsAgent};
use crate::{default_tool_call_response, request_body, text, text_app as app};

#[laravel::test(app = app)]
async fn provider_options_are_included_in_cohere_request_body(_app: Application) {
    let http = client::fake().with("*", text("Hello"));

    ProviderOptionsAgent.prompt("Hello").provider("cohere").await.unwrap();

    let data = request_body(&http.sent()[0]);
    assert_eq!(data["k"], 40);
    assert_eq!(data["safety_mode"], "CONTEXTUAL");
}

#[laravel::test(app = app)]
async fn request_body_does_not_contain_provider_options_when_agent_does_not_implement_interface(_app: Application) {
    let http = client::fake().with("*", text("Hello"));

    agent().prompt("Hello").provider("cohere").await.unwrap();

    let data = request_body(&http.sent()[0]);
    assert!(data.get("k").is_none());
    assert!(data.get("safety_mode").is_none());
}

#[laravel::test(app = app)]
async fn provider_options_are_persisted_in_tool_call_follow_up_requests(_app: Application) {
    let http = client::fake().with("*", client::sequence().push(default_tool_call_response()).push(text("The number is 72019")));

    ProviderOptionsWithToolsAgent.prompt("Give me a number").provider("cohere").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    assert_eq!(request_body(&sent[1])["k"], 40);
}

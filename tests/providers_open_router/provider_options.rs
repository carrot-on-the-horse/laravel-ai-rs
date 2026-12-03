//! Ported from tests/Feature/Providers/OpenRouter/ProviderOptionsTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Agent, Lab, Promptable, agent};
use serde_json::{Map, Value, json};

use crate::common::agents::{ProviderOptionsAgent, ProviderOptionsWithToolsAgent};
use crate::helpers::{self, body, fake_response, fake_tool_call_response};

#[laravel::test(app = helpers::app)]
async fn provider_options_are_included_in_openrouter_request_body(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    ProviderOptionsAgent.prompt("Hello").provider("openrouter").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["frequency_penalty"] == 0.5 && body["presence_penalty"] == 0.3
    });
}

#[laravel::test(app = helpers::app)]
async fn request_body_does_not_contain_provider_options_when_agent_does_not_implement_interface(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    agent().prompt("Hello").provider("openrouter").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body.get("frequency_penalty").is_none() && body.get("presence_penalty").is_none()
    });
}

/// The anonymous agent of the PHP test, matching the provider against `Lab::OpenRouter`.
struct DocsIdiomAgent;

impl Agent for DocsIdiomAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn provider_options(&self, provider: &str) -> Option<Map<String, Value>> {
        if provider == Lab::OpenRouter.as_str() { json!({"reasoning": {"effort": "medium"}}).as_object().cloned() } else { Some(Map::new()) }
    }
}

#[laravel::test(app = helpers::app)]
async fn agents_using_the_docs_idiom_no_lab_tryfrom_workaround_have_provider_options_reach_the_openrouter_body(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    DocsIdiomAgent.prompt("Hello").provider("openrouter").await.unwrap();

    http.assert_sent(|request| body(request)["reasoning"]["effort"] == "medium");
}

#[laravel::test(app = helpers::app)]
async fn provider_options_are_persisted_in_tool_call_follow_up_requests(_app: Application) {
    let http = client::fake().with("*", client::sequence().push(fake_tool_call_response()).push(fake_response("The number is 72019")));

    ProviderOptionsWithToolsAgent.prompt("Give me a number").provider("openrouter").await.unwrap();

    let sent = http.sent();
    assert!(sent.len() >= 2);
    assert_eq!(body(&sent[1])["frequency_penalty"], 0.5);
}

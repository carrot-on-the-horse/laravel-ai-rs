//! Ported from tests/Feature/Providers/OpenAi/ProviderOptionsTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Promptable, agent};
use serde_json::json;

use crate::common::agents::{ProviderOptionsAgent, ProviderOptionsWithToolsAgent, StructuredWithThinkingAgent};
use crate::common::openai::{self, body, fake_response, fake_tool_call_response};

#[laravel::test(app = openai::app)]
async fn provider_options_are_included_in_openai_request_body(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    ProviderOptionsAgent.prompt("Hello").provider("openai").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["reasoning"]["effort"] == "high" && body["frequency_penalty"] == json!(0.5) && body["presence_penalty"] == json!(0.3)
    });
}

#[laravel::test(app = openai::app)]
async fn request_body_does_not_contain_provider_options_when_agent_does_not_implement_interface(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    agent().prompt("Hello").provider("openai").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body.get("reasoning").is_none() && body.get("frequency_penalty").is_none() && body.get("presence_penalty").is_none()
    });
}

#[laravel::test(app = openai::app)]
async fn provider_options_are_persisted_in_tool_call_follow_up_requests(_app: Application) {
    let http = client::fake().with("*", client::sequence().push(fake_tool_call_response()).push(fake_response("The number is 72019")));

    ProviderOptionsWithToolsAgent.prompt("Give me a number").provider("openai").await.unwrap();

    let sent = http.sent();
    assert!(sent.len() >= 2);
    let follow_up = body(&sent[1]);
    assert_eq!(follow_up["reasoning"]["effort"], "high");
    assert_eq!(follow_up["frequency_penalty"], json!(0.5));
    assert!(follow_up.get("previous_response_id").is_some());
}

#[laravel::test(app = openai::app)]
async fn structured_output_keeps_its_format_when_provider_options_set_text(_app: Application) {
    let http = client::fake().with("*", fake_response(r#"{"name":"Taylor","age":30}"#));

    StructuredWithThinkingAgent.prompt("Tell me about Taylor").provider("openai").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["text"]["format"]["type"] == "json_schema" && body["text"]["verbosity"] == "low" && body["reasoning"]["effort"] == "low"
    });
}

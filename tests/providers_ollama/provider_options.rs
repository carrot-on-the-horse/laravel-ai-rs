//! Ported from tests/Feature/Providers/Ollama/ProviderOptionsTest.php.

use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Agent, Promptable, agent};

use crate::common::agents::{ProviderOptionsAgent, ProviderOptionsWithToolsAgent};
use crate::{OllamaStructuredProviderOptionsAgent, OllamaTopLevelOptionsAgent, app, body, default_tool_call_response, structured_response, text_response};

async fn sent_for(agent: impl Agent, prompt: &str, response: FakeResponse) -> Request {
    let http = client::fake().with("*", response);
    agent.prompt(prompt).provider("ollama").await.unwrap();
    http.sent().remove(0)
}

#[laravel::test(app = app)]
async fn provider_options_are_included_in_ollama_options_object(_app: Application) {
    let data = body(&sent_for(ProviderOptionsAgent, "Hello", text_response("Hello")).await);

    assert!(data.get("options").is_some());
}

#[laravel::test(app = app)]
async fn request_body_does_not_contain_provider_options_when_agent_does_not_implement_interface(_app: Application) {
    let http = client::fake().with("*", text_response("Hello"));

    agent().prompt("Hello").provider("ollama").await.unwrap();

    assert!(body(&http.sent()[0]).get("options").is_none());
}

#[laravel::test(app = app)]
async fn provider_options_are_persisted_in_tool_call_follow_up_requests(_app: Application) {
    let http = client::fake().with("*", client::sequence().push(default_tool_call_response()).push(text_response("The number is 72019")));

    ProviderOptionsWithToolsAgent.prompt("Give me a number").provider("ollama").await.unwrap();

    let sent = http.sent();
    assert!(sent.len() >= 2);
    assert!(body(&sent[1]).get("options").is_some());
}

#[laravel::test(app = app)]
async fn top_level_provider_options_are_placed_at_the_body_root_not_inside_options(_app: Application) {
    let data = body(&sent_for(OllamaTopLevelOptionsAgent, "Hello", text_response("Hello")).await);

    assert_eq!(data["format"], "json");
    assert_eq!(data["keep_alive"], "10m");
    assert_eq!(data["logprobs"], true);
    for key in ["format", "keep_alive", "logprobs"] {
        assert!(data["options"].get(key).is_none(), "{key}");
    }
}

#[laravel::test(app = app)]
async fn model_parameters_from_provider_options_remain_inside_the_options_object(_app: Application) {
    let data = body(&sent_for(OllamaTopLevelOptionsAgent, "Hello", text_response("Hello")).await);

    assert_eq!(data["options"]["num_ctx"], 8192);
    assert!(data.get("num_ctx").is_none());
}

#[laravel::test(app = app)]
async fn structured_output_schema_is_not_overwritten_by_a_provider_options_format(_app: Application) {
    let data =
        body(&sent_for(OllamaStructuredProviderOptionsAgent, "What is the symbol for Gold?", structured_response(r#"{"symbol": "Au"}"#)).await);

    assert!(data["format"].is_object());
}

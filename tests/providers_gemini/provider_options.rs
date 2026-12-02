//! Ported from tests/Feature/Providers/Gemini/ProviderOptionsTest.php.

use std::sync::Arc;

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Agent, Lab, Promptable, Tool, ToolChoice};
use serde_json::{Map, Value, json};

use crate::common::agents::{AssistantAgent, ProviderOptionsAgent, ProviderOptionsWithToolsAgent};
use crate::common::gemini::{self, body, text_response, tool_call_response};
use crate::common::tools::RandomNumberGenerator;

const HOST: &str = "generativelanguage.googleapis.com/*";

/// `geminiOptionsAgent()`.
struct OptionsAgent(Value);

impl Agent for OptionsAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn provider_options(&self, provider: &str) -> Option<Map<String, Value>> {
        if Lab::try_from_str(provider) == Some(Lab::Gemini) { self.0.as_object().cloned() } else { Some(Map::new()) }
    }
}

/// Prompts the options agent and returns the sent body.
async fn sent_with(options: Value) -> Value {
    let http = client::fake().with(HOST, text_response("Hello"));
    OptionsAgent(options).prompt("Hi").provider("gemini").await.unwrap();
    body(&http.sent()[0])
}

#[laravel::test(app = gemini::app)]
async fn provider_options_are_included_in_the_generation_config(_app: Application) {
    let http = client::fake().with(HOST, text_response("Hello"));

    ProviderOptionsAgent.prompt("Hi").provider("gemini").await.unwrap();

    assert_eq!(body(&http.sent()[0])["generation_config"]["thinking_level"], "high");
}

#[laravel::test(app = gemini::app)]
async fn request_body_does_not_contain_provider_options_when_agent_does_not_implement_interface(_app: Application) {
    let http = client::fake().with(HOST, text_response("Hello"));

    AssistantAgent.prompt("Hi").provider("gemini").await.unwrap();

    assert!(body(&http.sent()[0]).pointer("/generation_config/thinking_level").is_none());
}

#[laravel::test(app = gemini::app)]
async fn provider_options_are_persisted_in_tool_call_follow_up_requests(_app: Application) {
    let http =
        client::fake().with(HOST, client::sequence().push(tool_call_response("FixedNumberGenerator", None)).push(text_response("The number is 72019")));

    let response = ProviderOptionsWithToolsAgent.prompt("Generate a random number").provider("gemini").await.unwrap();

    assert_eq!(response.text, "The number is 72019");
    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    assert_eq!(body(&sent[0])["generation_config"]["thinking_level"], "high");
    assert_eq!(body(&sent[1])["generation_config"]["thinking_level"], "high");
}

#[laravel::test(app = gemini::app)]
async fn nested_generation_config_inside_provider_options_is_flattened_into_the_top_level_generation_config(_app: Application) {
    let data = sent_with(json!({"generation_config": {"temperature": 0.5, "top_p": 0.9}})).await;

    assert_eq!(data["generation_config"]["temperature"], 0.5);
    assert_eq!(data["generation_config"]["top_p"], 0.9);
    assert!(data["generation_config"].get("generation_config").is_none());
}

#[laravel::test(app = gemini::app)]
async fn safety_settings_are_placed_at_the_top_level_of_the_request_body(_app: Application) {
    let data = sent_with(json!({"safety_settings": [{"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"}]})).await;

    assert_eq!(data["safety_settings"][0]["threshold"], "BLOCK_NONE");
    assert!(data.pointer("/generation_config/safety_settings").is_none());
}

#[laravel::test(app = gemini::app)]
async fn safety_settings_nested_inside_a_generation_config_option_are_hoisted_to_the_request_root(_app: Application) {
    let data = sent_with(json!({"generation_config": {
        "temperature": 0.2,
        "safety_settings": [{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_ONLY_HIGH"}],
    }}))
    .await;

    assert_eq!(data["safety_settings"][0]["threshold"], "BLOCK_ONLY_HIGH");
    assert_eq!(data["generation_config"]["temperature"], 0.2);
    assert!(data["generation_config"].get("safety_settings").is_none());
}

#[laravel::test(app = gemini::app)]
async fn every_top_level_request_field_is_reachable_through_provider_options(_app: Application) {
    let data = sent_with(json!({
        "service_tier": "flex",
        "store": true,
        "labels": {"team": "search"},
        "generation_config": {"seed": 7},
    }))
    .await;

    assert_eq!(data["service_tier"], "flex");
    assert_eq!(data["store"], true);
    assert_eq!(data["labels"], json!({"team": "search"}));
    assert_eq!(data["generation_config"]["seed"], 7);
    assert!(data["generation_config"].get("service_tier").is_none());
}

#[laravel::test(app = gemini::app)]
async fn top_level_fields_spelled_in_camel_case_are_still_hoisted(_app: Application) {
    let data = sent_with(json!({
        "safetySettings": [{"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"}],
        "serviceTier": "priority",
        "previousInteractionId": "int_abc",
    }))
    .await;

    assert_eq!(data["service_tier"], "priority");
    assert_eq!(data["previous_interaction_id"], "int_abc");
    assert!(data.get("generation_config").is_none());
    assert_eq!(data["safety_settings"][0]["threshold"], "BLOCK_NONE");
}

#[laravel::test(app = gemini::app)]
async fn user_metadata_is_placed_at_the_top_level_of_the_request_body(_app: Application) {
    let data = sent_with(json!({"user_metadata": {"tenant": "acme"}})).await;

    assert_eq!(data["user_metadata"], json!({"tenant": "acme"}));
    assert!(data.get("generation_config").is_none());
}

#[laravel::test(app = gemini::app)]
async fn a_generation_config_spelled_in_camel_case_is_flattened_too(_app: Application) {
    let data = sent_with(json!({"generationConfig": {"thinking_level": "high"}})).await;

    assert_eq!(data["generation_config"], json!({"thinking_level": "high"}));
    assert!(data.get("generationConfig").is_none());
}

#[laravel::test(app = gemini::app)]
async fn a_store_option_overrides_the_stateless_default(_app: Application) {
    let data = sent_with(json!({"store": true})).await;

    assert_eq!(data["store"], true);
}

struct RequiredToolChoiceAgent;

impl Agent for RequiredToolChoiceAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(RandomNumberGenerator::default())]
    }

    fn tool_choice(&self) -> Option<ToolChoice> {
        Some(ToolChoice::required())
    }

    fn provider_options(&self, _provider: &str) -> Option<Map<String, Value>> {
        json!({"generation_config": {"tool_choice": "none"}}).as_object().cloned()
    }
}

#[laravel::test(app = gemini::app)]
async fn a_tool_choice_option_replaces_the_value_built_from_the_agent_tool_choice(_app: Application) {
    let http = client::fake().with(HOST, text_response("Hello"));

    RequiredToolChoiceAgent.prompt("Hi").provider("gemini").await.unwrap();

    assert_eq!(body(&http.sent()[0])["generation_config"]["tool_choice"], "none");
}

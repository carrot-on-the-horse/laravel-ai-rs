//! Ported from tests/Feature/AgentProviderOptionsTest.php.
//!
//! PHP's `Lab|string` argument to `providerOptions()` is the driver name here.

mod common;

use std::sync::Arc;

use common::agents::{AssistantAgent, ProviderOptionsAgent};
use laravel::testing::prelude::*;
use laravel_ai_rs::gateway::TextGenerationOptions;
use laravel_ai_rs::prompt::AgentPrompt;
use laravel_ai_rs::{Lab, Promptable};
use serde_json::{Map, Value, json};

fn object(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap()
}

fn openai_options() -> Map<String, Value> {
    object(json!({"reasoning": {"effort": "high"}, "frequency_penalty": 0.5, "presence_penalty": 0.3}))
}

#[test]
fn text_generation_options_can_extract_provider_options_for_openai() {
    let options = TextGenerationOptions::for_agent(Arc::new(ProviderOptionsAgent));

    assert_eq!(options.provider_options(Lab::OpenAI.as_str()), Some(openai_options()));
}

#[test]
fn text_generation_options_can_extract_provider_options_for_anthropic() {
    let options = TextGenerationOptions::for_agent(Arc::new(ProviderOptionsAgent));

    assert_eq!(options.provider_options(Lab::Anthropic.as_str()), Some(object(json!({"thinking": {"type": "enabled", "budget_tokens": 10000}}))));
}

#[test]
fn text_generation_options_accept_string_provider() {
    let options = TextGenerationOptions::for_agent(Arc::new(ProviderOptionsAgent));

    assert_eq!(options.provider_options("openai"), Some(openai_options()));
}

#[test]
fn text_generation_options_return_empty_array_for_unknown_provider() {
    let options = TextGenerationOptions::for_agent(Arc::new(ProviderOptionsAgent));

    assert!(options.provider_options(Lab::Jina.as_str()).unwrap_or_default().is_empty());
}

#[test]
fn text_generation_options_have_null_provider_options_when_agent_does_not_implement_interface() {
    let options = TextGenerationOptions::for_agent(Arc::new(AssistantAgent));

    assert_eq!(options.provider_options(Lab::OpenAI.as_str()), None);
}

#[laravel::test(app = common::create)]
async fn provider_options_are_passed_through_when_prompting(_app: Application) {
    let fake = ProviderOptionsAgent::fake(());

    ProviderOptionsAgent.prompt("Hello").await.unwrap();

    fake.assert_prompted(|prompt: &AgentPrompt| {
        TextGenerationOptions::for_agent(prompt.agent.clone()).provider_options(Lab::OpenAI.as_str()) == Some(openai_options())
    });
}

#[laravel::test(app = common::create)]
async fn provider_options_default_to_null_when_not_provided(_app: Application) {
    let fake = AssistantAgent::fake(());

    AssistantAgent.prompt("Hello").await.unwrap();

    fake.assert_prompted(|prompt: &AgentPrompt| TextGenerationOptions::for_agent(prompt.agent.clone()).provider_options(Lab::OpenAI.as_str()).is_none());
}

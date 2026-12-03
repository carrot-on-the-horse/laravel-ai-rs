//! Ported from tests/Feature/AgentAttributeTest.php.
//!
//! PHP reads `#[MaxSteps]`, `#[MaxTokens]`, `#[Temperature]` and `#[TopP]` attributes, or public
//! methods of the same names that take priority. Rust has one mechanism, the `Agent` trait
//! methods, which the attribute fixtures implement.
//!
//! Skipped, since there is no second mechanism for a method to win over or fall back to:
//! "agent methods take priority over attributes", "null return from agent method falls back to
//! attributes" and "non-public or parameterized option methods are ignored".

mod common;

use std::sync::Arc;

use common::agents::{AssistantAgent, AttributeAgent};
use laravel::testing::prelude::*;
use laravel_ai_rs::gateway::TextGenerationOptions;
use laravel_ai_rs::prompt::AgentPrompt;
use laravel_ai_rs::{Agent, Lab, Promptable};

/// PHP's `MethodOptionsAgent`: options from methods.
struct MethodOptionsAgent;

impl Agent for MethodOptionsAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn max_steps(&self) -> Option<u32> {
        Some(3)
    }

    fn max_tokens(&self) -> Option<u32> {
        Some(2048)
    }

    fn temperature(&self) -> Option<f64> {
        Some(0.5)
    }
}

#[test]
fn text_generation_options_can_be_created_from_agent_attributes() {
    let options = TextGenerationOptions::for_agent(Arc::new(AttributeAgent));

    assert_eq!(options.max_steps, Some(10));
    assert_eq!(options.max_tokens, Some(4096));
    assert_eq!(options.temperature, Some(0.7));
    assert_eq!(options.top_p, Some(0.8));
}

#[test]
fn text_generation_options_are_null_when_agent_has_no_attributes() {
    let options = TextGenerationOptions::for_agent(Arc::new(AssistantAgent));

    assert_eq!(options.max_steps, None);
    assert_eq!(options.max_tokens, None);
    assert_eq!(options.temperature, None);
    assert_eq!(options.top_p, None);
}

#[test]
fn text_generation_options_can_be_resolved_from_agent_methods() {
    let options = TextGenerationOptions::for_agent(Arc::new(MethodOptionsAgent));

    assert_eq!(options.max_steps, Some(3));
    assert_eq!(options.max_tokens, Some(2048));
    assert_eq!(options.temperature, Some(0.5));
}

#[laravel::test(app = common::create)]
async fn provider_attribute_is_used_when_prompting(_app: Application) {
    let fake = AttributeAgent::fake(());

    AttributeAgent.prompt("Hello").await.unwrap();

    fake.assert_prompted(|prompt: &AgentPrompt| prompt.provider.name() == Lab::Anthropic.as_str());
}

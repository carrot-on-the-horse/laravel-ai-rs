//! Ported from tests/Unit/Gateway/TextGenerationOptionsTest.php.
//!
//! `Agent::provider_options()` receives the driver name; PHP's `Lab|string` argument is the
//! name here, which an agent turns into a `Lab` with `Lab::try_from_str()` to match on it.

use std::sync::Arc;

use laravel_ai_rs::Agent;
use laravel_ai_rs::gateway::TextGenerationOptions;
use laravel_ai_rs::lab::Lab;
use serde_json::{Map, Value, json};

fn object(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap()
}

struct ProviderOptionsAgent;

impl Agent for ProviderOptionsAgent {
    fn instructions(&self) -> String {
        "test".into()
    }

    fn provider_options(&self, provider: &str) -> Option<Map<String, Value>> {
        Some(match Lab::try_from_str(provider) {
            Some(Lab::OpenRouter) => object(json!({"reasoning": {"effort": "medium"}})),
            Some(Lab::Anthropic) => object(json!({"thinking": {"type": "enabled"}})),
            _ => Map::new(),
        })
    }
}

struct EchoProviderAgent;

impl Agent for EchoProviderAgent {
    fn instructions(&self) -> String {
        "test".into()
    }

    fn provider_options(&self, provider: &str) -> Option<Map<String, Value>> {
        Some(object(json!({"received": provider})))
    }
}

struct NoProviderOptionsAgent;

impl Agent for NoProviderOptionsAgent {
    fn instructions(&self) -> String {
        "test".into()
    }
}

#[test]
fn it_normalizes_a_string_driver_name_to_a_lab_enum_so_the_documented_match_idiom_works() {
    let options = TextGenerationOptions::for_agent(Arc::new(ProviderOptionsAgent));

    assert_eq!(options.provider_options("openrouter"), Some(object(json!({"reasoning": {"effort": "medium"}}))));
}

#[test]
fn it_accepts_a_lab_enum_directly_without_re_normalizing() {
    let options = TextGenerationOptions::for_agent(Arc::new(ProviderOptionsAgent));

    assert_eq!(options.provider_options(Lab::Anthropic.as_str()), Some(object(json!({"thinking": {"type": "enabled"}}))));
}

#[test]
fn it_passes_the_raw_string_through_when_it_does_not_match_any_lab_case() {
    let options = TextGenerationOptions::for_agent(Arc::new(EchoProviderAgent));

    assert_eq!(options.provider_options("unknown-driver"), Some(object(json!({"received": "unknown-driver"}))));
}

#[test]
fn it_returns_null_when_the_agent_does_not_implement_hasprovideroptions() {
    let options = TextGenerationOptions::for_agent(Arc::new(NoProviderOptionsAgent));

    assert_eq!(options.provider_options("openai"), None);
}

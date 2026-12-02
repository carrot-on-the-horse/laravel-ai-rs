//! Ports of tests/Fixtures/Agents. PHP attributes become trait method overrides.

use std::sync::Arc;

use laravel_ai_rs::agent::ProviderSelection;
use laravel_ai_rs::{Agent, Tool, ToolChoice};

use super::tools::{NamedTool, RandomNumberGenerator};

#[derive(Default)]
pub struct AssistantAgent;

impl Agent for AssistantAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that responds extremely concisely to all queries.".into()
    }
}

/// `#[ToolChoice(ToolChoice::required)]`
pub struct AttributeToolChoiceAgent;

impl Agent for AttributeToolChoiceAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(RandomNumberGenerator::default())]
    }

    fn tool_choice(&self) -> Option<ToolChoice> {
        Some(ToolChoice::required())
    }
}

#[derive(Default)]
pub struct ToolChoiceAgent {
    pub choice: Option<ToolChoice>,
}

impl ToolChoiceAgent {
    pub fn new(choice: ToolChoice) -> Self {
        Self { choice: Some(choice) }
    }
}

impl Agent for ToolChoiceAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn tool_choice(&self) -> Option<ToolChoice> {
        self.choice.clone()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(RandomNumberGenerator::default()), Arc::new(NamedTool::new("custom_named_tool"))]
    }
}

/// `#[MaxSteps(10)] #[MaxTokens(4096)] #[Temperature(0.7)] #[TopP(0.8)] #[Provider('anthropic')]`
pub struct AttributeAgent;

impl Agent for AttributeAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn max_steps(&self) -> Option<u32> {
        Some(10)
    }

    fn max_tokens(&self) -> Option<u32> {
        Some(4096)
    }

    fn temperature(&self) -> Option<f64> {
        Some(0.7)
    }

    fn top_p(&self) -> Option<f64> {
        Some(0.8)
    }

    fn provider(&self) -> Option<ProviderSelection> {
        Some("anthropic".into())
    }
}

/// `#[Strict]`
pub struct StructuredAgent;

impl Agent for StructuredAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that uses structured output and knows about periodic table element symbols.".into()
    }

    fn schema(&self) -> Option<Vec<(String, laravel_ai_rs::json_schema::Type)>> {
        Some(vec![("symbol".into(), laravel_ai_rs::json_schema::JsonSchema::string().required())])
    }

    fn strict(&self) -> bool {
        true
    }
}

pub struct EmptySchemaStructuredAgent;

impl Agent for EmptySchemaStructuredAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn schema(&self) -> Option<Vec<(String, laravel_ai_rs::json_schema::Type)>> {
        Some(vec![])
    }
}

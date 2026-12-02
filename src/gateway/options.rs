use std::sync::Arc;

use serde_json::{Map, Value};

use crate::agent::{Agent, CacheControl};
use crate::tool_choice::ToolChoice;

/// Per-request generation settings (PHP's `Laravel\Ai\Gateway\TextGenerationOptions`).
#[derive(Clone, Default)]
pub struct TextGenerationOptions {
    pub max_steps: Option<u32>,
    pub max_tokens: Option<u32>,
    pub temperature: Option<f64>,
    pub agent: Option<Arc<dyn Agent>>,
    pub top_p: Option<f64>,
    pub tool_choice: Option<ToolChoice>,
    pub cache_instructions: Option<CacheControl>,
    pub cache_tool_definitions: Option<CacheControl>,
    pub provider_options: Option<Map<String, Value>>,
}

impl std::fmt::Debug for TextGenerationOptions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextGenerationOptions")
            .field("max_steps", &self.max_steps)
            .field("max_tokens", &self.max_tokens)
            .field("temperature", &self.temperature)
            .field("agent", &self.agent.as_ref().map(|a| a.name()))
            .field("top_p", &self.top_p)
            .field("tool_choice", &self.tool_choice)
            .field("provider_options", &self.provider_options)
            .finish()
    }
}

impl PartialEq for TextGenerationOptions {
    fn eq(&self, other: &Self) -> bool {
        let same_agent = match (&self.agent, &other.agent) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        same_agent
            && self.max_steps == other.max_steps
            && self.max_tokens == other.max_tokens
            && self.temperature == other.temperature
            && self.top_p == other.top_p
            && self.tool_choice == other.tool_choice
            && self.cache_instructions == other.cache_instructions
            && self.cache_tool_definitions == other.cache_tool_definitions
            && self.provider_options == other.provider_options
    }
}

impl TextGenerationOptions {
    pub fn for_agent(agent: Arc<dyn Agent>) -> Self {
        Self {
            max_steps: agent.max_steps(),
            max_tokens: agent.max_tokens(),
            temperature: agent.temperature(),
            top_p: agent.top_p(),
            tool_choice: agent.tool_choice(),
            cache_instructions: agent.cache_instructions(),
            cache_tool_definitions: agent.cache_tool_definitions(),
            provider_options: None,
            agent: Some(agent),
        }
    }

    /// The agent's options for `provider`, overridden by per-request options.
    pub fn provider_options(&self, provider: &str) -> Option<Map<String, Value>> {
        let agent_options = self.agent.as_ref().and_then(|a| a.provider_options(provider));
        let Some(overrides) = &self.provider_options else {
            return agent_options;
        };
        let mut merged = agent_options.unwrap_or_default();
        for (k, v) in overrides {
            merged.insert(k.clone(), v.clone());
        }
        Some(merged)
    }

    pub fn with_tool_choice(&self, tool_choice: Option<ToolChoice>) -> Self {
        Self { tool_choice, ..self.clone() }
    }

    pub fn with_max_tokens(&self, max_tokens: Option<u32>) -> Self {
        Self { max_tokens, ..self.clone() }
    }

    pub fn with_provider_options(&self, provider_options: Option<Map<String, Value>>) -> Self {
        Self { provider_options, ..self.clone() }
    }

    /// A forced tool choice applies to the first step only, so the loop can finish.
    pub fn for_step(&self, step_number: usize) -> Self {
        match &self.tool_choice {
            Some(choice) if step_number > 0 && choice.is_forced() => self.with_tool_choice(None),
            _ => self.clone(),
        }
    }
}

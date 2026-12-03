//! A prompt sent to an agent (PHP's `Laravel\Ai\Prompts\AgentPrompt`).

use std::sync::Arc;

use crate::agent::Agent;
use crate::files::Attachment;
use crate::providers::Provider;

#[derive(Clone)]
pub struct AgentPrompt {
    pub agent: Arc<dyn Agent>,
    pub prompt: String,
    pub attachments: Vec<Attachment>,
    pub provider: Arc<Provider>,
    pub model: String,
    pub timeout: u64,
    pub invocation_id: String,
    /// The run that prompted this agent from one of its tools (PHP's `parentInvocationId`).
    pub parent_invocation_id: Option<String>,
    /// The tool call this agent was prompted from (PHP's `parentToolInvocationId`).
    pub parent_tool_invocation_id: Option<String>,
}

impl std::fmt::Debug for AgentPrompt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentPrompt")
            .field("agent", &self.agent.name())
            .field("prompt", &self.prompt)
            .field("provider", &self.provider.name())
            .field("model", &self.model)
            .finish()
    }
}

impl AgentPrompt {
    /// A copy of the prompt with different text (PHP's `$prompt->revise()`).
    pub fn revise(&self, prompt: impl Into<String>) -> Self {
        Self { prompt: prompt.into(), ..self.clone() }
    }

    /// PHP's `$prompt->contains($text)`.
    pub fn contains(&self, text: &str) -> bool {
        self.prompt.contains(text)
    }
}

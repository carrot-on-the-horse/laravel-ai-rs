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
    /// The approval decisions this prompt resumes a paused turn with.
    pub approval_decisions: Option<crate::approvals::Decisions>,
    /// The ad-hoc history sent ahead of the prompt (PHP's `withMessages()`), if any.
    pub messages: Option<Vec<crate::messages::Message>>,
    /// The tools for this run, or `None` for the tools the agent declares.
    pub tools: Option<Vec<Arc<dyn crate::tool::Tool>>>,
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
    /// A copy of the prompt with different text (PHP's `$prompt->revise()`). A resume carries no
    /// prompt text, so it stays as it is.
    pub fn revise(&self, prompt: impl Into<String>) -> Self {
        if self.has_approval_decisions() {
            return self.clone();
        }
        Self { prompt: prompt.into(), ..self.clone() }
    }

    /// PHP's `$prompt->prepend()`: the text, a blank line, then the prompt.
    pub fn prepend(&self, prompt: &str) -> Self {
        self.revise(format!("{prompt}\n\n{}", self.prompt))
    }

    /// PHP's `$prompt->append()`: the prompt, a blank line, then the text.
    pub fn append(&self, prompt: &str) -> Self {
        self.revise(format!("{}\n\n{prompt}", self.prompt))
    }

    /// PHP's `$prompt->contains($text)`.
    /// A copy of the prompt with these tools for its run. A resume keeps its tools, which must
    /// match the ones its paused turn was validated against.
    pub fn with_tools(&self, tools: impl IntoIterator<Item = Arc<dyn crate::tool::Tool>>) -> Self {
        if self.has_approval_decisions() {
            return self.clone();
        }
        Self { tools: Some(tools.into_iter().collect()), ..self.clone() }
    }

    /// The tools the run uses: the prompt's own, else the agent's.
    pub fn tools(&self) -> Vec<Arc<dyn crate::tool::Tool>> {
        self.tools.clone().unwrap_or_else(|| crate::agent::declared_tools(&*self.agent))
    }

    pub fn has_approval_decisions(&self) -> bool {
        self.approval_decisions.is_some()
    }

    pub fn contains(&self, text: &str) -> bool {
        self.prompt.contains(text)
    }
}

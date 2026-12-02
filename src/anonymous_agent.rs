//! PHP's `AnonymousAgent`, `StructuredAnonymousAgent` and the `agent()` helper.

use std::sync::Arc;

use crate::agent::Agent;
use crate::json_schema::Type;
use crate::messages::Message;
use crate::tool::Tool;

/// An ad-hoc agent built from values rather than a type of its own.
#[derive(Clone, Default)]
pub struct AnonymousAgent {
    pub instructions: String,
    pub messages: Vec<Message>,
    pub tools: Vec<Arc<dyn Tool>>,
    pub schema: Option<Vec<(String, Type)>>,
}

/// PHP's `Laravel\Ai\agent()`: an ad-hoc agent, configured with the builder methods.
pub fn agent() -> AnonymousAgent {
    AnonymousAgent::default()
}

impl AnonymousAgent {
    pub fn new(instructions: impl Into<String>, messages: Vec<Message>, tools: Vec<Arc<dyn Tool>>) -> Self {
        Self { instructions: instructions.into(), messages, tools, schema: None }
    }

    pub fn with_instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions = instructions.into();
        self
    }

    pub fn with_messages(mut self, messages: impl IntoIterator<Item = Message>) -> Self {
        self.messages = messages.into_iter().collect();
        self
    }

    pub fn with_tools(mut self, tools: impl IntoIterator<Item = Arc<dyn Tool>>) -> Self {
        self.tools = tools.into_iter().collect();
        self
    }

    /// Make this a structured agent (PHP's `StructuredAnonymousAgent`).
    pub fn with_schema<K: Into<String>>(mut self, properties: impl IntoIterator<Item = (K, Type)>) -> Self {
        self.schema = Some(properties.into_iter().map(|(k, t)| (k.into(), t)).collect());
        self
    }
}

impl Agent for AnonymousAgent {
    fn instructions(&self) -> String {
        self.instructions.clone()
    }

    fn messages(&self) -> Vec<Message> {
        self.messages.clone()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        self.tools.clone()
    }

    fn schema(&self) -> Option<Vec<(String, Type)>> {
        self.schema.clone()
    }
}

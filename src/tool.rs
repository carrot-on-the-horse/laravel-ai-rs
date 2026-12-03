//! The tool contract (PHP's `Laravel\Ai\Contracts\Tool` and `Laravel\Ai\Tools\Request`).

use serde_json::{Map, Value};

use crate::json_schema::Type;

#[async_trait::async_trait]
pub trait Tool: Send + Sync + 'static {
    /// PHP resolves `name()` when defined, else `class_basename($tool)`.
    fn name(&self) -> String {
        crate::agent::short_type_name::<Self>()
    }

    fn description(&self) -> String;

    /// The tool's argument properties.
    fn schema(&self) -> Vec<(String, Type)> {
        Vec::new()
    }

    /// `#[Strict]` on the tool class.
    fn strict(&self) -> bool {
        false
    }

    /// Set by the provider tools in [`crate::provider_tools`]; gateways map these to the
    /// provider's built-in tools instead of function definitions.
    fn provider_tool(&self) -> Option<crate::provider_tools::ProviderTool<'_>> {
        None
    }

    async fn handle(&self, request: ToolRequest) -> Result<String, ToolError>;
}

/// Raised from a tool's `handle`; its message is reported back to the model.
#[derive(Debug, Clone, thiserror::Error, PartialEq)]
#[error("{0}")]
pub struct ToolError(pub String);

impl ToolError {
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

/// The arguments the model called a tool with.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ToolRequest {
    arguments: Map<String, Value>,
    tool_call_id: Option<String>,
    tool_invocation_id: Option<String>,
}

impl ToolRequest {
    pub fn new(arguments: Map<String, Value>) -> Self {
        Self { arguments, ..Self::default() }
    }

    pub fn with_ids(mut self, tool_call_id: Option<String>, tool_invocation_id: Option<String>) -> Self {
        self.tool_call_id = tool_call_id;
        self.tool_invocation_id = tool_invocation_id;
        self
    }

    pub fn tool_call_id(&self) -> Option<&str> {
        self.tool_call_id.as_deref()
    }

    pub fn tool_invocation_id(&self) -> Option<&str> {
        self.tool_invocation_id.as_deref()
    }

    pub fn all(&self) -> &Map<String, Value> {
        &self.arguments
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.arguments.get(key)
    }

    pub fn string(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Value::as_str)
    }

    pub fn integer(&self, key: &str) -> Option<i64> {
        self.get(key).and_then(Value::as_i64)
    }

    pub fn has(&self, key: &str) -> bool {
        self.get(key).is_some_and(|v| !v.is_null())
    }
}

impl std::ops::Index<&str> for ToolRequest {
    type Output = Value;

    fn index(&self, key: &str) -> &Value {
        &self.arguments[key]
    }
}

/// PHP's `Laravel\Ai\Tools\AgentTool`: offers an agent to another agent as a tool. The parent
/// passes a `task`, and the sub-agent's reply text is the tool result.
pub struct AgentTool {
    agent: std::sync::Arc<dyn crate::Agent>,
}

impl AgentTool {
    pub fn new(agent: impl crate::Agent) -> Self {
        Self { agent: std::sync::Arc::new(agent) }
    }

    pub fn from_arc(agent: std::sync::Arc<dyn crate::Agent>) -> Self {
        Self { agent }
    }

    /// The agent wrapped as a tool, ready to return from `Agent::tools()`.
    pub fn of(agent: impl crate::Agent) -> std::sync::Arc<dyn Tool> {
        std::sync::Arc::new(Self::new(agent))
    }

    /// The underlying agent.
    pub fn agent(&self) -> &std::sync::Arc<dyn crate::Agent> {
        &self.agent
    }
}

#[async_trait::async_trait]
impl Tool for AgentTool {
    fn name(&self) -> String {
        self.agent.name()
    }

    fn description(&self) -> String {
        self.agent.description().unwrap_or_else(|| {
            format!(
                "Delegates a task to the {} sub-agent and returns its response. Pass a clear, self-contained task description as the sub-agent runs in isolation and has no access to the parent conversation history.",
                self.name()
            )
        })
    }

    fn schema(&self) -> Vec<(String, Type)> {
        use crate::json_schema::JsonSchema;
        vec![("task".into(), JsonSchema::string().description("The task to delegate to this agent.").required())]
    }

    async fn handle(&self, request: ToolRequest) -> Result<String, ToolError> {
        let task = match request.get("task") {
            Some(Value::String(task)) => task.clone(),
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        };
        crate::promptable::PendingAgentPrompt::new(self.agent.clone(), task)
            .await
            .map(|response| response.text.clone())
            .map_err(|error| ToolError::new(error.to_string()))
    }
}

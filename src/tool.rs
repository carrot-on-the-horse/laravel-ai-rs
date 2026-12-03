//! The tool contract (PHP's `Laravel\Ai\Contracts\Tool` and `Laravel\Ai\Tools\Request`).

use std::sync::Arc;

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

    /// The agent an [`AgentTool`] delegates to, so a streamed run can stream the sub-agent's
    /// output as it is written.
    fn sub_agent(&self) -> Option<Arc<dyn crate::Agent>> {
        None
    }

    /// PHP's `Approvable`: whether calls to this tool may wait for a person's approval. Only
    /// approvable tools are asked [`Tool::needs_approval`].
    fn approvable(&self) -> bool {
        false
    }

    /// PHP's `needsApproval()`: the approval this call needs, or `None` to run it at once. An
    /// approvable tool needs approval for every call unless it says otherwise.
    fn needs_approval(&self, _request: &ToolRequest) -> Option<crate::approvals::Approval> {
        Some(crate::approvals::Approval::default())
    }

    #[doc(hidden)]
    /// The tool as a [`crate::tools::LoadSkill`], so an agent's skills can be merged into it.
    fn as_load_skill(&self) -> Option<&crate::tools::LoadSkill> {
        None
    }

    async fn handle(&self, request: ToolRequest) -> Result<String, ToolError>;
}

/// PHP's `shouldRequestApproval()`: the approval a call to `tool` needs, if any.
pub fn approval_for(tool: &dyn Tool, request: &ToolRequest) -> Option<crate::approvals::Approval> {
    if tool.approvable() { tool.needs_approval(request) } else { None }
}

/// PHP's `requireApproval()` and `withoutApproval()`, which take precedence over the tool's own
/// [`Tool::needs_approval`].
pub trait ToolApprovalExt {
    /// Ask for approval before every call, with `reason`.
    fn require_approval(self, reason: Option<&str>) -> Arc<dyn Tool>;

    /// Run every call without asking.
    fn without_approval(self) -> Arc<dyn Tool>;
}

impl ToolApprovalExt for Arc<dyn Tool> {
    fn require_approval(self, reason: Option<&str>) -> Arc<dyn Tool> {
        Arc::new(ApprovalOverride { tool: self, approval: Some(crate::approvals::Approval::required(reason)) })
    }

    fn without_approval(self) -> Arc<dyn Tool> {
        Arc::new(ApprovalOverride { tool: self, approval: None })
    }
}

impl<T: Tool> ToolApprovalExt for T {
    fn require_approval(self, reason: Option<&str>) -> Arc<dyn Tool> {
        (Arc::new(self) as Arc<dyn Tool>).require_approval(reason)
    }

    fn without_approval(self) -> Arc<dyn Tool> {
        (Arc::new(self) as Arc<dyn Tool>).without_approval()
    }
}

struct ApprovalOverride {
    tool: Arc<dyn Tool>,
    approval: Option<crate::approvals::Approval>,
}

#[async_trait::async_trait]
impl Tool for ApprovalOverride {
    fn name(&self) -> String {
        self.tool.name()
    }

    fn description(&self) -> String {
        self.tool.description()
    }

    fn schema(&self) -> Vec<(String, Type)> {
        self.tool.schema()
    }

    fn strict(&self) -> bool {
        self.tool.strict()
    }

    fn provider_tool(&self) -> Option<crate::provider_tools::ProviderTool<'_>> {
        self.tool.provider_tool()
    }

    fn sub_agent(&self) -> Option<Arc<dyn crate::Agent>> {
        self.tool.sub_agent()
    }

    fn approvable(&self) -> bool {
        self.tool.approvable()
    }

    fn needs_approval(&self, _request: &ToolRequest) -> Option<crate::approvals::Approval> {
        self.approval.clone()
    }

    fn as_load_skill(&self) -> Option<&crate::tools::LoadSkill> {
        self.tool.as_load_skill()
    }

    async fn handle(&self, request: ToolRequest) -> Result<String, ToolError> {
        self.tool.handle(request).await
    }
}

/// Raised from a tool's `handle`; its message is reported back to the model. A validation
/// error (from [`ToolRequest::validate`]) is the tool's result, so the model can correct its
/// arguments and retry; any other error fails the tool call.
#[derive(Debug, Clone, thiserror::Error, PartialEq)]
#[error("{message}")]
pub struct ToolError {
    message: String,
    validation: bool,
}

impl ToolError {
    pub fn new(message: impl Into<String>) -> Self {
        Self { message: message.into(), validation: false }
    }

    /// Arguments that failed validation, described by `message`.
    pub fn validation(message: impl Into<String>) -> Self {
        Self { message: message.into(), validation: true }
    }

    pub fn message(&self) -> &str {
        &self.message
    }

    /// Whether the arguments failed validation, which is returned to the model as the result.
    pub fn is_validation(&self) -> bool {
        self.validation
    }
}

/// PHP's `ValidationException` from a tool: every message, joined by spaces, as the result.
impl From<laravel::validation::ValidationError> for ToolError {
    fn from(error: laravel::validation::ValidationError) -> Self {
        match error {
            laravel::validation::ValidationError::Invalid(invalid) => {
                let messages: Vec<&str> = invalid.errors().values().flatten().map(String::as_str).collect();
                Self::validation(if messages.is_empty() { invalid.to_string() } else { messages.join(" ") })
            }
            failed => Self::new(failed.to_string()),
        }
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

    /// PHP's `Request::validate()`: check the arguments against each field's rules, and return
    /// the arguments the rules name. A failure converts into a [`ToolError`] with `?`, which is
    /// returned to the model as the tool's result.
    ///
    /// ```ignore
    /// let validated = request.validate([("city", [Rule::required(), Rule::string()])]).await?;
    /// ```
    pub async fn validate<M, R: laravel::validation::IntoRules<M>>(
        &self,
        rules: impl IntoIterator<Item = (impl Into<String>, R)>,
    ) -> Result<Map<String, Value>, laravel::validation::ValidationError> {
        let mut names = Vec::new();
        let mut all = laravel::validation::Rules::new();
        for (name, field) in rules {
            let name = name.into();
            all = all.field(name.clone(), field);
            names.push(name);
        }
        all.validate(&self.arguments).await?;
        let named = |key: &String| names.iter().any(|name| name.split('.').next() == Some(key.as_str()));
        Ok(self.arguments.iter().filter(|(key, _)| named(key)).map(|(k, v)| (k.clone(), v.clone())).collect())
    }
}

impl std::ops::Index<&str> for ToolRequest {
    type Output = Value;

    fn index(&self, key: &str) -> &Value {
        &self.arguments[key]
    }
}

/// The task a parent passed to an [`AgentTool`].
pub(crate) fn agent_task(arguments: &Map<String, Value>) -> String {
    match arguments.get("task") {
        Some(Value::String(task)) => task.clone(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

/// PHP's `Laravel\Ai\Tools\AgentTool`: offers an agent to another agent as a tool. The parent
/// passes a `task`, and the sub-agent's reply text is the tool result.
pub struct AgentTool {
    agent: Arc<dyn crate::Agent>,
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

    fn approvable(&self) -> bool {
        true
    }

    fn needs_approval(&self, _request: &ToolRequest) -> Option<crate::approvals::Approval> {
        None
    }

    fn sub_agent(&self) -> Option<Arc<dyn crate::Agent>> {
        Some(self.agent.clone())
    }

    async fn handle(&self, request: ToolRequest) -> Result<String, ToolError> {
        crate::promptable::PendingAgentPrompt::new(self.agent.clone(), agent_task(&request.arguments))
            .await
            .map(|response| response.text.clone())
            .map_err(|error| ToolError::new(error.to_string()))
    }
}

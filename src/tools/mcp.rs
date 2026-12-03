//! PHP's `Laravel\Ai\Tools\McpTool` and `McpServerTool`: Model Context Protocol tools offered
//! to an agent as its own tools.
//!
//! PHP adapts the primitives of the `laravel/mcp` package. Rust has no such package, so the
//! primitives are traits here: [`McpClientTool`] is a tool on a remote MCP server, reached
//! through an MCP client the application connects and disconnects itself, and
//! [`McpServerTool`] is a tool the application serves over MCP. PHP's server tools read their
//! request from the container; a Rust server tool is handed its [`McpRequest`].

use std::sync::Arc;

use serde_json::{Map, Value};

use crate::json_schema::{JsonSchema, Kind, Type};
use crate::schema::normalizer::SchemaNormalizer;
use crate::tool::{Tool, ToolError, ToolRequest};
use crate::Error;

/// PHP's `NormalizesMcpResult::errorMessage()`.
fn error_message(text: &str) -> String {
    if text.is_empty() { "MCP tool error.".into() } else { format!("MCP tool error: {text}") }
}

/// PHP's `NormalizesMcpResult::json()`: slashes and unicode are left unescaped.
fn json(content: &Value) -> String {
    serde_json::to_string(content).unwrap_or_default()
}

// --- Client tools ----------------------------------------------------------------------------

/// The result of calling a tool on an MCP server (`Laravel\Mcp\Client\Primitives\ToolResult`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct McpToolResult {
    /// The content blocks, such as `{"type": "text", "text": "..."}`.
    pub content: Vec<Value>,
    /// Whether the tool reported an application-level error.
    pub is_error: bool,
    pub structured_content: Option<Value>,
}

impl McpToolResult {
    pub fn new(content: Vec<Value>, is_error: bool) -> Self {
        Self { content, is_error, structured_content: None }
    }

    pub fn with_structured_content(mut self, content: Value) -> Self {
        self.structured_content = Some(content);
        self
    }

    /// The text blocks, one per line.
    pub fn text(&self) -> String {
        self.content
            .iter()
            .filter(|block| block["type"] == "text")
            .filter_map(|block| block["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// A tool on a remote MCP server (`Laravel\Mcp\Client\Primitives\Tool`).
#[async_trait::async_trait]
pub trait McpClientTool: Send + Sync + 'static {
    fn name(&self) -> String;

    fn title(&self) -> Option<String> {
        None
    }

    fn description(&self) -> Option<String> {
        None
    }

    /// The tool's raw JSON Schema input schema.
    fn input_schema(&self) -> Value {
        Value::Object(Map::new())
    }

    fn annotations(&self) -> Map<String, Value> {
        Map::new()
    }

    /// Call the tool with `arguments` through the client it came from.
    async fn call(&self, arguments: Map<String, Value>) -> Result<McpToolResult, Error>;
}

/// PHP's `McpTool`: a remote MCP server's tool, named `mcp_tools_<name>` so it never collides
/// with the agent's own tools. It never connects or disconnects the client.
pub struct McpTool {
    tool: Arc<dyn McpClientTool>,
}

impl McpTool {
    const NAME_PREFIX: &'static str = "mcp_tools_";

    pub fn new(tool: impl McpClientTool) -> Self {
        Self { tool: Arc::new(tool) }
    }

    pub fn from_arc(tool: Arc<dyn McpClientTool>) -> Self {
        Self { tool }
    }

    pub fn annotations(&self) -> Map<String, Value> {
        self.tool.annotations()
    }

    /// PHP's `convertResult()`: an error's text, else the structured content, else the text.
    fn convert_result(result: &McpToolResult) -> String {
        if result.is_error {
            let mut text = result.text();
            if let (true, Some(structured)) = (text.is_empty(), &result.structured_content) {
                text = json(structured);
            }
            return error_message(&text);
        }
        match &result.structured_content {
            Some(structured) => json(structured),
            None => result.text(),
        }
    }
}

#[async_trait::async_trait]
impl Tool for McpTool {
    fn name(&self) -> String {
        format!("{}{}", Self::NAME_PREFIX, self.tool.name())
    }

    fn description(&self) -> String {
        self.tool.description().or_else(|| self.tool.title()).unwrap_or_else(|| self.tool.name())
    }

    /// The input schema's properties, normalized to what tools support; a schema that cannot
    /// be translated, or that is not an object, offers no parameters rather than failing.
    fn schema(&self) -> Vec<(String, Type)> {
        let input = self.tool.input_schema();
        if input.as_object().is_none_or(Map::is_empty) {
            return Vec::new();
        }
        let Ok(normalized) = SchemaNormalizer::normalize(&input) else { return Vec::new() };
        match JsonSchema::from_value(&normalized).map(|schema| schema.kind().clone()) {
            Ok(Kind::Object { properties, .. }) => properties,
            _ => Vec::new(),
        }
    }

    fn approvable(&self) -> bool {
        true
    }

    fn needs_approval(&self, _request: &ToolRequest) -> Option<crate::approvals::Approval> {
        None
    }

    async fn handle(&self, request: ToolRequest) -> Result<String, ToolError> {
        let result = self.tool.call(request.all().clone()).await.map_err(|error| ToolError::new(error.to_string()))?;
        Ok(Self::convert_result(&result))
    }
}

// --- Server tools ----------------------------------------------------------------------------

/// The arguments an MCP server tool is called with (`Laravel\Mcp\Request`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct McpRequest {
    arguments: Map<String, Value>,
}

impl McpRequest {
    pub fn new(arguments: Map<String, Value>) -> Self {
        Self { arguments }
    }

    pub fn all(&self) -> &Map<String, Value> {
        &self.arguments
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.arguments.get(key)
    }
}

/// One response from an MCP server tool (`Laravel\Mcp\Response`).
#[derive(Debug, Clone, PartialEq)]
pub struct McpResponse {
    content: String,
    is_error: bool,
    is_notification: bool,
}

impl McpResponse {
    pub fn text(text: impl Into<String>) -> Self {
        Self { content: text.into(), is_error: false, is_notification: false }
    }

    pub fn error(text: impl Into<String>) -> Self {
        Self { content: text.into(), is_error: true, is_notification: false }
    }

    /// A progress notification, which is never the tool's answer.
    pub fn notification(method: impl Into<String>, params: Value) -> Self {
        let content = serde_json::json!({"method": method.into(), "params": params}).to_string();
        Self { content, is_error: false, is_notification: true }
    }

    pub fn content(&self) -> &str {
        &self.content
    }

    pub fn is_error(&self) -> bool {
        self.is_error
    }

    pub fn is_notification(&self) -> bool {
        self.is_notification
    }
}

/// What an MCP server tool answers with: its responses in order (PHP's single response, array,
/// generator or `Response::make()`), or structured content (PHP's `Response::structured()`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct McpReply {
    pub responses: Vec<McpResponse>,
    pub structured_content: Option<Map<String, Value>>,
}

impl McpReply {
    pub fn structured(content: Map<String, Value>) -> Self {
        Self { responses: Vec::new(), structured_content: Some(content) }
    }
}

impl From<McpResponse> for McpReply {
    fn from(response: McpResponse) -> Self {
        Self { responses: vec![response], structured_content: None }
    }
}

impl From<Vec<McpResponse>> for McpReply {
    fn from(responses: Vec<McpResponse>) -> Self {
        Self { responses, structured_content: None }
    }
}

impl From<&str> for McpReply {
    fn from(text: &str) -> Self {
        McpResponse::text(text).into()
    }
}

impl From<String> for McpReply {
    fn from(text: String) -> Self {
        McpResponse::text(text).into()
    }
}

/// A tool the application serves over MCP (`Laravel\Mcp\Server\Tool`).
#[async_trait::async_trait]
pub trait McpServerPrimitive: Send + Sync + 'static {
    /// The tool's name: by default its type's name in kebab case, as `laravel/mcp` names it.
    fn name(&self) -> String {
        kebab(&crate::agent::short_type_name::<Self>())
    }

    fn description(&self) -> String;

    fn annotations(&self) -> Map<String, Value> {
        Map::new()
    }

    fn schema(&self) -> Vec<(String, Type)> {
        Vec::new()
    }

    async fn handle(&self, request: McpRequest) -> Result<McpReply, Error>;
}

fn kebab(name: &str) -> String {
    let mut kebab = String::new();
    for (index, character) in name.chars().enumerate() {
        if character.is_uppercase() {
            if index > 0 {
                kebab.push('-');
            }
            kebab.extend(character.to_lowercase());
        } else {
            kebab.push(character);
        }
    }
    kebab
}

/// PHP's `McpServerTool`: one of the application's own MCP server tools offered to an agent.
pub struct McpServerTool {
    tool: Arc<dyn McpServerPrimitive>,
}

impl McpServerTool {
    pub fn new(tool: impl McpServerPrimitive) -> Self {
        Self { tool: Arc::new(tool) }
    }

    pub fn from_arc(tool: Arc<dyn McpServerPrimitive>) -> Self {
        Self { tool }
    }

    pub fn annotations(&self) -> Map<String, Value> {
        self.tool.annotations()
    }

    /// PHP's `convertResponse()`: structured content as JSON, else the last response that is
    /// not a notification, prefixed when it is an error.
    fn convert_reply(reply: &McpReply) -> String {
        if let Some(structured) = reply.structured_content.as_ref().filter(|content| !content.is_empty()) {
            return json(&Value::Object(structured.clone()));
        }
        match reply.responses.iter().rev().find(|response| !response.is_notification()) {
            None => String::new(),
            Some(response) if response.is_error() => error_message(response.content()),
            Some(response) => response.content().to_string(),
        }
    }
}

#[async_trait::async_trait]
impl Tool for McpServerTool {
    fn name(&self) -> String {
        self.tool.name()
    }

    fn description(&self) -> String {
        self.tool.description()
    }

    fn schema(&self) -> Vec<(String, Type)> {
        self.tool.schema()
    }

    fn approvable(&self) -> bool {
        true
    }

    fn needs_approval(&self, _request: &ToolRequest) -> Option<crate::approvals::Approval> {
        None
    }

    async fn handle(&self, request: ToolRequest) -> Result<String, ToolError> {
        let reply = self.tool.handle(McpRequest::new(request.all().clone())).await.map_err(|error| ToolError::new(error.to_string()))?;
        Ok(Self::convert_reply(&reply))
    }
}

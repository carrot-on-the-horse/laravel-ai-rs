//! Ports of tests/Fixtures/Tools.

use laravel_ai_rs::json_schema::{JsonSchema, Type};
use laravel_ai_rs::{Tool, ToolError, ToolRequest};

#[derive(Default)]
pub struct RandomNumberGenerator {
    pub throws_exception: bool,
}

#[async_trait::async_trait]
impl Tool for RandomNumberGenerator {
    fn description(&self) -> String {
        "This tool can be used to generate cryptographically secure random numbers.".into()
    }

    fn strict(&self) -> bool {
        true
    }

    fn schema(&self) -> Vec<(String, Type)> {
        vec![
            ("min".into(), JsonSchema::integer().description("The minimum value of the random number").default(1).required()),
            ("max".into(), JsonSchema::integer().description("The maximum value of the random number").default(100).required()),
        ]
    }

    async fn handle(&self, request: ToolRequest) -> Result<String, ToolError> {
        if self.throws_exception {
            return Err(ToolError::new("Forced to throw exception."));
        }
        let (min, max) = (request.integer("min").unwrap_or(1), request.integer("max").unwrap_or(100));
        Ok(rand::random_range(min..=max).to_string())
    }
}

pub struct NamedTool {
    pub tool_name: String,
}

impl NamedTool {
    pub fn new(tool_name: &str) -> Self {
        Self { tool_name: tool_name.into() }
    }
}

impl Default for NamedTool {
    fn default() -> Self {
        Self::new("custom_named_tool")
    }
}

#[async_trait::async_trait]
impl Tool for NamedTool {
    fn name(&self) -> String {
        self.tool_name.clone()
    }

    fn description(&self) -> String {
        "A tool that declares its own name.".into()
    }

    async fn handle(&self, _request: ToolRequest) -> Result<String, ToolError> {
        Ok("ok".into())
    }
}

/// `#[Strict]`
#[derive(Default)]
pub struct FixedNumberGenerator {
    pub throws_exception: bool,
}

#[async_trait::async_trait]
impl Tool for FixedNumberGenerator {
    fn description(&self) -> String {
        "This tool can be used to generate cryptographically secure random numbers.".into()
    }

    fn strict(&self) -> bool {
        true
    }

    async fn handle(&self, _request: ToolRequest) -> Result<String, ToolError> {
        if self.throws_exception {
            return Err(ToolError::new("Forced to throw exception."));
        }
        Ok("72019".into())
    }
}

pub struct NonStrictTool;

#[async_trait::async_trait]
impl Tool for NonStrictTool {
    fn description(&self) -> String {
        "A tool without the Strict attribute.".into()
    }

    fn schema(&self) -> Vec<(String, Type)> {
        vec![("query".into(), JsonSchema::string().required()), ("limit".into(), JsonSchema::integer())]
    }

    async fn handle(&self, _request: ToolRequest) -> Result<String, ToolError> {
        Ok("ok".into())
    }
}

/// `Tests\Fixtures\Tools\DeferredTool`.
pub struct DeferredTool;

#[async_trait::async_trait]
impl Tool for DeferredTool {
    fn description(&self) -> String {
        "A deferred tool whose definition is loaded on demand.".into()
    }

    async fn handle(&self, _request: ToolRequest) -> Result<String, ToolError> {
        Ok("done".into())
    }
}

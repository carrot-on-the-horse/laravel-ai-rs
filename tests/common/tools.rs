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

/// `Tests\Fixtures\Tools\NestedObjectTool`.
pub struct NestedObjectTool;

#[async_trait::async_trait]
impl Tool for NestedObjectTool {
    fn description(&self) -> String {
        "A tool with nested object parameters for testing.".into()
    }

    fn schema(&self) -> Vec<(String, Type)> {
        vec![(
            "items".into(),
            JsonSchema::array()
                .items(JsonSchema::object([("name", JsonSchema::string().required()), ("description", JsonSchema::string().required())]))
                .required(),
        )]
    }

    async fn handle(&self, _request: ToolRequest) -> Result<String, ToolError> {
        Ok("ok".into())
    }
}

/// `Tests\Fixtures\Tools\NullableParamTool`.
pub struct NullableParamTool;

#[async_trait::async_trait]
impl Tool for NullableParamTool {
    fn description(&self) -> String {
        "A tool with nullable parameters for testing.".into()
    }

    fn schema(&self) -> Vec<(String, Type)> {
        vec![
            ("name".into(), JsonSchema::string().required()),
            ("email".into(), JsonSchema::string().nullable().required()),
            ("age".into(), JsonSchema::integer().nullable()),
        ]
    }

    async fn handle(&self, _request: ToolRequest) -> Result<String, ToolError> {
        Ok("ok".into())
    }
}

thread_local! {
    static APPROVABLE_INVOCATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    static APPROVAL_CHECKS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// tests/Fixtures/Tools/ApprovableNumberGenerator.php. PHP's static counters are per thread here,
/// so parallel tests don't see each other's calls.
#[derive(Default)]
pub struct ApprovableNumberGenerator;

impl ApprovableNumberGenerator {
    pub fn invocations() -> usize {
        APPROVABLE_INVOCATIONS.with(std::cell::Cell::get)
    }

    pub fn approval_checks() -> usize {
        APPROVAL_CHECKS.with(std::cell::Cell::get)
    }

    pub fn reset() {
        APPROVABLE_INVOCATIONS.with(|c| c.set(0));
        APPROVAL_CHECKS.with(|c| c.set(0));
    }
}

#[async_trait::async_trait]
impl Tool for ApprovableNumberGenerator {
    fn description(&self) -> String {
        "Generates a number, but requires human approval first.".into()
    }

    fn approvable(&self) -> bool {
        true
    }

    fn needs_approval(&self, _request: &ToolRequest) -> Option<laravel_ai_rs::approvals::Approval> {
        APPROVAL_CHECKS.with(|c| c.set(c.get() + 1));
        Some(Default::default())
    }

    async fn handle(&self, _request: ToolRequest) -> Result<String, ToolError> {
        APPROVABLE_INVOCATIONS.with(|c| c.set(c.get() + 1));
        Ok("72019".into())
    }
}

/// tests/Fixtures/Tools/ThrowingApprovableGenerator.php
#[derive(Default)]
pub struct ThrowingApprovableGenerator;

#[async_trait::async_trait]
impl Tool for ThrowingApprovableGenerator {
    fn description(&self) -> String {
        "Generates a number, but requires human approval first and always fails.".into()
    }

    fn approvable(&self) -> bool {
        true
    }

    async fn handle(&self, _request: ToolRequest) -> Result<String, ToolError> {
        Err(ToolError::new("Forced to throw exception."))
    }
}

/// tests/Fixtures/Tools/SecretCodeGenerator.php
#[derive(Default)]
pub struct SecretCodeGenerator;

#[async_trait::async_trait]
impl Tool for SecretCodeGenerator {
    fn description(&self) -> String {
        "Returns the secret authorization code for the current session.".into()
    }

    async fn handle(&self, _request: ToolRequest) -> Result<String, ToolError> {
        Ok("ZEBRA-4417".into())
    }
}

/// tests/Fixtures/Tools/RateLimitedNumberGenerator.php. PHP throws a `RateLimitedException`; a
/// Rust tool fails with its message.
#[derive(Default)]
pub struct RateLimitedNumberGenerator;

#[async_trait::async_trait]
impl Tool for RateLimitedNumberGenerator {
    fn description(&self) -> String {
        "This tool can be used to generate cryptographically secure random numbers.".into()
    }

    async fn handle(&self, _request: ToolRequest) -> Result<String, ToolError> {
        Err(ToolError::new("Rate limited while running the tool."))
    }
}

thread_local! {
    static SIDE_EFFECTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// tests/Fixtures/Tools/SideEffectRecorder.php. PHP's static counter is per thread here.
#[derive(Default)]
#[allow(dead_code)]
pub struct SideEffectRecorder;

#[allow(dead_code)]
impl SideEffectRecorder {
    pub fn invocations() -> usize {
        SIDE_EFFECTS.with(std::cell::Cell::get)
    }

    pub fn reset() {
        SIDE_EFFECTS.with(|c| c.set(0));
    }
}

#[async_trait::async_trait]
impl Tool for SideEffectRecorder {
    fn description(&self) -> String {
        "Records an irreversible side effect.".into()
    }

    async fn handle(&self, _request: ToolRequest) -> Result<String, ToolError> {
        SIDE_EFFECTS.with(|c| c.set(c.get() + 1));
        Ok("recorded".into())
    }
}

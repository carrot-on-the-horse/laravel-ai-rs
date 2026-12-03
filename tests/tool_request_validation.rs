//! Ported from tests/Feature/ToolRequestValidationTest.php.
//!
//! PHP's rule strings (`required|string`) are `Rule` lists (`integer` is `multiple_of(1)`, as
//! Laravel for Rust checks types by decoding), and `ToolRequest::validate()` is
//! async. PHP's `ValidationException` is a `ValidationError`, which converts into a validation
//! `ToolError` with `?`. PHP's gateway using `InvokesTools` is `invoke_tool`, reporting through
//! the application's events.

mod common;

use std::sync::Arc;

use laravel::event;
use laravel::testing::prelude::*;
use laravel::validation::{Rule, ValidationError};
use laravel_ai_rs::events::{RunContext, ToolFailed, ToolInvoked};
use laravel_ai_rs::gateway::text_loop::invoke_tool;
use laravel_ai_rs::manager::AiManager;
use laravel_ai_rs::{Agent, Tool, ToolError, ToolRequest};
use serde_json::{Map, Value, json};

fn request(arguments: Value) -> ToolRequest {
    ToolRequest::new(arguments.as_object().cloned().unwrap_or_default())
}

#[laravel::test(app = common::create)]
async fn tool_request_arguments_can_be_validated(_app: Application) {
    let validated = request(json!({"city": "Lisbon", "extra": "ignored"})).validate([("city", [Rule::required(), Rule::string()])]).await.unwrap();

    assert_eq!(Value::Object(validated), json!({"city": "Lisbon"}));
}

#[laravel::test(app = common::create)]
async fn invalid_tool_request_arguments_throw_a_validation_exception(_app: Application) {
    let result = request(json!({"days": "tomorrow"})).validate([("days", [Rule::required(), Rule::multiple_of(1)])]).await;

    assert!(matches!(result, Err(ValidationError::Invalid(_))), "{result:?}");
}

struct StubAgent;

impl Agent for StubAgent {
    fn instructions(&self) -> String {
        String::new()
    }
}

/// A tool whose handler validates its arguments.
struct ValidatingTool;

#[async_trait::async_trait]
impl Tool for ValidatingTool {
    fn description(&self) -> String {
        "Validating tool.".into()
    }

    async fn handle(&self, request: ToolRequest) -> Result<String, ToolError> {
        request.validate([("city", [Rule::required(), Rule::string()])]).await?;

        Ok("never reached".into())
    }
}

#[laravel::test(app = common::create)]
async fn a_validation_failure_is_returned_to_the_model_as_the_tool_result(_app: Application) {
    let events = event::fake();
    let provider = AiManager::current().text_provider("groq").unwrap();
    let context = RunContext::new("inv_1", Arc::new(StubAgent), provider, "stub-model");
    let tool: Arc<dyn Tool> = Arc::new(ValidatingTool);

    let result = invoke_tool(&tool, &Map::new(), None, Some(&context)).await.unwrap();

    assert_eq!(result, "The city field is required.");
    assert_eq!(events.dispatched::<ToolInvoked>()[0].result, "The city field is required.");
    events.assert_not_dispatched::<ToolFailed>();
}

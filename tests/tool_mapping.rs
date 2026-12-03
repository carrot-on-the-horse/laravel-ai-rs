//! Ported from tests/Unit/Gateway/Gemini/ToolMappingTest.php,
//! tests/Unit/Gateway/Groq/ToolMappingTest.php and tests/Unit/Gateway/Xai/ToolMappingTest.php,
//! which share this file name. Each PHP file is a module here.
//!
//! PHP's `MapsTools::mapTools()` is each gateway's public `map_tools()`, and Groq's
//! `MapsChatCompletionTools::mapTool()` is `gateway::concerns::map_chat_completion_tool()`.

mod common;

use std::sync::Arc;

use laravel_ai_rs::json_schema::{JsonSchema, Type};
use laravel_ai_rs::providers::Provider;
use laravel_ai_rs::{Tool, ToolError, ToolRequest};
use serde_json::{Value, json};

fn provider(driver: &str, gateway: Arc<dyn laravel_ai_rs::gateway::TextGateway>) -> Provider {
    Provider::new(json!({"name": driver, "driver": driver}).as_object().cloned().unwrap(), gateway)
}

/// A tool whose schema has two required properties and a nullable one.
struct LeadTool;

#[async_trait::async_trait]
impl Tool for LeadTool {
    fn description(&self) -> String {
        "Creates a new lead".into()
    }

    fn schema(&self) -> Vec<(String, Type)> {
        vec![
            ("name".into(), JsonSchema::string().required().description("full customer name")),
            ("email".into(), JsonSchema::string().nullable()),
            ("phone_number".into(), JsonSchema::string().required().description("customer's phone number")),
        ]
    }

    async fn handle(&self, _request: ToolRequest) -> Result<String, ToolError> {
        Ok("done".into())
    }
}

/// A tool without parameters.
struct EmptyTool;

#[async_trait::async_trait]
impl Tool for EmptyTool {
    fn description(&self) -> String {
        "A tool with no parameters".into()
    }

    async fn handle(&self, _request: ToolRequest) -> Result<String, ToolError> {
        Ok("done".into())
    }
}

fn assert_unwrapped_parameters(parameters: &Value) {
    let properties = parameters["properties"].as_object().unwrap();
    let required: Vec<&str> = parameters["required"].as_array().unwrap().iter().filter_map(Value::as_str).collect();

    assert!(!properties.contains_key("schema_definition"));
    assert!(!required.contains(&"schema_definition"));
    for key in ["name", "email", "phone_number"] {
        assert!(properties.contains_key(key), "{key}");
    }
    assert!(required.contains(&"name"));
    assert!(required.contains(&"phone_number"));
    assert_eq!(parameters["type"], "object");
    assert_eq!(parameters["additionalProperties"], false);
}

mod gemini {
    use super::*;
    use common::tools::NonStrictTool;
    use laravel_ai_rs::Error;
    use laravel_ai_rs::gateway::gemini::{GeminiGateway, map_tools};
    use laravel_ai_rs::provider_tools::ToolSearch;

    #[test]
    fn throws_for_a_provider_tool_gemini_cannot_map_instead_of_emitting_an_empty_entry() {
        let tools: Vec<Arc<dyn Tool>> = vec![Arc::new(ToolSearch::new([Arc::new(NonStrictTool) as Arc<dyn Tool>]))];

        match map_tools(&tools, &provider("gemini", Arc::new(GeminiGateway::new()))) {
            Err(Error::Runtime(message)) => assert!(message.contains("does not support the [ToolSearch] tool"), "{message}"),
            other => panic!("expected a RuntimeException, got {other:?}"),
        }
    }
}

mod groq {
    use super::*;
    use laravel_ai_rs::gateway::concerns::map_chat_completion_tool;

    #[test]
    fn tool_parameters_are_not_wrapped_in_schema_definition() {
        let mapped = map_chat_completion_tool(&LeadTool, false);

        assert_unwrapped_parameters(&mapped["function"]["parameters"]);
    }

    #[test]
    fn tool_with_empty_schema_includes_parameters() {
        let function = &map_chat_completion_tool(&EmptyTool, false)["function"];

        assert_eq!(function["parameters"]["type"], "object");
        assert_eq!(function["parameters"]["required"], json!([]));
        assert_eq!(function["parameters"]["additionalProperties"], false);
    }
}

mod xai {
    use super::*;
    use laravel_ai_rs::gateway::xai::{XaiGateway, map_tools};

    fn map(tool: Arc<dyn Tool>) -> Value {
        map_tools(&[tool], &provider("xai", Arc::new(XaiGateway::new()))).unwrap().remove(0)
    }

    #[test]
    fn tool_parameters_are_not_wrapped_in_schema_definition() {
        assert_unwrapped_parameters(&map(Arc::new(LeadTool))["parameters"]);
    }

    #[test]
    fn tool_with_empty_schema_includes_parameters() {
        let mapped = map(Arc::new(EmptyTool));

        assert_eq!(mapped["parameters"]["type"], "object");
        assert_eq!(mapped["parameters"]["required"], json!([]));
        assert_eq!(mapped["parameters"]["additionalProperties"], false);
    }
}

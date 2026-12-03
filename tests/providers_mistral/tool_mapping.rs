//! Ported from tests/Feature/Providers/Mistral/ToolMappingTest.php.

use std::sync::Arc;

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Promptable, Tool, agent};
use serde_json::{Value, json};

use crate::common::tools::{FixedNumberGenerator, NamedTool, NonStrictTool, RandomNumberGenerator};
use crate::{app, body, text_response};

/// Prompts an anonymous agent with the tool and returns the request's tool definitions.
async fn tools_sent(tool: Arc<dyn Tool>, text: &str) -> Vec<Value> {
    let http = client::fake().with("*", text_response(text));
    agent().with_tools([tool]).prompt("Give me a random number").provider("mistral").await.unwrap();
    body(&http.sent()[0])["tools"].as_array().cloned().unwrap_or_default()
}

fn function(tools: &[Value], name: Option<&str>) -> Value {
    tools
        .iter()
        .find(|tool| tool["type"] == "function" && name.is_none_or(|name| tool["function"]["name"] == name))
        .map(|tool| tool["function"].clone())
        .unwrap_or_default()
}

#[laravel::test(app = app)]
async fn tool_with_parameters_includes_correct_schema(_app: Application) {
    let tools = tools_sent(Arc::new(RandomNumberGenerator::default()), "42").await;

    let parameters = &function(&tools, None)["parameters"];
    assert_eq!(parameters["type"], "object");
    assert!(parameters["properties"].get("min").is_some());
    assert!(parameters["properties"].get("max").is_some());
    assert!(parameters["required"].as_array().unwrap().contains(&json!("min")));
    assert!(parameters["required"].as_array().unwrap().contains(&json!("max")));
    assert_eq!(parameters["additionalProperties"], false);
}

#[laravel::test(app = app)]
async fn tool_with_empty_schema_includes_parameters(_app: Application) {
    let tools = tools_sent(Arc::new(FixedNumberGenerator::default()), "72019").await;

    let function = function(&tools, None);
    assert_eq!(function["parameters"], json!({"type": "object", "properties": {}, "required": [], "additionalProperties": false}));
}

#[laravel::test(app = app)]
async fn tool_with_a_name_method_emits_the_declared_name(_app: Application) {
    let tools = tools_sent(Arc::new(NamedTool::new("my_custom_tool")), "ok").await;

    assert!(tools.iter().any(|tool| tool["function"]["name"] == "my_custom_tool"));
}

#[laravel::test(app = app)]
async fn tool_parameters_are_not_wrapped_in_schema_definition(_app: Application) {
    let tools = tools_sent(Arc::new(RandomNumberGenerator::default()), "done").await;

    let parameters = &function(&tools, None)["parameters"];
    assert!(parameters["properties"].get("schema_definition").is_none());
    assert!(!parameters["required"].as_array().unwrap().contains(&json!("schema_definition")));
}

#[laravel::test(app = app)]
async fn tool_with_strict_attribute_sends_strict_true(_app: Application) {
    let tools = tools_sent(Arc::new(RandomNumberGenerator::default()), "42").await;

    assert_eq!(
        function(&tools, Some("RandomNumberGenerator")),
        json!({
            "name": "RandomNumberGenerator",
            "description": "This tool can be used to generate cryptographically secure random numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "min": {"description": "The minimum value of the random number", "default": 1, "type": "integer"},
                    "max": {"description": "The maximum value of the random number", "default": 100, "type": "integer"},
                },
                "required": ["min", "max"],
                "additionalProperties": false,
            },
            "strict": true,
        })
    );
}

#[laravel::test(app = app)]
async fn tool_without_strict_attribute_omits_strict(_app: Application) {
    let tools = tools_sent(Arc::new(NonStrictTool), "ok").await;

    assert!(function(&tools, Some("NonStrictTool")).get("strict").is_none());
}

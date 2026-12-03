//! Ported from tests/Feature/Providers/Ollama/ToolMappingTest.php.

use std::sync::Arc;

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Promptable, Tool, agent};
use serde_json::{Value, json};

use crate::common::tools::{FixedNumberGenerator, NamedTool, RandomNumberGenerator};
use crate::{app, body, text_response};

/// Prompts an anonymous agent with the tool and returns the request's tool definitions.
async fn tools_sent(tool: Arc<dyn Tool>, text: &str) -> Vec<Value> {
    let http = client::fake().with("*", text_response(text));
    agent().with_tools([tool]).prompt("Give me a number").provider("ollama").await.unwrap();
    body(&http.sent()[0])["tools"].as_array().cloned().unwrap_or_default()
}

fn function(tools: &[Value]) -> Value {
    tools.iter().find(|tool| tool["type"] == "function").map(|tool| tool["function"].clone()).unwrap_or_default()
}

#[laravel::test(app = app)]
async fn tool_with_parameters_includes_correct_schema(_app: Application) {
    let tools = tools_sent(Arc::new(RandomNumberGenerator::default()), "42").await;

    let parameters = &function(&tools)["parameters"];
    assert_eq!(parameters["type"], "object");
    assert!(parameters["properties"].get("min").is_some());
    assert!(parameters["properties"].get("max").is_some());
    assert!(parameters["required"].as_array().unwrap().contains(&json!("min")));
    assert!(parameters["required"].as_array().unwrap().contains(&json!("max")));
}

#[laravel::test(app = app)]
async fn tool_with_empty_schema_includes_parameters(_app: Application) {
    let tools = tools_sent(Arc::new(FixedNumberGenerator::default()), "72019").await;

    assert_eq!(function(&tools)["parameters"]["type"], "object");
}

#[laravel::test(app = app)]
async fn tool_with_a_name_method_emits_the_declared_name(_app: Application) {
    let tools = tools_sent(Arc::new(NamedTool::new("my_custom_tool")), "ok").await;

    assert!(tools.iter().any(|tool| tool["function"]["name"] == "my_custom_tool"));
}

#[laravel::test(app = app)]
async fn tool_definition_includes_name_and_description(_app: Application) {
    let tools = tools_sent(Arc::new(RandomNumberGenerator::default()), "done").await;

    let function = function(&tools);
    assert!(function["name"].as_str().is_some_and(|name| !name.is_empty()));
    assert!(function["description"].as_str().is_some_and(|description| !description.is_empty()));
}

//! Ported from tests/Feature/Providers/OpenAi/ToolMappingTest.php.
//! Provider tool cases (web search, code execution) are ported with provider tools.

use std::sync::Arc;

use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Promptable, Tool, agent};
use serde_json::{Value, json};

use crate::common::openai::{self, body, fake_response};
use crate::common::tools::{FixedNumberGenerator, NamedTool, NonStrictTool, RandomNumberGenerator};

fn function_tool(request: &Request) -> Value {
    body(request)["tools"].as_array().and_then(|t| t.iter().find(|t| t["type"] == "function").cloned()).unwrap_or_default()
}

fn tool_names(request: &Request) -> Vec<String> {
    body(request)["tools"].as_array().into_iter().flatten().filter_map(|t| t["name"].as_str().map(str::to_string)).collect()
}

async fn prompt_with_tool(tool: Arc<dyn Tool>, text: &str) {
    agent().with_tools([tool]).prompt(text).provider("openai").await.unwrap();
}

#[laravel::test(app = openai::app)]
async fn tool_with_parameters_includes_strict_compliant_schema(_app: Application) {
    let http = client::fake().with("*", fake_response("42"));

    prompt_with_tool(Arc::new(RandomNumberGenerator::default()), "Give me a random number").await;

    http.assert_sent(|request| {
        let tool = function_tool(request);
        let parameters = &tool["parameters"];
        let required = parameters["required"].as_array().cloned().unwrap_or_default();
        tool["strict"] == true
            && parameters["type"] == "object"
            && parameters["properties"].get("min").is_some()
            && parameters["properties"].get("max").is_some()
            && required.contains(&json!("min"))
            && required.contains(&json!("max"))
            && parameters["additionalProperties"] == false
    });
}

#[laravel::test(app = openai::app)]
async fn tool_with_a_name_method_emits_the_declared_name(_app: Application) {
    let http = client::fake().with("*", fake_response("ok"));

    prompt_with_tool(Arc::new(NamedTool::new("my_custom_tool")), "Hi").await;

    http.assert_sent(|request| tool_names(request).contains(&"my_custom_tool".to_string()));
}

#[laravel::test(app = openai::app)]
async fn tool_without_a_name_method_falls_back_to_class_basename_for_openai(_app: Application) {
    let http = client::fake().with("*", fake_response("ok"));

    prompt_with_tool(Arc::new(FixedNumberGenerator::default()), "Hi").await;

    http.assert_sent(|request| tool_names(request).contains(&"FixedNumberGenerator".to_string()));
}

#[laravel::test(app = openai::app)]
async fn tool_without_strict_attribute_sends_strict_false_and_honors_developer_declared_required_fields(_app: Application) {
    let http = client::fake().with("*", fake_response("ok"));

    prompt_with_tool(Arc::new(NonStrictTool), "Hi").await;

    http.assert_sent(|request| {
        let tool = function_tool(request);
        tool["strict"] == false && tool["parameters"]["required"] == json!(["query"]) && tool["parameters"]["properties"].get("limit").is_some()
    });
}

#[laravel::test(app = openai::app)]
async fn tool_with_empty_schema_includes_strict_compliant_parameters(_app: Application) {
    let http = client::fake().with("*", fake_response("72019"));

    prompt_with_tool(Arc::new(FixedNumberGenerator::default()), "Give me a random number").await;

    http.assert_sent(|request| {
        let tool = function_tool(request);
        tool["strict"] == true
            && tool["parameters"]["type"] == "object"
            && tool["parameters"]["properties"] == json!({})
            && tool["parameters"]["required"] == json!([])
            && tool["parameters"]["additionalProperties"] == false
    });
}

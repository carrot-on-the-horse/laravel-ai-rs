//! Ported from tests/Feature/Providers/Groq/ToolMappingTest.php.

use std::sync::Arc;

use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Promptable, Tool, agent};
use serde_json::{Value, json};

use laravel_ai_rs::provider_tools::{CodeExecution, WebSearch};

use crate::common::tools::{FixedNumberGenerator, NamedTool, RandomNumberGenerator};
use crate::helpers::{self, body, fake_response};

/// The `function` of the first function tool in the request.
fn function(request: &Request) -> Value {
    body(request)["tools"].as_array().into_iter().flatten().find(|t| t["type"] == "function").map(|t| t["function"].clone()).unwrap_or_default()
}

async fn prompt_with(tool: Arc<dyn Tool>, text: &str) -> client::HttpFake {
    let http = client::fake().with("*", fake_response(text));
    agent().with_tools([tool]).prompt("Give me a number").provider("groq").await.unwrap();
    http
}

#[laravel::test(app = helpers::app)]
async fn tool_with_parameters_includes_correct_schema(_app: Application) {
    let http = prompt_with(Arc::new(RandomNumberGenerator::default()), "42").await;

    http.assert_sent(|request| {
        let parameters = &function(request)["parameters"];
        let required = parameters["required"].as_array().cloned().unwrap_or_default();
        parameters["type"] == "object"
            && parameters["properties"].get("min").is_some()
            && parameters["properties"].get("max").is_some()
            && required.contains(&json!("min"))
            && required.contains(&json!("max"))
            && parameters["additionalProperties"] == false
    });
}

#[laravel::test(app = helpers::app)]
async fn tool_with_empty_schema_includes_parameters(_app: Application) {
    let http = prompt_with(Arc::new(FixedNumberGenerator::default()), "72019").await;

    http.assert_sent(|request| {
        let parameters = &function(request)["parameters"];
        parameters["type"] == "object" && parameters["properties"] == json!({}) && parameters["required"] == json!([]) && parameters["additionalProperties"] == false
    });
}

#[laravel::test(app = helpers::app)]
async fn tool_parameters_are_not_wrapped_in_schema_definition(_app: Application) {
    let http = prompt_with(Arc::new(RandomNumberGenerator::default()), "done").await;

    http.assert_sent(|request| {
        let parameters = &function(request)["parameters"];
        parameters["properties"].get("schema_definition").is_none()
            && !parameters["required"].as_array().into_iter().flatten().any(|r| r == "schema_definition")
    });
}

#[laravel::test(app = helpers::app)]
async fn tool_with_a_name_method_emits_the_declared_name(_app: Application) {
    let http = prompt_with(Arc::new(NamedTool::new("my_custom_tool")), "ok").await;

    http.assert_sent(|request| body(request)["tools"].as_array().into_iter().flatten().any(|t| t["function"]["name"] == "my_custom_tool"));
}

#[laravel::test(app = helpers::app)]
async fn web_search_tool_is_sent_as_browser_search_type(_app: Application) {
    let http = prompt_with(Arc::new(WebSearch::new()), "done").await;

    http.assert_sent(|request| body(request)["tools"] == json!([{"type": "browser_search"}]));
}

#[laravel::test(app = helpers::app)]
async fn code_execution_tool_is_sent_as_code_interpreter_type(_app: Application) {
    let http = prompt_with(Arc::new(CodeExecution::new()), "done").await;

    http.assert_sent(|request| body(request)["tools"] == json!([{"type": "code_interpreter"}]));
}

#[laravel::test(app = helpers::app)]
async fn tool_with_strict_attribute_omits_strict(_app: Application) {
    let http = prompt_with(Arc::new(RandomNumberGenerator::default()), "42").await;

    http.assert_sent(|request| {
        body(request)["tools"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|t| t["function"]["name"] == "RandomNumberGenerator")
            .is_some_and(|t| t["function"].get("strict").is_none())
    });
}

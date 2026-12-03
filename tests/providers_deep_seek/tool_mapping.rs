//! Ported from tests/Feature/Providers/DeepSeek/ToolMappingTest.php.

use std::sync::Arc;

use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Promptable, Tool, agent};
use serde_json::{Value, json};

use crate::common::tools::{FixedNumberGenerator, RandomNumberGenerator};
use crate::helpers::{self, body, fake_response};

/// The `function` of the first function tool in the request.
fn function(request: &Request) -> Value {
    body(request)["tools"].as_array().into_iter().flatten().find(|t| t["type"] == "function").map(|t| t["function"].clone()).unwrap_or_default()
}

async fn prompt_with(tool: Arc<dyn Tool>, text: &str) -> client::HttpFake {
    let http = client::fake().with("*", fake_response(text));
    agent().with_tools([tool]).prompt("Give me a number").provider("deepseek").await.unwrap();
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

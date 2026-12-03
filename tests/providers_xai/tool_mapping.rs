//! Ported from tests/Feature/Providers/Xai/ToolMappingTest.php.
//!
//! Skipped:
//! - "provider tools xAI does not support are dropped after failing over to it": dropping the
//!   provider tools a failover provider cannot run needs a change to the text generation loop.
//!
//! "file search metadata filters throw an exception" calls `XaiProvider::fileSearchToolOptions()`
//! in PHP; the Rust port has no such method, so it prompts with the filtered search instead.

use std::sync::Arc;

use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::provider_tools::{CodeExecution, FileSearch, WebSearch};
use laravel_ai_rs::{Error, Promptable, Tool, agent};
use serde_json::{Value, json};

use crate::common::tools::{FixedNumberGenerator, NamedTool, NonStrictTool, RandomNumberGenerator};
use crate::helpers::{self, body};

/// `fakeXaiToolMappingResponse()`.
fn fake_response(text: &str) -> FakeResponse {
    client::response().json(json!({
        "id": "resp_123",
        "object": "response",
        "status": "completed",
        "model": helpers::MODEL,
        "output": [{"type": "message", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": text}]}],
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }))
}

fn tool_of_type(request: &Request, ty: &str) -> Option<Value> {
    body(request)["tools"].as_array().and_then(|tools| tools.iter().find(|t| t["type"] == ty).cloned())
}

async fn prompt_with_tool(tool: Arc<dyn Tool>, text: &str) {
    agent().with_tools([tool]).prompt(text).provider("xai").await.unwrap();
}

#[laravel::test(app = helpers::app)]
async fn tool_with_parameters_includes_correct_schema(_app: Application) {
    let http = client::fake().with("*", fake_response("42"));

    prompt_with_tool(Arc::new(RandomNumberGenerator::default()), "Give me a random number").await;

    http.assert_sent(|request| {
        let tool = tool_of_type(request, "function").unwrap_or_default();
        let parameters = &tool["parameters"];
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
async fn tool_without_strict_attribute_sends_strict_false(_app: Application) {
    let http = client::fake().with("*", fake_response("ok"));

    prompt_with_tool(Arc::new(NonStrictTool), "Hi").await;

    http.assert_sent(|request| {
        let tool = tool_of_type(request, "function").unwrap_or_default();
        tool["strict"] == false && tool["parameters"]["required"] == json!(["query"]) && tool["parameters"]["properties"].get("limit").is_some()
    });
}

#[laravel::test(app = helpers::app)]
async fn tool_with_empty_schema_includes_parameters(_app: Application) {
    let http = client::fake().with("*", fake_response("72019"));

    prompt_with_tool(Arc::new(FixedNumberGenerator::default()), "Give me a random number").await;

    http.assert_sent(|request| {
        let tool = tool_of_type(request, "function").unwrap_or_default();
        let parameters = &tool["parameters"];
        parameters["type"] == "object"
            && parameters["properties"].as_object().is_some_and(|p| p.is_empty())
            && parameters["required"] == json!([])
            && parameters["additionalProperties"] == false
    });
}

#[laravel::test(app = helpers::app)]
async fn tool_with_a_name_method_emits_the_declared_name(_app: Application) {
    let http = client::fake().with("*", fake_response("ok"));

    prompt_with_tool(Arc::new(NamedTool::new("my_custom_tool")), "Hi").await;

    http.assert_sent(|request| body(request)["tools"].as_array().is_some_and(|tools| tools.iter().any(|t| t["name"] == "my_custom_tool")));
}

#[laravel::test(app = helpers::app)]
async fn tool_parameters_are_not_wrapped_in_schema_definition(_app: Application) {
    let http = client::fake().with("*", fake_response("done"));

    prompt_with_tool(Arc::new(RandomNumberGenerator::default()), "Give me a random number").await;

    http.assert_sent(|request| {
        let tool = tool_of_type(request, "function").unwrap_or_default();
        tool["parameters"]["properties"].get("schema_definition").is_none()
            && !tool["parameters"]["required"].as_array().is_some_and(|r| r.contains(&json!("schema_definition")))
    });
}

#[laravel::test(app = helpers::app)]
async fn web_search_tool_sends_type_web_search(_app: Application) {
    let http = client::fake().with("*", fake_response("result"));

    prompt_with_tool(Arc::new(WebSearch::new()), "Search the web").await;

    http.assert_sent(|request| tool_of_type(request, "web_search").is_some());
}

#[laravel::test(app = helpers::app)]
async fn web_search_tool_sends_allowed_domains(_app: Application) {
    let http = client::fake().with("*", fake_response("result"));

    prompt_with_tool(Arc::new(WebSearch::new().allow(["example.com", "docs.example.com"])), "Search").await;

    http.assert_sent(|request| {
        tool_of_type(request, "web_search").is_some_and(|tool| tool["allowed_domains"] == json!(["example.com", "docs.example.com"]))
    });
}

#[laravel::test(app = helpers::app)]
async fn web_search_tool_forwards_xai_provider_options_into_the_tool_payload(_app: Application) {
    let http = client::fake().with("*", fake_response("result"));

    let search = WebSearch::new().with_provider_options(json!({
        "excluded_domains": ["spam.example.com"],
        "enable_image_understanding": true,
        "enable_image_search": true,
    }));
    prompt_with_tool(Arc::new(search), "Search").await;

    http.assert_sent(|request| {
        tool_of_type(request, "web_search").is_some_and(|tool| {
            tool["excluded_domains"] == json!(["spam.example.com"]) && tool["enable_image_understanding"] == true && tool["enable_image_search"] == true
        })
    });
}

#[laravel::test(app = helpers::app)]
async fn file_search_tool_sends_file_search_with_vector_store_ids(_app: Application) {
    let http = client::fake().with("*", fake_response("result"));

    prompt_with_tool(Arc::new(FileSearch::new(["collection-id"])), "Search my docs").await;

    http.assert_sent(|request| tool_of_type(request, "file_search").is_some_and(|tool| tool["vector_store_ids"] == json!(["collection-id"])));
}

#[laravel::test(app = helpers::app)]
async fn file_search_metadata_filters_throw_an_exception(_app: Application) {
    let http = client::fake().with("*", fake_response("result"));

    let search = FileSearch::new(["collection-id"]).r#where([("company", json!("laravel"))]);
    let error = agent().with_tools([Arc::new(search) as Arc<dyn Tool>]).prompt("Search my docs").provider("xai").await.unwrap_err();

    assert!(
        matches!(&error, Error::InvalidArgument(message) if message == "xAI does not support file search metadata filters."),
        "{error:?}"
    );
    http.assert_nothing_sent();
}

#[laravel::test(app = helpers::app)]
async fn file_search_tool_forwards_xai_provider_options_into_the_tool_payload(_app: Application) {
    let http = client::fake().with("*", fake_response("result"));

    prompt_with_tool(Arc::new(FileSearch::new(["collection-id"]).with_provider_options(json!({"max_num_results": 5}))), "Search my docs").await;

    http.assert_sent(|request| tool_of_type(request, "file_search").is_some_and(|tool| tool["max_num_results"] == 5));
}

#[laravel::test(app = helpers::app)]
async fn code_execution_tool_sends_type_code_interpreter(_app: Application) {
    let http = client::fake().with("*", fake_response("result"));

    prompt_with_tool(Arc::new(CodeExecution::new()), "Run some code").await;

    http.assert_sent(|request| tool_of_type(request, "code_interpreter").is_some());
}

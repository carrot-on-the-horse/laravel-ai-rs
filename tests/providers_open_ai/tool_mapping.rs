//! Ported from tests/Feature/Providers/OpenAi/ToolMappingTest.php.

use std::sync::Arc;

use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::provider_tools::{CodeExecution, WebSearch};
use laravel_ai_rs::{Lab, Promptable, Tool, agent};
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

/// The first tool entry of the given type in the request.
fn tool_of_type(request: &Request, ty: &str) -> Option<Value> {
    body(request)["tools"].as_array()?.iter().find(|t| t["type"] == ty).cloned()
}

async fn prompt_with_provider_tool(tool: impl Tool, text: &str) {
    prompt_with_tool(Arc::new(tool), text).await;
}

#[laravel::test(app = openai::app)]
async fn web_search_tool_sends_type_web_search(_app: Application) {
    let http = client::fake().with("*", fake_response("result"));

    prompt_with_provider_tool(WebSearch::new(), "Search the web").await;

    http.assert_sent(|request| tool_of_type(request, "web_search").is_some());
}

#[laravel::test(app = openai::app)]
async fn web_search_tool_omits_openai_specific_options_by_default(_app: Application) {
    let http = client::fake().with("*", fake_response("result"));

    prompt_with_provider_tool(WebSearch::new(), "Search the web").await;

    http.assert_sent(|request| tool_of_type(request, "web_search").is_some_and(|tool| tool.get("external_web_access").is_none()));
}

#[laravel::test(app = openai::app)]
async fn web_search_tool_forwards_openai_provider_options_into_the_tool_payload(_app: Application) {
    let http = client::fake().with("*", fake_response("result"));

    let search = WebSearch::new().with_provider_options(json!({"external_web_access": false, "search_context_size": "high"}));
    prompt_with_provider_tool(search, "Search").await;

    http.assert_sent(|request| {
        tool_of_type(request, "web_search")
            .is_some_and(|tool| tool["external_web_access"] == false && tool["search_context_size"] == "high")
    });
}

#[laravel::test(app = openai::app)]
async fn web_search_tool_ignores_provider_options_keyed_to_another_provider(_app: Application) {
    let http = client::fake().with("*", fake_response("result"));

    let search = WebSearch::new().with_provider_options_using(|provider| {
        if provider == Lab::Anthropic.as_str() { json!({"external_web_access": false}) } else { json!({}) }
    });
    prompt_with_provider_tool(search, "Search").await;

    http.assert_sent(|request| tool_of_type(request, "web_search").is_some_and(|tool| tool.get("external_web_access").is_none()));
}

#[laravel::test(app = openai::app)]
async fn web_search_tool_sends_allowed_domains_filter(_app: Application) {
    let http = client::fake().with("*", fake_response("result"));

    prompt_with_provider_tool(WebSearch::new().allow(["example.com", "docs.example.com"]), "Search").await;

    http.assert_sent(|request| {
        tool_of_type(request, "web_search")
            .is_some_and(|tool| tool["filters"]["allowed_domains"] == json!(["example.com", "docs.example.com"]))
    });
}

#[laravel::test(app = openai::app)]
async fn web_search_tool_sends_blocked_domains_via_provider_options(_app: Application) {
    let http = client::fake().with("*", fake_response("result"));

    let search = WebSearch::new().with_provider_options(json!({"filters": {"blocked_domains": ["spam.com", "ads.example.com"]}}));
    prompt_with_provider_tool(search, "Search").await;

    http.assert_sent(|request| {
        tool_of_type(request, "web_search")
            .is_some_and(|tool| tool["filters"]["blocked_domains"] == json!(["spam.com", "ads.example.com"]))
    });
}

#[laravel::test(app = openai::app)]
async fn web_search_tool_merges_allow_with_blocked_domains_provider_option(_app: Application) {
    let http = client::fake().with("*", fake_response("result"));

    let search = WebSearch::new().allow(["good.com"]).with_provider_options(json!({"filters": {"blocked_domains": ["bad.com"]}}));
    prompt_with_provider_tool(search, "Search").await;

    http.assert_sent(|request| {
        tool_of_type(request, "web_search").is_some_and(|tool| {
            tool["filters"]["allowed_domains"] == json!(["good.com"]) && tool["filters"]["blocked_domains"] == json!(["bad.com"])
        })
    });
}

#[laravel::test(app = openai::app)]
async fn web_search_tool_omits_filters_when_no_domains_configured(_app: Application) {
    let http = client::fake().with("*", fake_response("result"));

    prompt_with_provider_tool(WebSearch::new(), "Search").await;

    http.assert_sent(|request| tool_of_type(request, "web_search").is_some_and(|tool| tool.get("filters").is_none()));
}

#[laravel::test(app = openai::app)]
async fn web_search_tool_sends_user_location_when_location_is_set(_app: Application) {
    let http = client::fake().with("*", fake_response("result"));

    prompt_with_provider_tool(WebSearch::new().location(Some("Warsaw"), None, Some("PL")), "Search").await;

    http.assert_sent(|request| {
        tool_of_type(request, "web_search").is_some_and(|tool| {
            tool["user_location"]["type"] == "approximate"
                && tool["user_location"]["city"] == "Warsaw"
                && tool["user_location"]["country"] == "PL"
        })
    });
}

#[laravel::test(app = openai::app)]
async fn web_search_tool_omits_user_location_when_no_location_set(_app: Application) {
    let http = client::fake().with("*", fake_response("result"));

    prompt_with_provider_tool(WebSearch::new(), "Search").await;

    http.assert_sent(|request| tool_of_type(request, "web_search").is_some_and(|tool| tool.get("user_location").is_none()));
}

#[laravel::test(app = openai::app)]
async fn code_execution_tool_sends_type_code_interpreter_with_auto_container(_app: Application) {
    let http = client::fake().with("*", fake_response("result"));

    prompt_with_provider_tool(CodeExecution::new(), "Run some code").await;

    http.assert_sent(|request| tool_of_type(request, "code_interpreter").is_some_and(|tool| tool["container"] == json!({"type": "auto"})));
}

#[laravel::test(app = openai::app)]
async fn code_execution_tool_provider_options_may_override_the_container(_app: Application) {
    let http = client::fake().with("*", fake_response("result"));

    let execution = CodeExecution::new().with_provider_options(json!({"container": {"type": "auto", "file_ids": ["file_123"]}}));
    prompt_with_provider_tool(execution, "Run some code").await;

    http.assert_sent(|request| {
        tool_of_type(request, "code_interpreter").is_some_and(|tool| tool["container"]["file_ids"] == json!(["file_123"]))
    });
}

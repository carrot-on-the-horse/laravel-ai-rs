//! Ported from tests/Feature/Providers/AzureOpenAi/ToolMappingTest.php.

use std::sync::Arc;

use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::provider_tools::{CodeExecution, ToolSearch, WebSearch};
use laravel_ai_rs::{Lab, Promptable, Tool, agent};
use serde_json::{Value, json};

use crate::common::tools::{DeferredTool, FixedNumberGenerator, NamedTool, RandomNumberGenerator};
use crate::helpers::{self, PROVIDER, body, fake_azure_response};

fn tools(request: &Request) -> Vec<Value> {
    body(request)["tools"].as_array().cloned().unwrap_or_default()
}

/// The first tool entry of the given type in the request.
fn tool_of_type(request: &Request, ty: &str) -> Option<Value> {
    tools(request).into_iter().find(|t| t["type"] == ty)
}

async fn prompt_with_tool(tool: Arc<dyn Tool>, text: &str) {
    agent().with_tools([tool]).prompt(text).provider(PROVIDER).await.unwrap();
}

async fn web_search_tool(search: WebSearch) -> Value {
    let http = client::fake().with("*", fake_azure_response("result"));
    prompt_with_tool(Arc::new(search), "Search").await;
    tool_of_type(&http.sent()[0], "web_search").expect("a web_search tool")
}

#[laravel::test(app = helpers::app)]
async fn tool_with_parameters_includes_schema_without_strict_mode(_app: Application) {
    let http = client::fake().with("*", fake_azure_response("42"));

    prompt_with_tool(Arc::new(RandomNumberGenerator::default()), "Give me a random number").await;

    http.assert_sent(|request| {
        let tool = tool_of_type(request, "function").unwrap_or_default();
        let parameters = &tool["parameters"];
        let required = parameters["required"].as_array().cloned().unwrap_or_default();
        tool.get("strict").is_none()
            && parameters["type"] == "object"
            && parameters["properties"].get("min").is_some()
            && parameters["properties"].get("max").is_some()
            && required.contains(&json!("min"))
            && required.contains(&json!("max"))
            && parameters.get("additionalProperties").is_none()
    });
}

#[laravel::test(app = helpers::app)]
async fn tool_with_a_name_method_emits_the_declared_name(_app: Application) {
    let http = client::fake().with("*", fake_azure_response("ok"));

    prompt_with_tool(Arc::new(NamedTool::new("my_custom_tool")), "Hi").await;

    http.assert_sent(|request| tools(request).iter().any(|t| t["name"] == "my_custom_tool"));
}

#[laravel::test(app = helpers::app)]
async fn tool_with_empty_schema_omits_parameters_key(_app: Application) {
    let http = client::fake().with("*", fake_azure_response("72019"));

    prompt_with_tool(Arc::new(FixedNumberGenerator::default()), "Give me a random number").await;

    http.assert_sent(|request| {
        let tool = tool_of_type(request, "function").unwrap_or_default();
        tool.get("strict").is_none() && tool.get("parameters").is_none()
    });
}

#[laravel::test(app = helpers::app)]
async fn web_search_tool_sends_type_web_search(_app: Application) {
    let http = client::fake().with("*", fake_azure_response("result"));

    prompt_with_tool(Arc::new(WebSearch::new()), "Search the web").await;

    http.assert_sent(|request| tool_of_type(request, "web_search").is_some());
}

#[laravel::test(app = helpers::app)]
async fn web_search_tool_omits_azure_specific_options_by_default(_app: Application) {
    assert!(web_search_tool(WebSearch::new()).await.get("external_web_access").is_none());
}

#[laravel::test(app = helpers::app)]
async fn web_search_tool_forwards_azure_provider_options_into_the_tool_payload(_app: Application) {
    let tool = web_search_tool(WebSearch::new().with_provider_options(json!({"external_web_access": false, "search_context_size": "high"}))).await;

    assert_eq!(tool["external_web_access"], false);
    assert_eq!(tool["search_context_size"], "high");
}

#[laravel::test(app = helpers::app)]
async fn web_search_tool_ignores_provider_options_keyed_to_another_provider(_app: Application) {
    let search = WebSearch::new().with_provider_options_using(|provider| {
        if provider == Lab::Anthropic.as_str() { json!({"external_web_access": false}) } else { json!({}) }
    });

    assert!(web_search_tool(search).await.get("external_web_access").is_none());
}

#[laravel::test(app = helpers::app)]
async fn web_search_tool_sends_allowed_domains_filter(_app: Application) {
    let tool = web_search_tool(WebSearch::new().allow(["example.com", "docs.example.com"])).await;

    assert_eq!(tool["filters"]["allowed_domains"], json!(["example.com", "docs.example.com"]));
}

#[laravel::test(app = helpers::app)]
async fn web_search_tool_sends_blocked_domains_via_provider_options(_app: Application) {
    let tool = web_search_tool(WebSearch::new().with_provider_options(json!({"filters": {"blocked_domains": ["spam.com", "ads.example.com"]}}))).await;

    assert_eq!(tool["filters"]["blocked_domains"], json!(["spam.com", "ads.example.com"]));
}

#[laravel::test(app = helpers::app)]
async fn web_search_tool_merges_allow_with_blocked_domains_provider_option(_app: Application) {
    let tool =
        web_search_tool(WebSearch::new().allow(["good.com"]).with_provider_options(json!({"filters": {"blocked_domains": ["bad.com"]}}))).await;

    assert_eq!(tool["filters"]["allowed_domains"], json!(["good.com"]));
    assert_eq!(tool["filters"]["blocked_domains"], json!(["bad.com"]));
}

#[laravel::test(app = helpers::app)]
async fn web_search_tool_omits_filters_when_no_domains_configured(_app: Application) {
    assert!(web_search_tool(WebSearch::new()).await.get("filters").is_none());
}

#[laravel::test(app = helpers::app)]
async fn web_search_tool_sends_user_location_when_location_is_set(_app: Application) {
    let tool = web_search_tool(WebSearch::new().location(Some("Warsaw"), None, Some("PL"))).await;

    assert_eq!(tool["user_location"]["type"], "approximate");
    assert_eq!(tool["user_location"]["city"], "Warsaw");
    assert_eq!(tool["user_location"]["country"], "PL");
}

#[laravel::test(app = helpers::app)]
async fn web_search_tool_omits_user_location_when_no_location_set(_app: Application) {
    assert!(web_search_tool(WebSearch::new()).await.get("user_location").is_none());
}

#[laravel::test(app = helpers::app)]
async fn code_execution_tool_sends_type_code_interpreter_with_auto_container(_app: Application) {
    let http = client::fake().with("*", fake_azure_response("result"));

    prompt_with_tool(Arc::new(CodeExecution::new()), "Run some code").await;

    http.assert_sent(|request| tool_of_type(request, "code_interpreter").is_some_and(|tool| tool["container"] == json!({"type": "auto"})));
}

#[laravel::test(app = helpers::app)]
async fn tool_search_emits_a_tool_search_entry_with_azure_options_and_defers_its_nested_tools(_app: Application) {
    let http = client::fake().with("*", fake_azure_response("ok"));

    let search = ToolSearch::new([Arc::new(DeferredTool) as Arc<dyn Tool>])
        .with_provider_options_using(|lab| if lab == Lab::Azure.as_str() { json!({"execution": "client"}) } else { json!({}) });
    prompt_with_tool(Arc::new(search), "Hi").await;

    http.assert_sent(|request| {
        let tools = tools(request);
        tools.iter().find(|t| t["type"] == "tool_search") == Some(&json!({"type": "tool_search", "execution": "client"}))
            && tools.iter().find(|t| t["name"] == "DeferredTool").is_some_and(|t| t["defer_loading"] == true)
    });
}

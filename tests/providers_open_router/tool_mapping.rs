//! Ported from tests/Feature/Providers/OpenRouter/ToolMappingTest.php.

use std::sync::Arc;

use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::provider_tools::{WebFetch, WebSearch};
use laravel_ai_rs::{Promptable, Tool, agent};
use serde_json::{Value, json};

use crate::common::tools::{FixedNumberGenerator, NamedTool, NonStrictTool, RandomNumberGenerator};
use crate::helpers::{self, body, fake_response};

fn tools(request: &Request) -> Vec<Value> {
    body(request)["tools"].as_array().cloned().unwrap_or_default()
}

/// The first tool of the given type in the request.
fn tool_of_type(request: &Request, kind: &str) -> Option<Value> {
    tools(request).into_iter().find(|t| t["type"] == kind)
}

/// The `function` of the first function tool in the request.
fn function(request: &Request) -> Value {
    tool_of_type(request, "function").map(|t| t["function"].clone()).unwrap_or_default()
}

async fn prompt_with(tools: Vec<Arc<dyn Tool>>, text: &str) -> client::HttpFake {
    let http = client::fake().with("*", fake_response(text));
    agent().with_tools(tools).prompt("Give me a random number").provider("openrouter").await.unwrap();
    http
}

#[laravel::test(app = helpers::app)]
async fn tool_with_parameters_includes_correct_schema(_app: Application) {
    let http = prompt_with(vec![Arc::new(RandomNumberGenerator::default())], "42").await;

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
    let http = prompt_with(vec![Arc::new(FixedNumberGenerator::default())], "72019").await;

    http.assert_sent(|request| {
        let function = function(request);
        let parameters = &function["parameters"];
        function.get("parameters").is_some()
            && parameters["type"] == "object"
            && parameters["properties"] == json!({})
            && parameters["required"] == json!([])
            && parameters["additionalProperties"] == false
    });
}

#[laravel::test(app = helpers::app)]
async fn tool_parameters_are_not_wrapped_in_schema_definition(_app: Application) {
    let http = prompt_with(vec![Arc::new(RandomNumberGenerator::default())], "done").await;

    http.assert_sent(|request| {
        let parameters = &function(request)["parameters"];
        parameters["properties"].get("schema_definition").is_none()
            && !parameters["required"].as_array().into_iter().flatten().any(|r| r == "schema_definition")
    });
}

#[laravel::test(app = helpers::app)]
async fn web_fetch_tool_is_sent_as_openrouter_web_fetch_type(_app: Application) {
    let http = prompt_with(vec![Arc::new(WebFetch::new())], "done").await;

    http.assert_sent(|request| tool_of_type(request, "openrouter:web_fetch").is_some_and(|tool| tool.get("parameters").is_none()));
}

#[laravel::test(app = helpers::app)]
async fn web_fetch_tool_sends_max_uses_when_maxsearches_is_set(_app: Application) {
    let http = prompt_with(vec![Arc::new(WebFetch::new().max(5))], "done").await;

    http.assert_sent(|request| tool_of_type(request, "openrouter:web_fetch").is_some_and(|tool| tool["parameters"]["max_uses"] == 5));
}

#[laravel::test(app = helpers::app)]
async fn web_fetch_tool_sends_allowed_domains(_app: Application) {
    let http = prompt_with(vec![Arc::new(WebFetch::new().allow(["example.com", "laravel.com"]))], "done").await;

    http.assert_sent(|request| {
        tool_of_type(request, "openrouter:web_fetch").is_some_and(|tool| tool["parameters"]["allowed_domains"] == json!(["example.com", "laravel.com"]))
    });
}

#[laravel::test(app = helpers::app)]
async fn web_fetch_tool_forwards_provider_options_into_parameters(_app: Application) {
    let fetch = WebFetch::new().with_provider_options(json!({"engine": "exa", "max_content_tokens": 50000, "blocked_domains": ["private.example.com"]}));
    let http = prompt_with(vec![Arc::new(fetch)], "done").await;

    http.assert_sent(|request| {
        tool_of_type(request, "openrouter:web_fetch").is_some_and(|tool| {
            let parameters = &tool["parameters"];
            parameters["engine"] == "exa" && parameters["max_content_tokens"] == 50000 && parameters["blocked_domains"] == json!(["private.example.com"])
        })
    });
}

#[laravel::test(app = helpers::app)]
async fn web_fetch_and_web_search_can_be_used_together(_app: Application) {
    let http = prompt_with(vec![Arc::new(WebSearch::new()), Arc::new(WebFetch::new())], "done").await;

    http.assert_sent(|request| {
        let types: Vec<Value> = tools(request).iter().map(|t| t["type"].clone()).collect();
        types.contains(&json!("openrouter:web_search")) && types.contains(&json!("openrouter:web_fetch"))
    });
}

#[laravel::test(app = helpers::app)]
async fn web_search_tool_is_sent_as_openrouter_web_search_type(_app: Application) {
    let http = prompt_with(vec![Arc::new(WebSearch::new())], "done").await;

    http.assert_sent(|request| tool_of_type(request, "openrouter:web_search").is_some_and(|tool| tool.get("parameters").is_none()));
}

#[laravel::test(app = helpers::app)]
async fn web_search_tool_sends_max_uses_when_maxsearches_is_set(_app: Application) {
    let http = prompt_with(vec![Arc::new(WebSearch::new().max(5))], "done").await;

    http.assert_sent(|request| tool_of_type(request, "openrouter:web_search").is_some_and(|tool| tool["parameters"]["max_uses"] == 5));
}

#[laravel::test(app = helpers::app)]
async fn web_search_tool_forwards_max_results_through_provider_options(_app: Application) {
    let http = prompt_with(vec![Arc::new(WebSearch::new().max(3).with_provider_options(json!({"max_results": 10})))], "done").await;

    http.assert_sent(|request| {
        tool_of_type(request, "openrouter:web_search")
            .is_some_and(|tool| tool["parameters"]["max_uses"] == 3 && tool["parameters"]["max_results"] == 10)
    });
}

#[laravel::test(app = helpers::app)]
async fn web_search_tool_sends_allowed_domains(_app: Application) {
    let http = prompt_with(vec![Arc::new(WebSearch::new().allow(["example.com", "laravel.com"]))], "done").await;

    http.assert_sent(|request| {
        tool_of_type(request, "openrouter:web_search").is_some_and(|tool| tool["parameters"]["allowed_domains"] == json!(["example.com", "laravel.com"]))
    });
}

#[laravel::test(app = helpers::app)]
async fn web_search_tool_sends_user_location(_app: Application) {
    let http = prompt_with(vec![Arc::new(WebSearch::new().location(Some("San Francisco"), None, Some("US")))], "done").await;

    http.assert_sent(|request| {
        tool_of_type(request, "openrouter:web_search").is_some_and(|tool| {
            tool["parameters"]["user_location"] == json!({"type": "approximate", "city": "San Francisco", "country": "US"})
        })
    });
}

#[laravel::test(app = helpers::app)]
async fn web_search_tool_forwards_provider_options_into_parameters(_app: Application) {
    let search = WebSearch::new().with_provider_options(json!({
        "engine": "exa",
        "max_total_results": 20,
        "search_context_size": "medium",
        "excluded_domains": ["reddit.com"],
    }));
    let http = prompt_with(vec![Arc::new(search)], "done").await;

    http.assert_sent(|request| {
        tool_of_type(request, "openrouter:web_search").is_some_and(|tool| {
            let parameters = &tool["parameters"];
            parameters["engine"] == "exa"
                && parameters["max_total_results"] == 20
                && parameters["search_context_size"] == "medium"
                && parameters["excluded_domains"] == json!(["reddit.com"])
        })
    });
}

#[laravel::test(app = helpers::app)]
async fn tool_with_a_name_method_emits_the_declared_name(_app: Application) {
    let http = prompt_with(vec![Arc::new(NamedTool::new("my_custom_tool"))], "ok").await;

    http.assert_sent(|request| tools(request).iter().any(|t| t["function"]["name"] == "my_custom_tool"));
}

/// The `function` of the named function tool in the request.
fn named_function(request: &Request, name: &str) -> Value {
    tools(request).into_iter().find(|t| t["function"]["name"] == name).map(|t| t["function"].clone()).unwrap_or_default()
}

#[laravel::test(app = helpers::app)]
async fn tool_with_strict_attribute_sends_strict_true(_app: Application) {
    let http = prompt_with(vec![Arc::new(RandomNumberGenerator::default())], "42").await;

    http.assert_sent(|request| {
        named_function(request, "RandomNumberGenerator")
            == json!({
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
    });
}

#[laravel::test(app = helpers::app)]
async fn tool_without_strict_attribute_omits_strict(_app: Application) {
    let http = prompt_with(vec![Arc::new(NonStrictTool)], "ok").await;

    http.assert_sent(|request| named_function(request, "NonStrictTool").get("strict").is_none());
}

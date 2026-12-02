//! Ported from tests/Feature/Providers/Anthropic/ToolMappingTest.php.

use std::sync::Arc;

use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::json_schema::{JsonSchema, Type};
use laravel_ai_rs::provider_tools::{CodeExecution, WebFetch, WebSearch};
use laravel_ai_rs::tool::{ToolError, ToolRequest};
use laravel_ai_rs::{Promptable, Tool, agent};
use serde_json::{Value, json};

use crate::common::agents::ToolUsingAgent;
use crate::common::anthropic::{self, body, collect_stream_events, message_delta, message_start, sse_response, text_response};
use crate::common::tools::{NamedTool, NonStrictTool};

fn tool_named(request: &Request, name: &str) -> Option<Value> {
    body(request)["tools"].as_array().and_then(|tools| tools.iter().find(|t| t["name"] == name).cloned())
}

async fn prompt_with_tool(tool: Arc<dyn Tool>, text: &str) {
    agent().with_tools([tool]).prompt(text).provider("anthropic").await.unwrap();
}

/// `anthropicStrictOrderTool()`.
struct StrictOrderTool;

#[async_trait::async_trait]
impl Tool for StrictOrderTool {
    fn description(&self) -> String {
        "Orders a number of items.".into()
    }

    fn schema(&self) -> Vec<(String, Type)> {
        vec![("quantity".into(), JsonSchema::integer().min(1).required()), ("note".into(), JsonSchema::string())]
    }

    fn strict(&self) -> bool {
        true
    }

    async fn handle(&self, _request: ToolRequest) -> Result<String, ToolError> {
        Ok("ok".into())
    }
}

#[laravel::test(app = anthropic::app)]
async fn tool_parameters_are_not_wrapped_in_schema_definition(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("The number is 42"));

    ToolUsingAgent::fixed().prompt("Generate a number").provider("anthropic").await.unwrap();

    http.assert_sent(|request| {
        tool_named(request, "FixedNumberGenerator").is_some_and(|tool| {
            tool["input_schema"]["type"] == "object" && tool["input_schema"]["properties"].get("schema_definition").is_none()
        })
    });
}

#[laravel::test(app = anthropic::app)]
async fn tool_with_a_name_method_emits_the_declared_name(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("ok"));

    prompt_with_tool(Arc::new(NamedTool::new("aliased_tool")), "Search").await;

    http.assert_sent(|request| tool_named(request, "aliased_tool").is_some());
}

#[laravel::test(app = anthropic::app)]
async fn streamed_requests_stream_function_tool_input_eagerly_but_leave_provider_tools_alone(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", sse_response(&[message_start(), message_delta("end_turn", 1, None)]));

    collect_stream_events(agent().with_tools([Arc::new(NonStrictTool) as Arc<dyn Tool>, Arc::new(WebSearch::new())])).await.unwrap();

    http.assert_sent(|request| {
        tool_named(request, "NonStrictTool").is_some_and(|tool| tool["eager_input_streaming"] == true)
            && tool_named(request, "web_search").is_some_and(|tool| tool.get("eager_input_streaming").is_none())
    });
}

#[laravel::test(app = anthropic::app)]
async fn tool_with_strict_attribute_sends_strict_true(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("ok"));

    prompt_with_tool(Arc::new(StrictOrderTool), "Order two").await;

    http.assert_sent(|request| {
        let tool = &body(request)["tools"][0];
        tool["strict"] == true && tool["input_schema"]["additionalProperties"] == false && tool["input_schema"]["required"] == json!(["quantity"])
    });
}

#[laravel::test(app = anthropic::app)]
async fn tool_without_strict_attribute_omits_strict(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("ok"));

    prompt_with_tool(Arc::new(NonStrictTool), "Hi").await;

    http.assert_sent(|request| {
        tool_named(request, "NonStrictTool")
            .is_some_and(|tool| tool.get("strict").is_none() && tool["input_schema"].get("additionalProperties").is_none())
    });
}

#[laravel::test(app = anthropic::app)]
async fn strict_tool_schemas_drop_keywords_anthropic_strict_mode_rejects(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("ok"));

    prompt_with_tool(Arc::new(StrictOrderTool), "Order two").await;

    http.assert_sent(|request| {
        let quantity = &body(request)["tools"][0]["input_schema"]["properties"]["quantity"];
        quantity.get("minimum").is_none() && quantity["description"].as_str().unwrap_or_default().contains("Must be at least 1.")
    });
}

#[laravel::test]
async fn strict_tools_are_sent_as_regular_tools_when_native_structured_output_is_disabled() {
    let app = anthropic::app_with(|settings| {
        settings.insert("use_native_structured_output".into(), false.into());
    });
    app.scope(async || {
        let http = client::fake().with("api.anthropic.com/*", text_response("ok"));

        prompt_with_tool(Arc::new(StrictOrderTool), "Order two").await;

        http.assert_sent(|request| {
            let tool = &body(request)["tools"][0];
            tool.get("strict").is_none()
                && tool["input_schema"].get("additionalProperties").is_none()
                && tool["input_schema"]["properties"]["quantity"]["minimum"] == 1
        });
    })
    .await;
}

#[laravel::test(app = anthropic::app)]
async fn web_search_tool_sends_allowed_domains(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("ok"));

    prompt_with_tool(Arc::new(WebSearch::new().allow(["laravel.com", "php.net"])), "Search").await;

    http.assert_sent(|request| tool_named(request, "web_search").is_some_and(|tool| tool["allowed_domains"] == json!(["laravel.com", "php.net"])));
}

#[laravel::test(app = anthropic::app)]
async fn web_search_tool_forwards_anthropic_provider_options_into_the_tool_payload(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("ok"));

    prompt_with_tool(Arc::new(WebSearch::new().with_provider_options(json!({"blocked_domains": ["spam.com"]}))), "Search").await;

    http.assert_sent(|request| tool_named(request, "web_search").is_some_and(|tool| tool["blocked_domains"] == json!(["spam.com"])));
}

#[laravel::test(app = anthropic::app)]
async fn web_search_tool_sends_user_location_when_location_is_set(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("ok"));

    prompt_with_tool(Arc::new(WebSearch::new().location(Some("Warsaw"), None, Some("PL"))), "Search").await;

    http.assert_sent(|request| {
        tool_named(request, "web_search").is_some_and(|tool| {
            let location = &tool["user_location"];
            location["type"] == "approximate" && location["city"] == "Warsaw" && location["country"] == "PL"
        })
    });
}

#[laravel::test(app = anthropic::app)]
async fn web_search_tool_omits_user_location_when_no_location_set(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("ok"));

    prompt_with_tool(Arc::new(WebSearch::new()), "Search").await;

    http.assert_sent(|request| tool_named(request, "web_search").is_some_and(|tool| tool.get("user_location").is_none()));
}

#[laravel::test(app = anthropic::app)]
async fn web_fetch_tool_sends_allowed_domains(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("ok"));

    prompt_with_tool(Arc::new(WebFetch::new().allow(["laravel.com", "php.net"])), "Fetch").await;

    http.assert_sent(|request| {
        tool_named(request, "web_fetch")
            .is_some_and(|tool| tool["type"] == "web_fetch_20250910" && tool["allowed_domains"] == json!(["laravel.com", "php.net"]))
    });
}

#[laravel::test(app = anthropic::app)]
async fn web_fetch_tool_omits_max_uses_when_none_is_set(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("ok"));

    prompt_with_tool(Arc::new(WebFetch::new()), "Fetch").await;

    http.assert_sent(|request| tool_named(request, "web_fetch").is_some_and(|tool| tool.get("max_uses").is_none()));
}

#[laravel::test(app = anthropic::app)]
async fn web_fetch_tool_forwards_provider_options(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("ok"));

    let fetch = WebFetch::new().with_provider_options(json!({"citations": {"enabled": true}, "max_content_tokens": 50000}));
    prompt_with_tool(Arc::new(fetch), "Fetch").await;

    http.assert_sent(|request| {
        tool_named(request, "web_fetch").is_some_and(|tool| tool["citations"]["enabled"] == true && tool["max_content_tokens"] == 50000)
    });
}

fn message_response(id: &str, content: Value) -> client::FakeResponse {
    client::response().json(json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": content,
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }))
}

#[laravel::test(app = anthropic::app)]
async fn web_fetch_tool_result_surfaces_the_fetched_url_as_a_citation(_app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        message_response(
            "msg_fetch_1",
            json!([
                {"type": "text", "text": "I'll fetch that."},
                {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_fetch", "input": {"url": "https://example.com/article"}},
                {
                    "type": "web_fetch_tool_result",
                    "tool_use_id": "srvtoolu_1",
                    "content": {
                        "type": "web_fetch_result",
                        "url": "https://example.com/article",
                        "content": {
                            "type": "document",
                            "source": {"type": "text", "media_type": "text/plain", "data": "Full text."},
                            "title": "Article Title",
                            "citations": {"enabled": true},
                        },
                        "retrieved_at": "2026-08-17T10:30:00Z",
                    },
                },
                {"type": "text", "text": "The article argues X."},
            ]),
        ),
    );

    let fetch = WebFetch::new().with_provider_options(json!({"citations": {"enabled": true}}));
    let response = agent().with_tools([Arc::new(fetch) as Arc<dyn Tool>]).prompt("Fetch it").provider("anthropic").await.unwrap();

    let citations = &response.meta.citations;
    assert_eq!(citations.len(), 1);
    assert_eq!(citations[0].url, "https://example.com/article");
    assert_eq!(citations[0].title.as_deref(), Some("Article Title"));
}

#[laravel::test(app = anthropic::app)]
async fn web_fetch_tool_result_skips_citations_for_a_failed_fetch(_app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        message_response(
            "msg_fetch_2",
            json!([
                {
                    "type": "web_fetch_tool_result",
                    "tool_use_id": "srvtoolu_1",
                    "content": {"type": "web_fetch_tool_result_error", "error_code": "url_not_accessible"},
                },
                {"type": "text", "text": "I couldn't reach that page."},
            ]),
        ),
    );

    let response = agent().with_tools([Arc::new(WebFetch::new()) as Arc<dyn Tool>]).prompt("Fetch it").provider("anthropic").await.unwrap();

    assert!(response.meta.citations.is_empty());
}

#[laravel::test(app = anthropic::app)]
async fn web_search_reports_only_the_sources_the_answer_cites(_app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        message_response(
            "msg_search_1",
            json!([
                {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "latest laravel version"}},
                {
                    "type": "web_search_tool_result",
                    "tool_use_id": "srvtoolu_1",
                    "content": [
                        {"type": "web_search_result", "url": "https://laravel.com/docs/releases", "title": "Release Notes", "encrypted_content": "abc", "page_age": null},
                        {"type": "web_search_result", "url": "https://laravel-news.com/laravel-13", "title": "Laravel 13", "encrypted_content": "def", "page_age": null},
                    ],
                },
                {
                    "type": "text",
                    "text": "The latest version is Laravel 13.",
                    "citations": [
                        {"type": "web_search_result_location", "url": "https://laravel-news.com/laravel-13", "title": "Laravel 13", "cited_text": "Laravel 13", "encrypted_index": "xyz"},
                    ],
                },
            ]),
        ),
    );

    let response = agent().with_tools([Arc::new(WebSearch::new()) as Arc<dyn Tool>]).prompt("Search it").provider("anthropic").await.unwrap();

    let cited: Vec<(String, Option<String>)> = response.meta.citations.iter().map(|c| (c.url.clone(), c.title.clone())).collect();
    assert_eq!(cited, [("https://laravel-news.com/laravel-13".to_string(), Some("Laravel 13".to_string()))]);
}

#[laravel::test(app = anthropic::app)]
async fn web_fetch_tool_forwards_a_custom_max_uses(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("ok"));

    prompt_with_tool(Arc::new(WebFetch::new().max(3)), "Fetch").await;

    http.assert_sent(|request| tool_named(request, "web_fetch").is_some_and(|tool| tool["max_uses"] == 3));
}

#[laravel::test(app = anthropic::app)]
async fn empty_schema_still_includes_input_schema_with_type_object(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("The number is 42"));

    ToolUsingAgent::fixed().prompt("Generate a number").provider("anthropic").await.unwrap();

    http.assert_sent(|request| {
        tool_named(request, "FixedNumberGenerator")
            .is_some_and(|tool| tool["input_schema"]["type"] == "object" && tool["input_schema"].get("properties").is_some())
    });
}

#[laravel::test(app = anthropic::app)]
async fn code_execution_tool_sends_dated_type_and_name(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("ok"));

    prompt_with_tool(Arc::new(CodeExecution::default()), "Run some code").await;

    http.assert_sent(|request| tool_named(request, "code_execution").is_some_and(|tool| tool["type"] == "code_execution_20260120"));
}

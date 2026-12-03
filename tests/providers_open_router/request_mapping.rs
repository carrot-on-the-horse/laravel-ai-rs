//! Ported from tests/Feature/Providers/OpenRouter/RequestMappingTest.php.

use std::sync::Arc;

use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Promptable, Tool, ToolChoice, agent};
use serde_json::{Value, json};

use crate::common::agents::{AssistantAgent, AttributeAgent, AttributeToolChoiceAgent, NestedStructuredAgent, StructuredAgent, ToolChoiceAgent};
use crate::common::streaming::collect_stream_events;
use crate::common::tools::RandomNumberGenerator;
use crate::helpers::{self, body, fake_response};

fn fake(text: &str) -> client::HttpFake {
    client::fake().with("*", fake_response(text))
}

fn fake_json(data: Value) -> client::HttpFake {
    client::fake().with("*", client::response().json(data))
}

fn messages(request: &Request) -> Vec<Value> {
    body(request)["messages"].as_array().cloned().unwrap_or_default()
}

fn system_content(request: &Request) -> Option<String> {
    messages(request).into_iter().find(|m| m["role"] == "system").map(|m| m["content"].as_str().unwrap_or_default().to_string())
}

#[laravel::test(app = helpers::app)]
async fn request_includes_model_and_messages(_app: Application) {
    let http = fake("Hello");

    agent().prompt("Hi there").provider("openrouter").model("anthropic/claude-sonnet-4.6").await.unwrap();

    http.assert_sent(|request| {
        let messages = messages(request);
        body(request)["model"] == "anthropic/claude-sonnet-4.6"
            && !messages.is_empty()
            && messages.iter().any(|m| m["role"] == "user" && m["content"] == "Hi there")
    });
}

#[laravel::test(app = helpers::app)]
async fn system_instructions_are_sent_as_system_message(_app: Application) {
    let http = fake("Hello");

    AssistantAgent.prompt("Hello").provider("openrouter").await.unwrap();

    http.assert_sent(|request| system_content(request).is_some_and(|c| c.contains("helpful assistant")));
}

#[laravel::test(app = helpers::app)]
async fn temperature_and_max_tokens_are_included_when_set_via_attributes(_app: Application) {
    let http = fake("Hello");

    AttributeAgent.prompt("Hello").provider("openrouter").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["temperature"] == 0.7 && body["max_tokens"] == 4096
    });
}

#[laravel::test(app = helpers::app)]
async fn temperature_and_max_tokens_are_excluded_when_not_set(_app: Application) {
    let http = fake("Hello");

    agent().prompt("Hello").provider("openrouter").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body.get("temperature").is_none() && body.get("max_tokens").is_none()
    });
}

#[laravel::test(app = helpers::app)]
async fn tools_include_tool_choice_auto(_app: Application) {
    let http = fake("42");

    agent().with_tools([Arc::new(RandomNumberGenerator::default()) as Arc<dyn Tool>]).prompt("Give me a number").provider("openrouter").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["tool_choice"] == "auto" && body["tools"].as_array().is_some_and(|tools| !tools.is_empty())
    });
}

#[laravel::test(app = helpers::app)]
async fn request_without_tools_excludes_tool_fields(_app: Application) {
    let http = fake("Hello");

    agent().prompt("Hello").provider("openrouter").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body.get("tools").is_none() && body.get("tool_choice").is_none()
    });
}

#[laravel::test(app = helpers::app)]
async fn required_tool_choice_forces_the_model_to_call_a_tool(_app: Application) {
    let http = fake("42");

    ToolChoiceAgent::new(ToolChoice::required()).prompt("Give me a number").provider("openrouter").await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == "required");
}

#[laravel::test(app = helpers::app)]
async fn required_tool_choice_can_be_set_via_attribute(_app: Application) {
    let http = fake("42");

    AttributeToolChoiceAgent.prompt("Give me a number").provider("openrouter").await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == "required");
}

#[laravel::test(app = helpers::app)]
async fn named_tool_choice_forces_a_specific_function(_app: Application) {
    let http = fake("42");

    ToolChoiceAgent::new(ToolChoice::tool("custom_named_tool")).prompt("Give me a number").provider("openrouter").await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == json!({"type": "function", "function": {"name": "custom_named_tool"}}));
}

#[laravel::test(app = helpers::app)]
async fn none_tool_choice_prevents_tool_calls(_app: Application) {
    let http = fake("Sure");

    ToolChoiceAgent::new(ToolChoice::none()).prompt("Just talk").provider("openrouter").await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == "none");
}

#[laravel::test(app = helpers::app)]
async fn request_without_schema_excludes_response_format(_app: Application) {
    let http = fake("Hello");

    agent().prompt("Hello").provider("openrouter").await.unwrap();

    http.assert_sent(|request| body(request).get("response_format").is_none());
}

#[laravel::test(app = helpers::app)]
async fn streaming_request_includes_stream_options(_app: Application) {
    let http = client::fake().with(
        "*",
        client::response().body(concat!(
            "data: {\"id\":\"chatcmpl-123\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hi\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl-123\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}\n\n",
            "data: [DONE]\n\n",
        )),
    );

    collect_stream_events(agent(), "openrouter").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["stream"] == true && body["stream_options"]["include_usage"] == true
    });
}

#[laravel::test(app = helpers::app)]
async fn request_sends_bearer_token_authorization(_app: Application) {
    let http = fake("Hello");

    agent().prompt("Hello").provider("openrouter").await.unwrap();

    http.assert_sent(|request| request.header("Authorization") == Some("Bearer test-key"));
}

#[laravel::test(app = helpers::app)]
async fn response_text_is_correctly_parsed(_app: Application) {
    let _http = fake("Laravel is great");

    let response = agent().prompt("Tell me about Laravel").provider("openrouter").await.unwrap();

    assert_eq!(response.text, "Laravel is great");
    assert_eq!(response.meta.provider.as_deref(), Some("openrouter"));
}

#[laravel::test(app = helpers::app)]
async fn response_usage_is_correctly_parsed(_app: Application) {
    let _http = fake_json(json!({
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "model": "anthropic/claude-sonnet-4.6",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }));

    let response = agent().prompt("Hello").provider("openrouter").await.unwrap();

    assert_eq!(response.usage.input_tokens, 10);
    assert_eq!(response.usage.output_tokens, 5);
}

#[laravel::test(app = helpers::app)]
async fn structured_output_includes_json_schema_response_format(_app: Application) {
    let http = fake(r#"{"symbol": "Au"}"#);

    StructuredAgent.prompt("What is the symbol for Gold?").provider("openrouter").await.unwrap();

    http.assert_sent(|request| {
        let format = &body(request)["response_format"];
        format["type"] == "json_schema"
            && format["json_schema"].get("name").is_some()
            && format["json_schema"].get("schema").is_some()
            && format["json_schema"]["strict"] == true
    });
}

#[laravel::test(app = helpers::app)]
async fn structured_output_without_strict_attribute_sends_strict_false_in_response_format(_app: Application) {
    let http = fake(r#"{"elements": []}"#);

    NestedStructuredAgent.prompt("List elements.").provider("openrouter").await.unwrap();

    http.assert_sent(|request| {
        let format = &body(request)["response_format"];
        format["type"] == "json_schema" && format["json_schema"]["strict"] == false
    });
}

#[laravel::test(app = helpers::app)]
async fn structured_response_is_correctly_parsed(_app: Application) {
    let _http = fake(r#"{"symbol": "Au"}"#);

    let response = StructuredAgent.prompt("What is the symbol for Gold?").provider("openrouter").await.unwrap();

    assert_eq!(response["symbol"], "Au");
}

fn with_attribution() -> Application {
    helpers::app_with(|settings| {
        settings.insert("http_referer".into(), "https://example.com".into());
        settings.insert("x_title".into(), "My App".into());
    })
}

#[laravel::test(app = with_attribution)]
async fn request_sends_http_referer_and_x_openrouter_title_headers_when_configured(_app: Application) {
    let http = fake("Hello");

    agent().prompt("Hello").provider("openrouter").await.unwrap();

    http.assert_sent(|request| request.header("HTTP-Referer") == Some("https://example.com") && request.header("X-OpenRouter-Title") == Some("My App"));
}

#[laravel::test(app = helpers::app)]
async fn response_usage_includes_cache_and_reasoning_tokens(_app: Application) {
    let _http = fake_json(json!({
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "model": "anthropic/claude-sonnet-4.6",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "prompt_tokens_details": {"cached_tokens": 20, "cache_write_tokens": 30},
            "completion_tokens_details": {"reasoning_tokens": 10},
        },
    }));

    let response = agent().prompt("Hello").provider("openrouter").await.unwrap();

    assert_eq!(response.usage.input_tokens, 100);
    assert_eq!(response.usage.output_tokens, 50);
    assert_eq!(response.usage.cache_read_input_tokens, Some(20));
    assert_eq!(response.usage.cache_write_input_tokens, Some(30));
    assert_eq!(response.usage.reasoning_tokens, Some(10));
}

fn annotated(content: &str, annotations: Value) -> Value {
    json!({
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "model": "anthropic/claude-sonnet-4.6",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content, "annotations": annotations}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    })
}

#[laravel::test(app = helpers::app)]
async fn web_search_citations_are_extracted_from_message_annotations(_app: Application) {
    let _http = fake_json(annotated(
        "Paris is the capital of France.",
        json!([
            {"type": "url_citation", "url_citation": {"url": "https://example.com/paris", "title": "Paris - Wikipedia", "start_index": 0, "end_index": 30}},
            {"type": "url_citation", "url_citation": {"url": "https://example.com/france", "title": "France - Wikipedia", "start_index": 31, "end_index": 50}},
        ]),
    ));

    let response = agent().prompt("What is the capital of France?").provider("openrouter").await.unwrap();

    let citations = &response.meta.citations;
    assert_eq!(citations.len(), 2);
    assert_eq!(citations[0].url, "https://example.com/paris");
    assert_eq!(citations[0].title.as_deref(), Some("Paris - Wikipedia"));
    assert_eq!(citations[0].start_index, Some(0));
    assert_eq!(citations[0].end_index, Some(30));
    assert_eq!(citations[1].url, "https://example.com/france");
    assert_eq!(citations[1].title.as_deref(), Some("France - Wikipedia"));
    assert_eq!(citations[1].start_index, Some(31));
    assert_eq!(citations[1].end_index, Some(50));
}

#[laravel::test(app = helpers::app)]
async fn web_search_citations_omit_span_indices_when_not_provided(_app: Application) {
    let _http = fake_json(annotated(
        "Some answer.",
        json!([{"type": "url_citation", "url_citation": {"url": "https://example.com/source", "title": "Source"}}]),
    ));

    let response = agent().prompt("Question").provider("openrouter").await.unwrap();

    let citations = &response.meta.citations;
    assert_eq!(citations.len(), 1);
    assert_eq!(citations[0].url, "https://example.com/source");
    assert_eq!(citations[0].start_index, None);
    assert_eq!(citations[0].end_index, None);
}

#[laravel::test(app = helpers::app)]
async fn response_with_no_annotations_has_empty_citations_collection(_app: Application) {
    let _http = fake("Hello");

    let response = agent().prompt("Hi").provider("openrouter").await.unwrap();

    assert!(response.meta.citations.is_empty());
}

#[laravel::test(app = helpers::app)]
async fn request_body_does_not_escape_forward_slashes(_app: Application) {
    let http = fake("Hello");

    agent()
        .prompt("Read this")
        .attachments([laravel_ai_rs::files::Document::from_string("%PDF-1.7", Some("application/pdf"))])
        .provider("openrouter")
        .await
        .unwrap();

    http.assert_sent(|request| {
        let body = String::from_utf8_lossy(request.body());
        body.contains("data:application/pdf;base64,") && !body.contains("\\/")
    });
}

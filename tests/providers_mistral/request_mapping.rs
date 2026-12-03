//! Ported from tests/Feature/Providers/Mistral/RequestMappingTest.php.

use std::sync::Arc;

use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Agent, Promptable, Tool, ToolChoice, agent};
use serde_json::{Value, json};

use crate::common::agents::{AssistantAgent, AttributeAgent, AttributeToolChoiceAgent, NestedStructuredAgent, StructuredAgent, ToolChoiceAgent};
use crate::common::tools::RandomNumberGenerator;
use crate::{app, body, text_response};

/// `fakeStructuredResponse()`.
fn structured_response(json: &str) -> FakeResponse {
    text_response(json)
}

/// Prompts the agent on Mistral against the given response and returns the one request sent.
async fn sent_for(agent: impl Agent, prompt: &str, response: FakeResponse) -> Request {
    let http = client::fake().with("*", response);
    agent.prompt(prompt).provider("mistral").await.unwrap();
    http.sent().remove(0)
}

fn messages(request: &Request) -> Vec<Value> {
    body(request)["messages"].as_array().cloned().unwrap_or_default()
}

#[laravel::test(app = app)]
async fn request_includes_model_and_messages(_app: Application) {
    let http = client::fake().with("*", text_response("Hello"));

    agent().prompt("Hi there").provider("mistral").model("mistral-large-latest").await.unwrap();

    let request = &http.sent()[0];
    assert_eq!(body(request)["model"], "mistral-large-latest");
    let messages = messages(request);
    assert!(!messages.is_empty());
    assert!(messages.iter().any(|m| m["role"] == "user" && m["content"] == "Hi there"));
}

#[laravel::test(app = app)]
async fn system_instructions_are_sent_as_system_message(_app: Application) {
    let request = sent_for(AssistantAgent, "Hello", text_response("Hello")).await;

    let system = messages(&request).into_iter().find(|m| m["role"] == "system").expect("a system message");
    assert!(system["content"].as_str().unwrap().contains("helpful assistant"));
}

#[laravel::test(app = app)]
async fn temperature_and_max_tokens_are_included_when_set_via_attributes(_app: Application) {
    let request = sent_for(AttributeAgent, "Hello", text_response("Hello")).await;

    let data = body(&request);
    assert_eq!(data["temperature"], 0.7);
    assert_eq!(data["max_tokens"], 4096);
}

#[laravel::test(app = app)]
async fn temperature_and_max_tokens_are_excluded_when_not_set(_app: Application) {
    let request = sent_for(agent(), "Hello", text_response("Hello")).await;

    let data = body(&request);
    assert!(data.get("temperature").is_none());
    assert!(data.get("max_tokens").is_none());
}

#[laravel::test(app = app)]
async fn tools_include_tool_choice_auto(_app: Application) {
    let tool: Arc<dyn Tool> = Arc::new(RandomNumberGenerator::default());
    let request = sent_for(agent().with_tools([tool]), "Give me a number", text_response("42")).await;

    let data = body(&request);
    assert_eq!(data["tool_choice"], "auto");
    assert!(data["tools"].as_array().is_some_and(|tools| !tools.is_empty()));
}

#[laravel::test(app = app)]
async fn request_without_tools_excludes_tool_fields(_app: Application) {
    let request = sent_for(agent(), "Hello", text_response("Hello")).await;

    let data = body(&request);
    assert!(data.get("tools").is_none());
    assert!(data.get("tool_choice").is_none());
}

#[laravel::test(app = app)]
async fn required_tool_choice_forces_the_model_to_call_a_tool(_app: Application) {
    let request = sent_for(ToolChoiceAgent::new(ToolChoice::required()), "Give me a number", text_response("42")).await;

    assert_eq!(body(&request)["tool_choice"], "required");
}

#[laravel::test(app = app)]
async fn required_tool_choice_can_be_set_via_attribute(_app: Application) {
    let request = sent_for(AttributeToolChoiceAgent, "Give me a number", text_response("42")).await;

    assert_eq!(body(&request)["tool_choice"], "required");
}

#[laravel::test(app = app)]
async fn named_tool_choice_forces_a_specific_function(_app: Application) {
    let request = sent_for(ToolChoiceAgent::new(ToolChoice::tool("custom_named_tool")), "Give me a number", text_response("42")).await;

    assert_eq!(body(&request)["tool_choice"], json!({"type": "function", "function": {"name": "custom_named_tool"}}));
}

#[laravel::test(app = app)]
async fn none_tool_choice_prevents_tool_calls(_app: Application) {
    let request = sent_for(ToolChoiceAgent::new(ToolChoice::none()), "Just talk", text_response("Sure")).await;

    assert_eq!(body(&request)["tool_choice"], "none");
}

#[laravel::test(app = app)]
async fn structured_output_includes_json_schema_response_format(_app: Application) {
    let request = sent_for(StructuredAgent, "What is the symbol for Gold?", structured_response(r#"{"symbol": "Au"}"#)).await;

    let format = &body(&request)["response_format"];
    assert_eq!(format["type"], "json_schema");
    assert!(format["json_schema"].get("name").is_some());
    assert!(format["json_schema"].get("schema").is_some());
    assert_eq!(format["json_schema"]["strict"], true);
}

#[laravel::test(app = app)]
async fn structured_output_without_strict_attribute_sends_strict_false_in_response_format(_app: Application) {
    let request = sent_for(NestedStructuredAgent, "List elements.", structured_response(r#"{"elements": []}"#)).await;

    let format = &body(&request)["response_format"];
    assert_eq!(format["type"], "json_schema");
    assert_eq!(format["json_schema"]["strict"], false);
}

#[laravel::test(app = app)]
async fn streaming_request_includes_stream_options(_app: Application) {
    let http = client::fake().with(
        "*",
        client::response().body(
            "data: {\"id\":\"chatcmpl-123\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hi\"},\"finish_reason\":null}]}\n\ndata: {\"id\":\"chatcmpl-123\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n",
        ),
    );

    let mut stream = agent().stream("Hello").provider("mistral").await.unwrap();
    stream.collect_events().await.unwrap();

    let data = body(&http.sent()[0]);
    assert_eq!(data["stream"], true);
    assert_eq!(data["stream_options"]["include_usage"], true);
}

#[laravel::test(app = app)]
async fn request_sends_bearer_token_authorization(_app: Application) {
    let request = sent_for(agent(), "Hello", text_response("Hello")).await;

    assert!(request.has_header("Authorization", "Bearer test-key"));
}

#[laravel::test(app = app)]
async fn response_text_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", text_response("Laravel is great"));

    let response = agent().prompt("Tell me about Laravel").provider("mistral").await.unwrap();

    assert_eq!(response.text, "Laravel is great");
    assert_eq!(response.meta.provider.as_deref(), Some("mistral"));
}

#[laravel::test(app = app)]
async fn response_usage_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", text_response("Hello"));

    let response = agent().prompt("Hello").provider("mistral").await.unwrap();

    assert_eq!(response.usage.input_tokens, 10);
    assert_eq!(response.usage.output_tokens, 5);
}

#[laravel::test(app = app)]
async fn response_usage_reports_cached_prompt_tokens(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "model": "mistral-medium-latest",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1013, "completion_tokens": 30, "prompt_tokens_details": {"cached_tokens": 1008}},
        })),
    );

    let response = agent().prompt("Hello").provider("mistral").await.unwrap();

    assert_eq!(response.usage.input_tokens, 1013);
    assert_eq!(response.usage.cache_read_input_tokens, Some(1008));
    assert_eq!(response.usage.uncached_input_tokens(), 5);
}

#[laravel::test(app = app)]
async fn structured_response_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", structured_response(r#"{"symbol": "Au"}"#));

    let response = StructuredAgent.prompt("What is the symbol for Gold?").provider("mistral").await.unwrap();

    assert_eq!(response.structured.as_ref().unwrap()["symbol"], "Au");
}

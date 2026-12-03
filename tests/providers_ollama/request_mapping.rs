//! Ported from tests/Feature/Providers/Ollama/RequestMappingTest.php.

use std::sync::Arc;

use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Agent, Promptable, Tool, agent};
use serde_json::{Value, json};

use crate::common::agents::{AssistantAgent, AttributeAgent, StructuredAgent};
use crate::common::tools::RandomNumberGenerator;
use crate::{app, body, structured_response, text_response};

async fn sent_for(agent: impl Agent, prompt: &str, response: FakeResponse) -> Request {
    let http = client::fake().with("*", response);
    agent.prompt(prompt).provider("ollama").await.unwrap();
    http.sent().remove(0)
}

/// The body of an anonymous agent's request.
async fn anonymous_body() -> Value {
    let http = client::fake().with("*", text_response("Hello"));
    agent().prompt("Hello").provider("ollama").await.unwrap();
    body(&http.sent()[0])
}

fn messages(request: &Request) -> Vec<Value> {
    body(request)["messages"].as_array().cloned().unwrap_or_default()
}

fn usage_response(extra: Value) -> FakeResponse {
    let mut data = json!({
        "model": "llama3.1:8b",
        "message": {"role": "assistant", "content": "Hello"},
        "done_reason": "stop",
        "done": true,
    });
    data.as_object_mut().unwrap().extend(extra.as_object().cloned().unwrap());
    client::response().json(data)
}

#[laravel::test(app = app)]
async fn request_includes_model_and_messages(_app: Application) {
    let http = client::fake().with("*", text_response("Hello"));

    agent().prompt("Hi there").provider("ollama").model("llama3.1:8b").await.unwrap();

    let request = &http.sent()[0];
    assert_eq!(body(request)["model"], "llama3.1:8b");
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
async fn temperature_and_max_tokens_are_sent_in_options_object(_app: Application) {
    let data = body(&sent_for(AttributeAgent, "Hello", text_response("Hello")).await);

    assert_eq!(data["options"]["temperature"], 0.7);
    assert_eq!(data["options"]["num_predict"], 4096);
}

#[laravel::test(app = app)]
async fn temperature_and_max_tokens_are_excluded_when_not_set(_app: Application) {
    let data = anonymous_body().await;

    let options = data.get("options").cloned().unwrap_or_default();
    assert!(options.get("temperature").is_none());
    assert!(options.get("num_predict").is_none());
}

#[laravel::test(app = app)]
async fn tools_are_included_in_the_request(_app: Application) {
    let http = client::fake().with("*", text_response("42"));

    let tool: Arc<dyn Tool> = Arc::new(RandomNumberGenerator::default());
    agent().with_tools([tool]).prompt("Give me a number").provider("ollama").await.unwrap();

    assert!(body(&http.sent()[0])["tools"].as_array().is_some_and(|tools| !tools.is_empty()));
}

#[laravel::test(app = app)]
async fn request_without_tools_excludes_tools_field(_app: Application) {
    assert!(anonymous_body().await.get("tools").is_none());
}

#[laravel::test(app = app)]
async fn structured_output_includes_format_field(_app: Application) {
    let data = body(&sent_for(StructuredAgent, "What is the symbol for Gold?", structured_response(r#"{"symbol": "Au"}"#)).await);

    assert!(data["format"].is_object());
}

#[laravel::test(app = app)]
async fn structured_output_appends_json_schema_instruction_to_system_message(_app: Application) {
    let request = sent_for(StructuredAgent, "What is the symbol for Gold?", structured_response(r#"{"symbol": "Au"}"#)).await;

    let system = messages(&request).into_iter().find(|m| m["role"] == "system").expect("a system message");
    let content = system["content"].as_str().unwrap();
    assert!(content.contains("You MUST respond EXCLUSIVELY with a JSON object that strictly adheres to the following schema"));
    assert!(content.contains("\"symbol\""));
}

#[laravel::test(app = app)]
async fn request_without_schema_excludes_format_field(_app: Application) {
    assert!(anonymous_body().await.get("format").is_none());
}

#[laravel::test(app = app)]
async fn non_streaming_request_sets_stream_to_false(_app: Application) {
    assert_eq!(anonymous_body().await["stream"], false);
}

#[laravel::test(app = app)]
async fn response_text_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", text_response("Laravel is great"));

    let response = agent().prompt("Tell me about Laravel").provider("ollama").await.unwrap();

    assert_eq!(response.text, "Laravel is great");
    assert_eq!(response.meta.provider.as_deref(), Some("ollama"));
}

#[laravel::test(app = app)]
async fn response_usage_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", usage_response(json!({"prompt_eval_count": 10, "eval_count": 5})));

    let response = agent().prompt("Hello").provider("ollama").await.unwrap();

    assert_eq!(response.usage.input_tokens, 10);
    assert_eq!(response.usage.output_tokens, 5);
}

#[laravel::test(app = app)]
async fn response_usage_reports_cached_prompt_tokens(_app: Application) {
    let _http =
        client::fake().with("*", usage_response(json!({"prompt_eval_count": 100, "prompt_eval_cached_count": 80, "eval_count": 5})));

    let response = agent().prompt("Hello").provider("ollama").await.unwrap();

    assert_eq!(response.usage.input_tokens, 100);
    assert_eq!(response.usage.cache_read_input_tokens, Some(80));
    assert_eq!(response.usage.uncached_input_tokens(), 20);
}

#[laravel::test(app = app)]
async fn structured_response_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", structured_response(r#"{"symbol": "Au"}"#));

    let response = StructuredAgent.prompt("What is the symbol for Gold?").provider("ollama").await.unwrap();

    assert_eq!(response.structured.as_ref().unwrap()["symbol"], "Au");
}

#[laravel::test(app = app)]
async fn request_is_sent_to_the_chat_endpoint(_app: Application) {
    let http = client::fake().with("*", text_response("Hello"));

    agent().prompt("Hello").provider("ollama").await.unwrap();

    assert!(http.sent()[0].url().ends_with("/api/chat"));
}

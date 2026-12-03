//! Ported from tests/Feature/Providers/Cohere/RequestMappingTest.php.

use std::sync::Arc;

use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::json_schema::JsonSchema;
use laravel_ai_rs::responses::data::FinishReason;
use laravel_ai_rs::{Agent, Error, Promptable, Tool, ToolChoice, agent};
use serde_json::{Value, json};

use crate::common::agents::{AssistantAgent, AttributeAgent, AttributeToolChoiceAgent, StructuredAgent, ToolChoiceAgent};
use crate::common::tools::RandomNumberGenerator;
use crate::{collect_stream_events, request_body, stream_response, stream_text_events, text, text_app as app, text_response};

async fn sent_for(agent: impl Agent, prompt: &str, response: FakeResponse) -> Request {
    let http = client::fake().with("*", response);
    agent.prompt(prompt).provider("cohere").await.unwrap();
    http.sent().remove(0)
}

/// The body of an anonymous agent's request.
async fn anonymous_body() -> Value {
    let http = client::fake().with("*", text("Hello"));
    agent().prompt("Hello").provider("cohere").await.unwrap();
    request_body(&http.sent()[0])
}

fn messages(request: &Request) -> Vec<Value> {
    request_body(request)["messages"].as_array().cloned().unwrap_or_default()
}

fn random_number_generator() -> Arc<dyn Tool> {
    Arc::new(RandomNumberGenerator::default())
}

#[laravel::test(app = app)]
async fn request_is_sent_to_the_chat_endpoint_with_model_and_messages(_app: Application) {
    let http = client::fake().with("*", text("Hello"));

    agent().prompt("Hi there").provider("cohere").model("command-r7b-12-2024").await.unwrap();

    let request = &http.sent()[0];
    assert_eq!(request.url(), "https://api.cohere.com/v2/chat");
    assert_eq!(request_body(request)["model"], "command-r7b-12-2024");
    assert!(messages(request).iter().any(|m| m["role"] == "user" && m["content"] == "Hi there"));
}

#[laravel::test(app = app)]
async fn default_text_model_is_used_when_none_is_given(_app: Application) {
    assert_eq!(anonymous_body().await["model"], "command-a-03-2025");
}

#[laravel::test(app = app)]
async fn system_instructions_are_sent_as_system_message(_app: Application) {
    let request = sent_for(AssistantAgent, "Hello", text("Hello")).await;

    let system = messages(&request).into_iter().find(|m| m["role"] == "system").expect("a system message");
    assert!(system["content"].as_str().unwrap().contains("helpful assistant"));
}

#[laravel::test(app = app)]
async fn generation_options_are_mapped_when_set_via_attributes(_app: Application) {
    let data = request_body(&sent_for(AttributeAgent, "Hello", text("Hello")).await);

    assert_eq!(data["temperature"], 0.7);
    assert_eq!(data["max_tokens"], 4096);
    assert_eq!(data["p"], 0.8);
    assert!(data.get("top_p").is_none());
}

#[laravel::test(app = app)]
async fn generation_options_are_excluded_when_not_set(_app: Application) {
    let data = anonymous_body().await;

    assert!(data.get("temperature").is_none());
    assert!(data.get("max_tokens").is_none());
    assert!(data.get("p").is_none());
}

#[laravel::test(app = app)]
async fn tools_are_sent_without_a_tool_choice_by_default(_app: Application) {
    let http = client::fake().with("*", text("42"));

    agent().with_tools([random_number_generator()]).prompt("Give me a number").provider("cohere").await.unwrap();

    let data = request_body(&http.sent()[0]);
    assert!(data.get("tool_choice").is_none());
    assert_eq!(data["tools"][0]["type"], "function");
    assert_eq!(data["tools"][0]["function"]["name"], "RandomNumberGenerator");
}

#[laravel::test(app = app)]
async fn request_without_tools_excludes_tool_fields(_app: Application) {
    let data = anonymous_body().await;

    assert!(data.get("tools").is_none());
    assert!(data.get("tool_choice").is_none());
}

#[laravel::test(app = app)]
async fn required_tool_choice_is_sent_in_uppercase(_app: Application) {
    let request = sent_for(ToolChoiceAgent::new(ToolChoice::required()), "Give me a number", text("42")).await;

    assert_eq!(request_body(&request)["tool_choice"], "REQUIRED");
}

#[laravel::test(app = app)]
async fn required_tool_choice_can_be_set_via_attribute(_app: Application) {
    let request = sent_for(AttributeToolChoiceAgent, "Give me a number", text("42")).await;

    assert_eq!(request_body(&request)["tool_choice"], "REQUIRED");
}

#[laravel::test(app = app)]
async fn none_tool_choice_is_sent_in_uppercase(_app: Application) {
    let request = sent_for(ToolChoiceAgent::new(ToolChoice::none()), "Just talk", text("Sure")).await;

    assert_eq!(request_body(&request)["tool_choice"], "NONE");
}

#[laravel::test(app = app)]
async fn named_tool_choice_only_offers_that_tool_and_requires_a_call(_app: Application) {
    let data = request_body(&sent_for(ToolChoiceAgent::new(ToolChoice::tool("custom_named_tool")), "Give me a number", text("42")).await);

    assert_eq!(data["tool_choice"], "REQUIRED");
    assert_eq!(data["tools"].as_array().unwrap().len(), 1);
    assert_eq!(data["tools"][0]["function"]["name"], "custom_named_tool");
}

#[laravel::test(app = app)]
async fn named_tool_choice_for_an_unknown_tool_throws(_app: Application) {
    let _http = client::fake();

    let error = ToolChoiceAgent::new(ToolChoice::tool("missing_tool")).prompt("Give me a number").provider("cohere").await.unwrap_err();

    assert!(
        matches!(&error, Error::InvalidArgument(message) if message == "Tool choice [missing_tool] does not match any of the available tools."),
        "{error:?}"
    );
}

#[laravel::test(app = app)]
async fn structured_output_sends_a_json_object_response_format(_app: Application) {
    let data = request_body(&sent_for(StructuredAgent, "What is the symbol for Gold?", text(r#"{"symbol":"Au"}"#)).await);

    let format = &data["response_format"];
    assert_eq!(format["type"], "json_object");
    assert_eq!(format["json_schema"]["type"], "object");
    assert_eq!(format["json_schema"]["required"], json!(["symbol"]));
    assert!(format["json_schema"].get("name").is_none());
}

#[laravel::test(app = app)]
async fn schema_combined_with_tools_omits_response_format_but_keeps_schema_instructions(_app: Application) {
    let http = client::fake().with("*", text(r#"{"number": 42}"#));

    agent()
        .with_tools([random_number_generator()])
        .with_schema([("number", JsonSchema::integer().required())])
        .prompt("Give me a number")
        .provider("cohere")
        .await
        .unwrap();

    let request = &http.sent()[0];
    let data = request_body(request);
    assert!(data.get("response_format").is_none());
    assert!(data["tools"].is_array());
    let system = messages(request).into_iter().find(|m| m["role"] == "system").expect("a system message");
    assert!(system["content"].as_str().unwrap().contains("JSON object that strictly adheres"));
}

#[laravel::test(app = app)]
async fn streaming_request_enables_streaming_without_stream_options(_app: Application) {
    let http = client::fake().with("*", stream_response(&stream_text_events(&["Hi"])));

    collect_stream_events(AssistantAgent).await.unwrap();

    let data = request_body(&http.sent()[0]);
    assert_eq!(data["stream"], true);
    assert!(data.get("stream_options").is_none());
}

#[laravel::test(app = app)]
async fn response_text_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", text("Your name is Sam."));

    let response = agent().prompt("What is my name?").provider("cohere").model("command-a-03-2025").await.unwrap();

    assert_eq!(response.text, "Your name is Sam.");
    assert_eq!(response.meta.provider.as_deref(), Some("cohere"));
    assert_eq!(response.meta.model.as_deref(), Some("command-a-03-2025"));
}

#[laravel::test(app = app)]
async fn response_text_joins_multiple_text_blocks(_app: Application) {
    let _http = client::fake().with("*", text(json!([{"type": "text", "text": "Hello"}, {"type": "text", "text": " world"}])));

    assert_eq!(agent().prompt("Hi").provider("cohere").await.unwrap().text, "Hello world");
}

#[laravel::test(app = app)]
async fn response_usage_reports_token_counts_and_cached_tokens(_app: Application) {
    let _http = client::fake().with("*", text("Hello"));

    let response = agent().prompt("Hello").provider("cohere").await.unwrap();

    assert_eq!(response.usage.input_tokens, 557);
    assert_eq!(response.usage.output_tokens, 8);
    assert_eq!(response.usage.cache_read_input_tokens, Some(480));
}

#[laravel::test(app = app)]
async fn response_usage_leaves_cached_tokens_null_when_absent(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "message": {"role": "assistant", "content": [{"type": "text", "text": "Hello"}]},
            "finish_reason": "COMPLETE",
            "usage": {"tokens": {"input_tokens": 557, "output_tokens": 8}},
        })),
    );

    assert_eq!(agent().prompt("Hello").provider("cohere").await.unwrap().usage.cache_read_input_tokens, None);
}

#[laravel::test]
async fn finish_reasons_are_mapped() {
    let cases = [
        ("COMPLETE", FinishReason::Stop),
        ("STOP_SEQUENCE", FinishReason::Stop),
        ("MAX_TOKENS", FinishReason::Length),
        ("ERROR", FinishReason::Error),
        ("TIMEOUT", FinishReason::Error),
        ("SOMETHING_NEW", FinishReason::Unknown),
    ];

    for (cohere_reason, expected) in cases {
        app()
            .scope(async || {
                let _http = client::fake().with("*", text_response("Hello", cohere_reason));

                let response = agent().prompt("Hello").provider("cohere").await.unwrap();

                assert_eq!(response.steps.last().unwrap().finish_reason, expected, "{cohere_reason}");
            })
            .await;
    }
}

#[laravel::test(app = app)]
async fn structured_response_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", text(r#"{"symbol":"Au"}"#));

    let response = StructuredAgent.prompt("What is the symbol for Gold?").provider("cohere").await.unwrap();

    assert_eq!(response.structured.as_ref().unwrap()["symbol"], "Au");
}

//! Ported from tests/Feature/Providers/Ollama/MessageMappingTest.php.

use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::files::{Document, Image};
use laravel_ai_rs::{Error, Promptable, agent};
use serde_json::Value;

use crate::common::agents::{AssistantAgent, ToolUsingAgent};
use crate::{app, base64, body, default_tool_call_response, text_response};

fn messages(request: &Request) -> Vec<Value> {
    body(request)["messages"].as_array().cloned().unwrap_or_default()
}

/// The follow-up request after one tool call.
async fn follow_up() -> Vec<Value> {
    let http = client::fake().with("*", client::sequence().push(default_tool_call_response()).push(text_response("The number is 72019")));

    ToolUsingAgent::fixed().prompt("Generate a number").provider("ollama").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    messages(&sent[1])
}

#[laravel::test(app = app)]
async fn user_message_maps_to_ollama_format(_app: Application) {
    let http = client::fake().with("*", text_response("Hello"));

    AssistantAgent.prompt("What is Laravel?").provider("ollama").await.unwrap();

    let user = messages(&http.sent()[0]).into_iter().find(|m| m["role"] == "user").expect("a user message");
    assert_eq!(user["content"], "What is Laravel?");
}

#[laravel::test(app = app)]
async fn tool_result_follow_up_uses_tool_name_not_tool_call_id(_app: Application) {
    let messages = follow_up().await;

    let tool = messages.iter().find(|m| m["role"] == "tool").expect("a tool message");
    assert!(tool.get("tool_call_id").is_none());
    assert_eq!(tool["tool_name"], "FixedNumberGenerator");
}

#[laravel::test(app = app)]
async fn assistant_tool_call_message_uses_function_format_without_type(_app: Application) {
    let messages = follow_up().await;

    let assistant = messages.iter().find(|m| m["role"] == "assistant" && m.get("tool_calls").is_some()).expect("an assistant tool call message");
    let call = &assistant["tool_calls"][0];
    assert!(call.get("function").is_some());
    assert!(call.get("type").is_none());
    assert_eq!(call["function"]["name"], "FixedNumberGenerator");
}

#[laravel::test(app = app)]
async fn image_attachment_maps_to_images_array_with_base64(_app: Application) {
    let http = client::fake().with("*", text_response("I see an image"));

    agent()
        .with_instructions("You are helpful.")
        .prompt("What is in this image?")
        .attachments([Image::from_base64(base64("fake-image-data"), Some("image/png"))])
        .provider("ollama")
        .await
        .unwrap();

    let user = messages(&http.sent()[0]).into_iter().find(|m| m["role"] == "user").expect("a user message");
    assert_eq!(user["images"][0], base64("fake-image-data"));
}

#[laravel::test(app = app)]
async fn document_attachments_throw_exception(_app: Application) {
    let _http = client::fake().with("*", text_response("Hello"));

    let error = agent()
        .with_instructions("You are helpful.")
        .prompt("What is in this PDF?")
        .attachments([Document::from_base64(base64("fake-pdf"), Some("application/pdf"))])
        .provider("ollama")
        .await
        .unwrap_err();

    assert!(matches!(error, Error::InvalidArgument(_)), "{error:?}");
}

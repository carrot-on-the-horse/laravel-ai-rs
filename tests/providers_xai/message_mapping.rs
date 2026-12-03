//! Ported from tests/Feature/Providers/Xai/MessageMappingTest.php.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::files::{Document, File, Image};
use laravel_ai_rs::messages::Message;
use laravel_ai_rs::responses::data::{ToolCall, ToolResult};
use laravel_ai_rs::{Agent, Promptable, agent};
use serde_json::{Map, Value, json};

use crate::common::agents::{AssistantAgent, ToolUsingAgent};
use crate::helpers::{self, body, fake_text_response, fake_tool_call_response};

const RED_PNG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/images/red.png");

fn input(request: &Request) -> Vec<Value> {
    body(request)["input"].as_array().cloned().unwrap_or_default()
}

fn args(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}

/// The first content part of the given type in the request's user message.
fn user_part(request: &Request, ty: &str) -> Option<Value> {
    let user = input(request).into_iter().find(|m| m["role"] == "user")?;
    user["content"].as_array()?.iter().find(|part| part["type"] == ty).cloned()
}

fn text(value: &Value) -> &str {
    value.as_str().unwrap_or_default()
}

async fn prompt_with(prompt: &str, attachment: File) {
    agent().with_instructions("You are helpful.").prompt(prompt).attachments([attachment]).provider("xai").await.unwrap();
}

#[laravel::test(app = helpers::app)]
async fn user_message_maps_to_responses_api_format(_app: Application) {
    let http = client::fake().with("*", fake_text_response("Hello"));

    AssistantAgent.prompt("What is Laravel?").provider("xai").await.unwrap();

    http.assert_sent(|request| {
        input(request).iter().find(|m| m["role"] == "user").is_some_and(|user| {
            user["content"].as_array().unwrap().iter().any(|c| c["type"] == "input_text" && c["text"] == "What is Laravel?")
        })
    });
}

#[laravel::test(app = helpers::app)]
async fn tool_call_follow_up_uses_previous_response_id(_app: Application) {
    let http = client::fake().with(
        "*",
        client::sequence().push(fake_tool_call_response("FixedNumberGenerator", None)).push(fake_text_response("The number is 72019")),
    );

    ToolUsingAgent::fixed().prompt("Generate a number").provider("xai").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    let follow_up = body(&sent[1]);
    assert!(follow_up["previous_response_id"].as_str().is_some_and(|id| !id.is_empty()));
    assert!(
        follow_up["input"].as_array().unwrap().iter().any(|item| item["type"] == "function_call_output"),
        "Follow-up should include function_call_output"
    );
}

#[laravel::test(app = helpers::app)]
async fn remote_image_attachment_maps_to_input_image(_app: Application) {
    let http = client::fake().with("*", fake_text_response("I see an image"));

    prompt_with("What is in this image?", Image::from_url("https://example.com/image.png")).await;

    http.assert_sent(|request| user_part(request, "input_image").is_some_and(|part| part["image_url"] == "https://example.com/image.png"));
}

#[laravel::test(app = helpers::app)]
async fn base64_image_attachment_maps_to_data_uri(_app: Application) {
    let http = client::fake().with("*", fake_text_response("I see an image"));

    prompt_with("What is in this image?", Image::from_base64(STANDARD.encode("fake-image-data"), Some("image/png"))).await;

    http.assert_sent(|request| user_part(request, "input_image").is_some_and(|part| text(&part["image_url"]).starts_with("data:image/png;base64,")));
}

#[laravel::test(app = helpers::app)]
async fn local_image_attachment_without_explicit_mime_type_detects_mime_from_file(_app: Application) {
    let http = client::fake().with("*", fake_text_response("I see an image"));

    prompt_with("What is in this image?", Image::from_path(RED_PNG)).await;

    http.assert_sent(|request| {
        user_part(request, "input_image").is_some_and(|part| {
            let url = text(&part["image_url"]);
            url.starts_with("data:image/png;base64,") && !url.contains("data:;base64,")
        })
    });
}

#[laravel::test(app = helpers::app)]
async fn remote_document_maps_to_input_file(_app: Application) {
    let http = client::fake().with("*", fake_text_response("I see a document"));

    prompt_with("What is in this document?", Document::from_url("https://example.com/report.pdf")).await;

    http.assert_sent(|request| user_part(request, "input_file").is_some_and(|part| part["file_url"] == "https://example.com/report.pdf"));
}

#[laravel::test(app = helpers::app)]
async fn base64_document_without_an_explicit_name_falls_back_to_a_mime_based_filename(_app: Application) {
    let http = client::fake().with("*", fake_text_response("I see a document"));

    prompt_with("What is in this document?", Document::from_base64(STANDARD.encode("fake-pdf-data"), Some("application/pdf"))).await;

    http.assert_sent(|request| user_part(request, "input_file").is_some_and(|part| part["filename"] == "document.pdf"));
}

#[laravel::test(app = helpers::app)]
async fn reasoning_blocks_are_interleaved_with_associated_tool_calls_on_assistant_replay(_app: Application) {
    let http = client::fake().with("*", fake_text_response("hi"));

    agent()
        .with_instructions("Hi.")
        .with_messages([
            Message::user("search"),
            Message::assistant_with_tool_calls(
                "Searching.",
                vec![
                    ToolCall::new("call_1", "FixedNumberGenerator", args(json!({"q": "foo"}))).with_result_id("call_1").with_reasoning("rs_1", json!([])),
                    ToolCall::new("call_2", "FixedNumberGenerator", args(json!({"q": "bar"}))).with_result_id("call_2").with_reasoning("rs_2", json!([])),
                    ToolCall::new("call_3", "FixedNumberGenerator", args(json!({"q": "baz"}))).with_result_id("call_3"),
                ],
            ),
            Message::tool_results(vec![ToolResult::new("call_1", "FixedNumberGenerator", args(json!({"q": "foo"})), "42").with_result_id("call_1")]),
            Message::user("thanks"),
        ])
        .with_tools([ToolUsingAgent::fixed().tools().remove(0)])
        .prompt("")
        .provider("xai")
        .await
        .unwrap();

    http.assert_sent(|request| {
        let input = input(request);
        let position = |f: &dyn Fn(&Value) -> bool| input.iter().position(f);
        let rs1 = position(&|i| i["type"] == "reasoning" && i["id"] == "rs_1");
        let call1 = position(&|i| i["id"] == "call_1");
        let rs2 = position(&|i| i["type"] == "reasoning" && i["id"] == "rs_2");
        let call2 = position(&|i| i["id"] == "call_2");
        let call3 = position(&|i| i["id"] == "call_3");

        matches!((rs1, call1), (Some(r), Some(c)) if r + 1 == c) && matches!((rs2, call2), (Some(r), Some(c)) if r + 1 == c) && call3.is_some()
    });
}

#[laravel::test(app = helpers::app)]
async fn system_instructions_are_in_input_array(_app: Application) {
    let http = client::fake().with("*", fake_text_response("Hello"));

    AssistantAgent.prompt("Hi").provider("xai").await.unwrap();

    http.assert_sent(|request| {
        input(request).iter().find(|m| m["role"] == "system").is_some_and(|system| text(&system["content"]).contains("helpful assistant"))
    });
}

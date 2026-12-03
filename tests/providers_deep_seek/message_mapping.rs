//! Ported from tests/Feature/Providers/DeepSeek/MessageMappingTest.php.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::files::{Document, Image};
use laravel_ai_rs::{Error, Promptable, agent};
use serde_json::Value;

use crate::common::agents::{AssistantAgent, ToolUsingAgent};
use crate::helpers::{self, HOST, body, fake_response, fake_tool_call_response};

fn messages(request: &client::Request) -> Vec<Value> {
    body(request)["messages"].as_array().cloned().unwrap_or_default()
}

#[laravel::test(app = helpers::app)]
async fn user_message_maps_to_deepseek_format(_app: Application) {
    let http = client::fake().with(HOST, fake_response("Hello"));

    AssistantAgent.prompt("What is Laravel?").provider("deepseek").await.unwrap();

    http.assert_sent(|request| messages(request).iter().find(|m| m["role"] == "user").is_some_and(|m| m["content"] == "What is Laravel?"));
}

#[laravel::test(app = helpers::app)]
async fn tool_result_follow_up_maps_assistant_and_tool_result_messages(_app: Application) {
    let http = client::fake().with(HOST, client::sequence().push(fake_tool_call_response()).push(fake_response("The number is 72019")));

    ToolUsingAgent::fixed().prompt("Generate a number").provider("deepseek").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    let follow_up = messages(&sent[1]);

    assert!(follow_up.iter().any(|m| m["role"] == "assistant" && m.get("tool_calls").is_some()));
    assert!(follow_up.iter().any(|m| m["role"] == "tool"));

    let assistant = follow_up.iter().rev().find(|m| m["role"] == "assistant" && m.get("tool_calls").is_some()).unwrap();
    let tool = follow_up.iter().rev().find(|m| m["role"] == "tool").unwrap();

    assert_eq!(assistant["tool_calls"][0]["function"]["name"], "FixedNumberGenerator");
    assert_eq!(tool["tool_call_id"], assistant["tool_calls"][0]["id"]);
    assert!(!tool["content"].as_str().unwrap_or_default().is_empty());
}

#[laravel::test(app = helpers::app)]
async fn image_attachment_maps_to_image_url_content_block(_app: Application) {
    let http = client::fake().with(HOST, fake_response("I see an image"));

    let image = Image::from_base64(STANDARD.encode("fake-image-data"), Some("image/png"));
    agent().with_instructions("You are helpful.").prompt("What is in this image?").attachments([image]).provider("deepseek").await.unwrap();

    http.assert_sent(|request| {
        let user = messages(request).into_iter().find(|m| m["role"] == "user").unwrap_or_default();
        user["content"].as_array().into_iter().flatten().find(|part| part["type"] == "image_url").is_some_and(|part| {
            let url = part["image_url"]["url"].as_str().unwrap_or_default();
            url.contains("image/png") && url.contains(&STANDARD.encode("fake-image-data"))
        })
    });
}

#[laravel::test(app = helpers::app)]
async fn document_attachments_throw_exception(_app: Application) {
    let _http = client::fake().with(HOST, fake_response("Hello"));

    let pdf = Document::from_base64(STANDARD.encode("fake-pdf"), Some("application/pdf"));
    let error = agent()
        .with_instructions("You are helpful.")
        .prompt("What is in this PDF?")
        .attachments([pdf])
        .provider("deepseek")
        .await
        .expect_err("documents are refused");

    assert!(matches!(error, Error::InvalidArgument(_)), "{error:?}");
}

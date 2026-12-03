//! Ported from tests/Feature/Providers/Groq/MessageMappingTest.php.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::agent_user_interaction::AgentUserInteraction;
use laravel_ai_rs::files::{Document, Image};
use laravel_ai_rs::{Error, Promptable, agent};
use serde_json::{Value, json};

use crate::common::agents::{AssistantAgent, ToolUsingAgent};
use crate::helpers::{self, HOST, body, fake_response, fake_tool_call_response};

fn messages(request: &client::Request) -> Vec<Value> {
    body(request)["messages"].as_array().cloned().unwrap_or_default()
}

#[laravel::test(app = helpers::app)]
async fn user_message_maps_to_groq_format(_app: Application) {
    let http = client::fake().with(HOST, fake_response("Hello"));

    AssistantAgent.prompt("What is Laravel?").provider("groq").await.unwrap();

    http.assert_sent(|request| messages(request).iter().find(|m| m["role"] == "user").is_some_and(|m| m["content"] == "What is Laravel?"));
}

#[laravel::test(app = helpers::app)]
async fn tool_result_follow_up_maps_assistant_and_tool_result_messages(_app: Application) {
    let http = client::fake().with(HOST, client::sequence().push(fake_tool_call_response()).push(fake_response("The number is 72019")));

    ToolUsingAgent::fixed().prompt("Generate a number").provider("groq").await.unwrap();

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
async fn replaying_an_openai_issued_ag_ui_tool_result_pairs_the_call_and_the_result(_app: Application) {
    let http = client::fake().with(HOST, fake_response("Yes, that account is in the list."));

    let chat = AgentUserInteraction::chat(json!({
        "threadId": "thread-1",
        "runId": "run-1",
        "messages": [
            {"id": "u1", "role": "user", "content": "Which accounts can I see?"},
            {"id": "fc_1", "role": "assistant", "toolCalls": [
                {"id": "fc_1", "type": "function", "function": {"name": "list_accounts", "arguments": "{}"}},
            ]},
            {"id": "call_1", "role": "tool", "toolCallId": "fc_1", "content": "Carloans365"},
            {"id": "u2", "role": "user", "content": "Is Carloans365 one of them?"},
        ],
    }));

    AssistantAgent.with_messages(chat.history()).unwrap().prompt(&chat).provider("groq").await.unwrap();

    http.assert_sent(|request| {
        let messages = messages(request);
        let assistant = messages.iter().find(|m| m["role"] == "assistant" && m.get("tool_calls").is_some());
        let tool = messages.iter().find(|m| m["role"] == "tool");
        assistant.is_some_and(|a| a["tool_calls"][0]["id"] == "call_1") && tool.is_some_and(|t| t["tool_call_id"] == "call_1")
    });
}

#[laravel::test(app = helpers::app)]
async fn image_attachment_maps_to_image_url_content_block(_app: Application) {
    let http = client::fake().with(HOST, fake_response("I see an image"));

    let image = Image::from_base64(STANDARD.encode("fake-image-data"), Some("image/png"));
    agent().with_instructions("You are helpful.").prompt("What is in this image?").attachments([image]).provider("groq").await.unwrap();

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
        .provider("groq")
        .await
        .expect_err("documents are refused");

    assert!(matches!(error, Error::InvalidArgument(_)), "{error:?}");
}

const RED_PNG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/images/red.png");

#[laravel::test(app = helpers::app)]
async fn local_image_attachment_without_explicit_mime_type_detects_mime_from_file(_app: Application) {
    let http = client::fake().with(HOST, fake_response("I see an image"));

    agent().with_instructions("You are helpful.").prompt("What is in this image?").attachments([Image::from_path(RED_PNG)]).provider("groq").await.unwrap();

    http.assert_sent(|request| {
        let user = messages(request).into_iter().find(|m| m["role"] == "user").unwrap_or_default();
        user["content"].as_array().into_iter().flatten().find(|part| part["type"] == "image_url").is_some_and(|part| {
            let url = part["image_url"]["url"].as_str().unwrap_or_default();
            url.starts_with("data:image/png;base64,") && !url.contains("data:;base64,")
        })
    });
}

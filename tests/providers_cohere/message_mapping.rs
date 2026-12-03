//! Ported from tests/Feature/Providers/Cohere/MessageMappingTest.php.
//!
//! PHP's `UploadedFile::fake()` attachment goes through a route here, since a Rust upload only
//! comes from a request.

use laravel::http::UploadedFile;
use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel::validation::{Valid, Validate};
use laravel_ai_rs::files::{Document, File, Image};
use laravel_ai_rs::messages::Message;
use laravel_ai_rs::{Error, Promptable, agent};
use serde_json::{Value, json};

use crate::common::agents::ToolUsingAgent;
use crate::{base64, default_tool_call_response, request_body, text, text_app as app};

fn messages(request: &Request) -> Vec<Value> {
    request_body(request)["messages"].as_array().cloned().unwrap_or_default()
}

async fn prompt_with(prompt: &str, attachment: File) -> Result<Request, Error> {
    let http = client::fake().with("*", text("I see an image"));
    agent().with_instructions("You are helpful.").prompt(prompt).attachments([attachment]).provider("cohere").await?;
    Ok(http.sent().remove(0))
}

#[laravel::test(app = app)]
async fn conversation_history_maps_to_chat_messages(_app: Application) {
    let http = client::fake().with("*", text("Your name is Sam."));

    agent()
        .with_instructions("Be concise.")
        .with_messages([Message::user("My name is Sam."), Message::assistant("Nice to meet you, Sam.")])
        .prompt("What is my name?")
        .provider("cohere")
        .await
        .unwrap();

    assert_eq!(
        Value::Array(messages(&http.sent()[0])),
        json!([
            {"role": "system", "content": "Be concise."},
            {"role": "user", "content": "My name is Sam."},
            {"role": "assistant", "content": "Nice to meet you, Sam."},
            {"role": "user", "content": "What is my name?"},
        ])
    );
}

#[laravel::test(app = app)]
async fn assistant_tool_calls_and_tool_results_are_replayed_in_the_follow_up_request(_app: Application) {
    let http = client::fake().with("*", client::sequence().push(default_tool_call_response()).push(text("The random number generated is 72019.")));

    ToolUsingAgent::fixed().prompt("Generate a random number").provider("cohere").await.unwrap();

    let messages = messages(&http.sent()[1]);
    assert_eq!(
        messages.iter().find(|m| m["role"] == "assistant").unwrap(),
        &json!({
            "role": "assistant",
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "FixedNumberGenerator", "arguments": "{}"}}],
        })
    );
    assert_eq!(messages.iter().find(|m| m["role"] == "tool").unwrap(), &json!({"role": "tool", "tool_call_id": "call_1", "content": "72019"}));
}

#[laravel::test(app = app)]
async fn remote_image_attachment_maps_to_image_url(_app: Application) {
    let request = prompt_with("What is in this image?", Image::from_url("https://example.com/image.png")).await.unwrap();

    assert_eq!(
        messages(&request)[1]["content"],
        json!([
            {"type": "text", "text": "What is in this image?"},
            {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
        ])
    );
}

#[laravel::test(app = app)]
async fn base64_image_attachment_maps_to_data_uri(_app: Application) {
    let request = prompt_with("What is in this image?", Image::from_base64(base64("fake-image-data"), Some("image/png"))).await.unwrap();

    assert_eq!(
        messages(&request)[1]["content"][1],
        json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", base64("fake-image-data"))}})
    );
}

#[derive(serde::Deserialize, Validate)]
#[validate(anyone)]
struct Upload {
    #[validate(required)]
    file: UploadedFile,
}

/// Prompts with the uploaded file and answers with the user message's attachment part.
async fn prompt_with_upload(Valid(form): Valid<Upload>) -> String {
    let http = client::fake().with("*", text("I see an image"));
    agent()
        .with_instructions("You are helpful.")
        .prompt("What is in this image?")
        .attachments([File::from(form.file)])
        .provider("cohere")
        .await
        .unwrap();
    messages(&http.sent()[0])[1]["content"][1].to_string()
}

fn upload_app() -> Application {
    crate::common::configure()
        .with_config(|config, _| {
            config.section_mut::<laravel_ai_rs::config::AiConfig>().provider_mut("cohere").insert("key".into(), "test-key".into());
        })
        .with_routing(|routing, _| {
            routing.api(|route| {
                route.post("/prompt", prompt_with_upload);
            });
        })
        .create()
}

#[laravel::test(app = upload_app)]
async fn uploaded_image_maps_to_data_uri(app: Application) {
    let response =
        app.post("/api/prompt").attach("file", client::Attachment::from_data(b"png-bytes".to_vec(), "photo.png").mime("image/png")).await;
    response.assert_ok();

    let part: Value = serde_json::from_str(&response.text()).unwrap();
    assert_eq!(part, json!({"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{}", base64("png-bytes"))}}));
}

#[laravel::test(app = app)]
async fn document_attachments_throw(_app: Application) {
    let http = client::fake().with("*", text("Hello"));

    let error = agent()
        .with_instructions("You are helpful.")
        .prompt("What is in this document?")
        .attachments([Document::from_string("contents", Some("text/plain"))])
        .provider("cohere")
        .await
        .unwrap_err();

    assert!(
        matches!(&error, Error::InvalidArgument(message) if message == "Cohere does not support document attachments. Only image attachments are supported."),
        "{error:?}"
    );
    http.assert_sent_count(0);
}

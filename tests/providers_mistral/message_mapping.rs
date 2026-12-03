//! Ported from tests/Feature/Providers/Mistral/MessageMappingTest.php.
//!
//! PHP's `UploadedFile::fake()` attachments go through a route here, since a Rust upload only
//! comes from a request.

use laravel::config::filesystems::{Filesystems, LocalDisk};
use laravel::http::UploadedFile;
use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel::validation::{Valid, Validate};
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::files::{Audio, Document, File, Image};
use laravel_ai_rs::{Error, Promptable, agent};
use serde_json::{Value, json};

use crate::common::agents::{AssistantAgent, ToolUsingAgent};
use crate::{app, base64, body, default_tool_call_response, text_response};

const RED_PNG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/images/red.png");
const DOCUMENT_TXT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/document.txt");

fn messages(request: &Request) -> Vec<Value> {
    body(request)["messages"].as_array().cloned().unwrap_or_default()
}

/// The first content part of the given type in the user message
/// (`$body['messages'][1]['content'] ?? $body['messages'][0]['content']`).
fn user_part(request: &Request, ty: &str) -> Option<Value> {
    let messages = messages(request);
    let content = messages.get(1).or(messages.first())?.get("content")?.as_array()?.clone();
    content.into_iter().find(|part| part["type"] == ty)
}

async fn prompt_with(prompt: &str, attachment: File) -> Result<Request, Error> {
    let http = client::fake().with("*", text_response("I see it"));
    agent().with_instructions("You are helpful.").prompt(prompt).attachments([attachment]).provider("mistral").await?;
    Ok(http.sent().remove(0))
}

#[laravel::test(app = app)]
async fn user_message_maps_to_chat_format(_app: Application) {
    let http = client::fake().with("*", text_response("Hello"));

    AssistantAgent.prompt("What is Laravel?").provider("mistral").await.unwrap();

    let user = messages(&http.sent()[0]).into_iter().find(|m| m["role"] == "user").unwrap();
    assert_eq!(user["content"], "What is Laravel?");
}

#[laravel::test(app = app)]
async fn assistant_message_with_tool_calls_maps_correctly(_app: Application) {
    let http = client::fake().with("*", client::sequence().push(default_tool_call_response()).push(text_response("The number is 72019")));

    ToolUsingAgent::fixed().prompt("Generate a number").provider("mistral").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    let follow_up = messages(&sent[1]);
    let assistant = follow_up.iter().find(|m| m["role"] == "assistant").expect("an assistant message");
    let tool = follow_up.iter().find(|m| m["role"] == "tool").expect("a tool message");
    assert!(assistant["tool_calls"].as_array().is_some_and(|calls| !calls.is_empty()));
    assert_eq!(assistant["tool_calls"][0]["function"]["name"], "FixedNumberGenerator");
    assert_eq!(tool["tool_call_id"], assistant["tool_calls"][0]["id"]);
}

#[laravel::test(app = app)]
async fn image_attachment_maps_to_image_url(_app: Application) {
    let request = prompt_with("What is in this image?", Image::from_url("https://example.com/image.png")).await.unwrap();

    assert_eq!(user_part(&request, "image_url").unwrap()["image_url"]["url"], "https://example.com/image.png");
}

#[laravel::test(app = app)]
async fn base64_image_attachment_maps_to_data_uri(_app: Application) {
    let request = prompt_with("What is in this image?", Image::from_base64(base64("fake-image-data"), Some("image/png"))).await.unwrap();

    let url = user_part(&request, "image_url").unwrap()["image_url"]["url"].as_str().unwrap().to_string();
    assert!(url.starts_with("data:image/png;base64,"));
}

#[laravel::test(app = app)]
async fn local_image_attachment_without_explicit_mime_type_detects_mime_from_file(_app: Application) {
    let request = prompt_with("What is in this image?", Image::from_path(RED_PNG)).await.unwrap();

    let url = user_part(&request, "image_url").unwrap()["image_url"]["url"].as_str().unwrap().to_string();
    assert!(url.starts_with("data:image/png;base64,"));
    assert!(!url.contains("data:;base64,"));
}

#[laravel::test(app = app)]
async fn remote_document_maps_to_document_url(_app: Application) {
    let request = prompt_with("What is in this document?", Document::from_url("https://example.com/report.pdf")).await.unwrap();

    assert_eq!(user_part(&request, "document_url").unwrap()["document_url"], "https://example.com/report.pdf");
}

#[laravel::test(app = app)]
async fn base64_document_maps_to_an_inline_document_url(_app: Application) {
    let document = Document::from_base64(base64("fake-pdf-content"), Some("application/pdf")).named("report.pdf");
    let request = prompt_with("What is in this document?", document).await.unwrap();

    assert_eq!(
        user_part(&request, "document_url").unwrap(),
        json!({
            "type": "document_url",
            "document_url": format!("data:application/pdf;base64,{}", base64("fake-pdf-content")),
            "document_name": "report.pdf",
        })
    );
}

#[laravel::test(app = app)]
async fn local_document_maps_to_an_inline_document_url(_app: Application) {
    let request = prompt_with("What is in this document?", Document::from_path(DOCUMENT_TXT)).await.unwrap();

    let contents = std::fs::read_to_string(DOCUMENT_TXT).unwrap();
    assert_eq!(
        user_part(&request, "document_url").unwrap(),
        json!({
            "type": "document_url",
            "document_url": format!("data:text/plain;base64,{}", base64(&contents)),
            "document_name": "document.txt",
        })
    );
}

fn docs_app() -> Application {
    crate::common::configure()
        .with_config(|config, _| {
            config.section_mut::<AiConfig>().provider_mut("mistral").insert("key".into(), "test-key".into());
            config.section_mut::<Filesystems>().add_disk("docs", LocalDisk::new(std::env::temp_dir().join("ai-mistral-docs")));
        })
        .create()
}

#[laravel::test(app = docs_app)]
async fn stored_document_maps_to_an_inline_document_url(_app: Application) {
    laravel::storage::fake("docs").unwrap().put("notes.txt", "stored text contents").await.unwrap();

    let request = prompt_with("What is in this document?", Document::from_storage("notes.txt", Some("docs"))).await.unwrap();

    assert_eq!(
        user_part(&request, "document_url").unwrap(),
        json!({
            "type": "document_url",
            "document_url": format!("data:text/plain;base64,{}", base64("stored text contents")),
            "document_name": "notes.txt",
        })
    );
}

#[derive(serde::Deserialize, Validate)]
#[validate(anyone)]
struct Upload {
    #[validate(required)]
    file: UploadedFile,
}

/// Prompts with the uploaded file and answers with the user message part of the given type.
async fn prompt_with_upload(Valid(form): Valid<Upload>) -> String {
    let http = client::fake().with("*", text_response("I see it"));
    agent()
        .with_instructions("You are helpful.")
        .prompt("What is in this file?")
        .attachments([File::from(form.file)])
        .provider("mistral")
        .await
        .unwrap();
    let request = http.sent().remove(0);
    let messages = messages(&request);
    messages[1]["content"][1].to_string()
}

fn upload_app() -> Application {
    crate::common::configure()
        .with_config(|config, _| {
            config.section_mut::<AiConfig>().provider_mut("mistral").insert("key".into(), "test-key".into());
        })
        .with_routing(|routing, _| {
            routing.api(|route| {
                route.post("/prompt", prompt_with_upload);
            });
        })
        .create()
}

async fn uploaded_part(app: &Application, name: &str, contents: &str, mime: &str) -> Value {
    let response = app.post("/api/prompt").attach("file", client::Attachment::from_data(contents.as_bytes().to_vec(), name).mime(mime)).await;
    response.assert_ok();
    serde_json::from_str(&response.text()).unwrap()
}

#[laravel::test(app = upload_app)]
async fn uploaded_document_maps_to_an_inline_document_url(app: Application) {
    let part = uploaded_part(&app, "notes.txt", "uploaded text contents", "text/plain").await;

    assert_eq!(
        part,
        json!({
            "type": "document_url",
            "document_url": format!("data:text/plain;base64,{}", base64("uploaded text contents")),
            "document_name": "notes.txt",
        })
    );
}

#[laravel::test(app = upload_app)]
async fn uploaded_avif_image_maps_to_an_image_url(app: Application) {
    let part = uploaded_part(&app, "shot.avif", "avif-bytes", "image/avif").await;

    assert_eq!(part, json!({"type": "image_url", "image_url": {"url": format!("data:image/avif;base64,{}", base64("avif-bytes"))}}));
}

#[laravel::test(app = app)]
async fn document_without_a_name_or_mime_type_falls_back_to_a_pdf_data_uri(_app: Application) {
    let request = prompt_with("What is in this document?", Document::from_string("nameless contents", None)).await.unwrap();

    assert_eq!(
        user_part(&request, "document_url").unwrap(),
        json!({
            "type": "document_url",
            "document_url": format!("data:application/pdf;base64,{}", base64("nameless contents")),
            "document_name": "document",
        })
    );
}

#[laravel::test(app = app)]
async fn unsupported_attachment_type_throws(_app: Application) {
    let audio = Audio::from_path(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/audio.mp3"));

    let error = prompt_with("What is in this recording?", audio).await.unwrap_err();

    assert!(
        matches!(&error, Error::InvalidArgument(message)
            if message == "Mistral only supports image and document attachments. Unsupported attachment type [LocalAudio]."),
        "{error:?}"
    );
}

#[laravel::test(app = app)]
async fn system_instructions_are_in_messages_array(_app: Application) {
    let http = client::fake().with("*", text_response("Hello"));

    AssistantAgent.prompt("Hi").provider("mistral").await.unwrap();

    let system = messages(&http.sent()[0]).into_iter().find(|m| m["role"] == "system").expect("a system message");
    assert!(system["content"].as_str().unwrap().contains("helpful assistant"));
}

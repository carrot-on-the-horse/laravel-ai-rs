//! Ported from tests/Feature/Providers/OpenRouter/MessageMappingTest.php.
//!
//! PHP's `UploadedFile::fake()` attachments go through a route here, since a Rust upload only
//! comes from a request.

use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::http::UploadedFile;
use laravel::http::client::{self, HttpFake, Request};
use laravel::testing::prelude::*;
use laravel::validation::{Valid, Validate};
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::files::{Audio, Document, File, Image};
use laravel_ai_rs::{Error, Promptable, Tool, agent};
use serde_json::{Value, json};

use crate::common::agents::AssistantAgent;
use crate::common::tools::FixedNumberGenerator;
use crate::helpers::{self, body, fake_response, fake_tool_call_response};

const RED_PNG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/images/red.png");

fn messages(request: &Request) -> Vec<Value> {
    body(request)["messages"].as_array().cloned().unwrap_or_default()
}

fn user_message(request: &Request) -> Value {
    messages(request).into_iter().find(|m| m["role"] == "user").unwrap_or_default()
}

/// The first part of the user message with the given type.
fn user_part(request: &Request, kind: &str) -> Option<Value> {
    user_message(request)["content"].as_array()?.iter().find(|p| p["type"] == kind).cloned()
}

async fn prompt_with(prompt: &str, attachment: File) -> Result<(), Error> {
    agent().with_instructions("You are helpful.").prompt(prompt).attachments([attachment]).provider("openrouter").await.map(|_| ())
}

#[laravel::test(app = helpers::app)]
async fn user_message_maps_to_chat_completions_format(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    agent().prompt("Hello there").provider("openrouter").await.unwrap();

    http.assert_sent(|request| user_message(request)["content"] == "Hello there");
}

#[laravel::test(app = helpers::app)]
async fn system_instructions_are_sent_as_system_role_message(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    AssistantAgent.prompt("Hello").provider("openrouter").await.unwrap();

    http.assert_sent(|request| {
        let messages = messages(request);
        messages[0]["role"] == "system" && messages[0]["content"].as_str().is_some_and(|c| c.contains("helpful assistant"))
    });
}

#[laravel::test(app = helpers::app)]
async fn tool_result_follow_up_maps_assistant_and_tool_result_messages(_app: Application) {
    let http = client::fake().with("*", client::sequence().push(fake_tool_call_response()).push(fake_response("The number is 72019")));

    agent()
        .with_tools([Arc::new(FixedNumberGenerator::default()) as Arc<dyn Tool>])
        .prompt("Give me a number")
        .provider("openrouter")
        .await
        .unwrap();

    let messages = messages(&http.sent()[1]);
    let assistant = messages.iter().find(|m| m["role"] == "assistant").expect("an assistant message");
    assert_eq!(assistant["tool_calls"][0]["function"]["name"], "FixedNumberGenerator");
    let tool = messages.iter().find(|m| m["role"] == "tool").expect("a tool message");
    assert_eq!(tool["tool_call_id"], "call_123");
}

#[laravel::test(app = helpers::app)]
async fn local_image_attachment_without_explicit_mime_type_detects_mime_from_file(_app: Application) {
    let http = client::fake().with("*", fake_response("I see an image"));

    prompt_with("What is in this image?", Image::from_path(RED_PNG)).await.unwrap();

    http.assert_sent(|request| {
        user_part(request, "image_url").is_some_and(|part| {
            let url = part["image_url"]["url"].as_str().unwrap_or_default();
            url.starts_with("data:image/png;base64,") && !url.contains("data:;base64,")
        })
    });
}

#[laravel::test(app = helpers::app)]
async fn base64_document_without_an_explicit_name_falls_back_to_a_mime_based_filename(_app: Application) {
    let http = client::fake().with("*", fake_response("I see a document"));

    prompt_with("What is in this document?", Document::from_base64(STANDARD.encode("fake-pdf-data"), Some("application/pdf"))).await.unwrap();

    http.assert_sent(|request| user_part(request, "file").is_some_and(|part| part["file"]["filename"] == "document.pdf"));
}

/// `openRouterAudioPart()`: the audio part of the first request sent to OpenRouter.
fn audio_part(http: &HttpFake) -> Value {
    let request = http.sent().into_iter().find(|r| r.url().starts_with("https://openrouter.ai")).expect("a request to OpenRouter");
    user_part(&request, "input_audio").unwrap_or_default()
}

#[laravel::test(app = helpers::app)]
async fn base64_audio_attachment_maps_to_input_audio_with_format_from_mime_type(_app: Application) {
    let http = client::fake().with("*", fake_response("Heard it"));

    agent()
        .prompt("Transcribe this.")
        .attachments([Audio::from_base64(STANDARD.encode("fake-audio"), Some("audio/mpeg"))])
        .provider("openrouter")
        .await
        .unwrap();

    assert_eq!(audio_part(&http), json!({"type": "input_audio", "input_audio": {"format": "mp3", "data": STANDARD.encode("fake-audio")}}));
}

#[laravel::test(app = helpers::app)]
async fn remote_audio_attachment_is_downloaded_and_sent_as_base64(_app: Application) {
    let http = client::fake()
        .with("https://example.com/note.wav", client::response().header("Content-Type", "audio/wav").body("wav-bytes"))
        .with("https://openrouter.ai/*", fake_response("Heard it"));

    agent().prompt("Transcribe this.").attachments([Audio::from_url("https://example.com/note.wav")]).provider("openrouter").await.unwrap();

    assert_eq!(audio_part(&http)["input_audio"], json!({"format": "wav", "data": STANDARD.encode("wav-bytes")}));
}

#[derive(serde::Deserialize, Validate)]
#[validate(anyone)]
struct Upload {
    #[validate(required)]
    file: UploadedFile,
}

/// Prompts with the uploaded file and answers with the user message's audio part.
async fn prompt_with_upload(Valid(form): Valid<Upload>) -> String {
    let http = client::fake().with("*", fake_response("Heard it"));
    agent().prompt("Transcribe this.").attachments([File::from(form.file)]).provider("openrouter").await.unwrap();
    audio_part(&http).to_string()
}

fn upload_app() -> Application {
    crate::common::configure()
        .with_config(|config, _| {
            config.section_mut::<AiConfig>().provider_mut("openrouter").insert("key".into(), "test-key".into());
        })
        .with_routing(|routing, _| {
            routing.api(|route| {
                route.post("/prompt", prompt_with_upload);
            });
        })
        .create()
}

#[laravel::test(app = upload_app)]
async fn uploaded_audio_file_maps_to_input_audio(app: Application) {
    let response = app.post("/api/prompt").attach("file", client::Attachment::from_data(b"mp3-bytes".to_vec(), "note.mp3").mime("audio/mpeg")).await;
    response.assert_ok();
    let part: Value = serde_json::from_str(&response.text()).unwrap();

    assert_eq!(part["input_audio"], json!({"format": "mp3", "data": STANDARD.encode("mp3-bytes")}));
}

#[laravel::test(app = helpers::app)]
async fn provider_stored_attachments_are_rejected(_app: Application) {
    for attachment in [Document::from_id("or_file_abc123"), Image::from_id("or_file_abc123")] {
        let _http = client::fake().with("*", fake_response("Hello"));

        let error = prompt_with("What is in this file?", attachment).await.expect_err("provider-stored attachments are rejected");

        assert!(
            matches!(&error, Error::InvalidArgument(message) if message == "Provider-stored attachments are not supported by OpenRouter; uploaded files may only be loaded into a sandbox container by the shell tool."),
            "{error:?}"
        );
    }
}

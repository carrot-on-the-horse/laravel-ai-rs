//! Ported from tests/Feature/Providers/Gemini/MessageMappingTest.php.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::config::filesystems::{Filesystems, LocalDisk};
use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::files::{Audio, Document, File, Image, Video};
use laravel_ai_rs::messages::{AssistantMessage, Message};
use laravel_ai_rs::responses::data::{ToolCall, ToolResult};
use laravel_ai_rs::{Promptable, agent};
use serde_json::{Map, Value, json};

use crate::common::agents::AssistantAgent;
use crate::common::gemini::{self, body, text_response};

const HOST: &str = "generativelanguage.googleapis.com/*";
const RED_PNG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/images/red.png");

/// `geminiRequestBody()`: the first request sent to Gemini.
fn gemini_request(http: &client::HttpFake) -> Request {
    http.sent().into_iter().find(|r| r.url().contains("generativelanguage.googleapis.com")).expect("a Gemini request")
}

/// `geminiInputBlock()`: the first content block of the given type in any input step.
fn input_block(http: &client::HttpFake, ty: &str) -> Option<Value> {
    body(&gemini_request(http))["input"]
        .as_array()?
        .iter()
        .flat_map(|step| step["content"].as_array().cloned().unwrap_or_default())
        .find(|block| block["type"] == ty)
}

fn types(input: &Value) -> Vec<String> {
    input.as_array().into_iter().flatten().map(|s| s["type"].as_str().unwrap_or_default().to_string()).collect()
}

async fn prompt_with_history(history: Vec<Message>, prompt: &str) {
    agent().with_instructions("You are a helpful assistant.").with_messages(history).prompt(prompt).provider("gemini").await.unwrap();
}

async fn prompt_with(prompt: &str, attachment: File) {
    agent().with_instructions("You are helpful.").prompt(prompt).attachments([attachment]).provider("gemini").await.unwrap();
}

#[laravel::test(app = gemini::app)]
async fn user_message_maps_to_a_user_input_step(_app: Application) {
    let http = client::fake().with(HOST, text_response("Hello"));

    AssistantAgent.prompt("What is Laravel?").provider("gemini").await.unwrap();

    let step = body(&gemini_request(&http))["input"][0].clone();
    assert_eq!(step["type"], "user_input");
    assert_eq!(step["content"], json!([{"type": "text", "text": "What is Laravel?"}]));
}

#[laravel::test(app = gemini::app)]
async fn tool_result_follow_up_maps_a_function_call_and_function_result_step(_app: Application) {
    let http = client::fake().with(HOST, text_response("The number is 72019"));

    prompt_with_history(
        vec![
            Message::user("Generate a number"),
            Message::assistant_with_tool_calls("", vec![ToolCall::new("call_123", "FixedNumberGenerator", Map::new()).with_result_id("call_123")]),
            Message::tool_results(vec![ToolResult::new("call_123", "FixedNumberGenerator", Map::new(), 123)]),
        ],
        "Follow up",
    )
    .await;

    assert_eq!(http.sent().len(), 1);
    let input = body(&http.sent()[0])["input"].as_array().cloned().unwrap();
    let call = input.iter().find(|s| s["type"] == "function_call").expect("Follow-up should include a function_call step");
    let result = input.iter().find(|s| s["type"] == "function_result").expect("Follow-up should include a function_result step");
    assert_eq!(call["name"], "FixedNumberGenerator");
    assert_eq!(call["id"], "call_123");
    assert_eq!(result["call_id"], "call_123");
    assert_eq!(result["name"], "FixedNumberGenerator");
    assert!(result["result"].is_array(), "Tool results must be a sequential array");
    assert_eq!(result["result"][0]["type"], "text");
}

#[laravel::test(app = gemini::app)]
async fn prior_assistant_tool_call_sends_its_arguments_as_an_object(_app: Application) {
    let http = client::fake().with(HOST, text_response("OK"));

    prompt_with_history(
        vec![
            Message::user("Generate a number"),
            Message::assistant_with_tool_calls("", vec![ToolCall::new("call_123", "FixedNumberGenerator", Map::new()).with_result_id("call_123")]),
        ],
        "And again",
    )
    .await;

    assert!(String::from_utf8_lossy(http.sent()[0].body()).contains(r#""arguments":{}"#));
}

#[laravel::test(app = gemini::app)]
async fn prior_assistant_steps_are_replayed_to_gemini_verbatim(_app: Application) {
    let http = client::fake().with(HOST, text_response("OK"));
    let replayed = vec![
        json!({"type": "thought", "summary": [{"type": "text", "text": "Thinking."}], "signature": "sig_123"}),
        json!({"type": "function_call", "id": "call_123", "name": "FixedNumberGenerator", "arguments": []}),
    ];

    prompt_with_history(
        vec![
            Message::user("Generate a number"),
            Message::Assistant(AssistantMessage {
                content: String::new(),
                tool_calls: vec![ToolCall::new("call_123", "FixedNumberGenerator", Map::new()).with_result_id("call_123")],
                replay_blocks: replayed.clone(),
                replay_blocks_provider: None,
            }),
        ],
        "And again",
    )
    .await;

    let request = &http.sent()[0];
    assert_eq!(body(request)["input"][1], replayed[0]);
    assert!(
        String::from_utf8_lossy(request.body())
            .contains(r#"{"type":"function_call","id":"call_123","name":"FixedNumberGenerator","arguments":{}}"#)
    );
}

#[laravel::test(app = gemini::app)]
async fn a_rebuilt_assistant_turn_with_text_opens_with_its_thought_step(_app: Application) {
    let http = client::fake().with(HOST, text_response("OK"));
    let call = ToolCall { thought_signature: Some("sig_123".into()), ..ToolCall::new("call_123", "FixedNumberGenerator", Map::new()).with_result_id("call_123") };

    prompt_with_history(
        vec![
            Message::user("Generate a number"),
            Message::assistant_with_tool_calls("Let me generate one.", vec![call]),
            Message::tool_results(vec![ToolResult::new("call_123", "FixedNumberGenerator", Map::new(), 123).with_result_id("call_123")]),
        ],
        "And again",
    )
    .await;

    let input = body(&gemini_request(&http))["input"].clone();
    assert_eq!(types(&input), ["user_input", "thought", "model_output", "function_call", "function_result", "user_input"]);
    assert_eq!(input[1], json!({"type": "thought", "signature": "sig_123"}));
}

#[laravel::test(app = gemini::app)]
async fn local_image_attachment_without_explicit_mime_type_detects_mime_from_file(_app: Application) {
    let http = client::fake().with(HOST, text_response("I see an image"));

    prompt_with("What is in this image?", Image::from_path(RED_PNG)).await;

    assert_eq!(input_block(&http, "image").unwrap()["mime_type"], "image/png");
}

#[laravel::test(app = gemini::app)]
async fn an_attachment_only_message_sends_no_text_block(_app: Application) {
    let http = client::fake().with(HOST, text_response("I see an image"));

    prompt_with("", Image::from_path(RED_PNG)).await;

    let content = body(&gemini_request(&http))["input"][0]["content"].clone();
    assert_eq!(content.as_array().unwrap().len(), 1);
    assert_eq!(content[0]["type"], "image");
}

#[laravel::test(app = gemini::app)]
async fn base64_pdf_document_maps_to_a_document_block(_app: Application) {
    let http = client::fake().with(HOST, text_response("I see a PDF"));

    prompt_with("What is in this PDF?", Document::from_base64(STANDARD.encode("fake-pdf-content"), Some("application/pdf"))).await;

    let block = input_block(&http, "document").unwrap();
    assert_eq!(block["mime_type"], "application/pdf");
    assert_eq!(block["data"], STANDARD.encode("fake-pdf-content"));
}

#[laravel::test(app = gemini::app)]
async fn base64_video_attachment_maps_to_a_video_block(_app: Application) {
    let http = client::fake().with(HOST, text_response("I see a video"));

    prompt_with("What is in this video?", Video::from_base64(STANDARD.encode("fake-video-content"), Some("video/mp4"))).await;

    let block = input_block(&http, "video").unwrap();
    assert_eq!(block["mime_type"], "video/mp4");
    assert_eq!(block["data"], STANDARD.encode("fake-video-content"));
}

async fn assert_remote_fetched(file: File, mime: &str, bytes: &str, ty: &str) {
    let http = client::fake()
        .with("example.com/*", client::response().header("Content-Type", mime).body(bytes.to_string()))
        .with(HOST, text_response("I see it"));

    prompt_with("What is in this file?", file).await;

    let block = input_block(&http, ty).unwrap();
    assert_eq!(block["mime_type"], mime);
    assert_eq!(block["data"], STANDARD.encode(bytes));
}

#[laravel::test(app = gemini::app)]
async fn remote_image_url_is_fetched_and_mapped_to_an_image_block(_app: Application) {
    assert_remote_fetched(Image::from_url("https://example.com/photo.png").with_mime_type("image/png"), "image/png", "fake-image-bytes", "image")
        .await;
}

#[laravel::test(app = gemini::app)]
async fn remote_pdf_url_is_fetched_and_mapped_to_a_document_block(_app: Application) {
    let file = Document::from_url("https://example.com/report.pdf").with_mime_type("application/pdf");
    assert_remote_fetched(file, "application/pdf", "fake-pdf-bytes", "document").await;
}

#[laravel::test(app = gemini::app)]
async fn remote_audio_url_is_fetched_and_mapped_to_an_audio_block(_app: Application) {
    assert_remote_fetched(Audio::from_url("https://example.com/clip.mp3").with_mime_type("audio/mp3"), "audio/mp3", "fake-audio-bytes", "audio")
        .await;
}

fn docs_app() -> Application {
    crate::common::configure()
        .with_config(|config, _| {
            config.section_mut::<Filesystems>().add_disk("docs", LocalDisk::new("storage/app/docs"));
        })
        .create()
}

#[laravel::test(app = docs_app)]
async fn stored_text_document_sends_real_mime_type(_app: Application) {
    let http = client::fake().with(HOST, text_response("Hello"));
    let disk = laravel::storage::fake("docs").unwrap();
    disk.put("notes.txt", "stored text contents").await.unwrap();

    prompt_with("Read this.", Document::from_storage("notes.txt", Some("docs"))).await;

    let block = input_block(&http, "document").unwrap();
    assert_eq!(block["mime_type"], "text/plain");
    assert_eq!(block["data"], STANDARD.encode("stored text contents"));
}

#[laravel::test(app = gemini::app)]
async fn system_instructions_are_not_part_of_the_input_steps(_app: Application) {
    let http = client::fake().with(HOST, text_response("Hello"));

    AssistantAgent.prompt("Hi").provider("gemini").await.unwrap();

    let body = body(&gemini_request(&http));
    assert!(!types(&body["input"]).contains(&"system".to_string()));
    assert!(body.get("system_instruction").is_some());
}

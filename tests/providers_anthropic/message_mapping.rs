//! Ported from tests/Feature/Providers/Anthropic/MessageMappingTest.php.
//!
//! PHP calls the gateway's private `mapMessages()` through reflection. These tests send the
//! messages as conversation history and read the mapped request instead.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::config::filesystems::{Filesystems, LocalDisk};
use laravel::http::UploadedFile;
use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel::validation::{Valid, Validate};
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::files::{Document, File, Image};
use laravel_ai_rs::messages::{AssistantMessage, Message};
use laravel_ai_rs::responses::data::{ToolCall, ToolResult};
use laravel_ai_rs::{Error, Lab, Promptable, agent};
use serde_json::{Map, Value, json};

use crate::common::agents::{AssistantAgent, ToolUsingAgent};
use crate::common::anthropic::{self, body, text_response, tool_call_response};

const RED_PNG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/images/red.png");

/// The first content block of the first message.
fn first_block(request: &Request) -> Value {
    body(request)["messages"][0]["content"][0].clone()
}

/// Every content block of every message, flattened.
fn blocks(request: &Request) -> Vec<Value> {
    body(request)["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .flat_map(|message| message["content"].as_array().cloned().unwrap_or_default())
        .collect()
}

fn types(content: &Value) -> Vec<String> {
    content.as_array().into_iter().flatten().map(|block| block["type"].as_str().unwrap_or_default().to_string()).collect()
}

fn args(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}

async fn prompt_with(prompt: &str, attachment: File) -> Result<(), Error> {
    agent().with_instructions("You are helpful.").prompt(prompt).attachments([attachment]).provider("anthropic").await.map(|_| ())
}

/// Sends `history` ahead of a new prompt and returns how the first history message was mapped.
async fn map_history(history: Vec<Message>) -> Value {
    let http = client::fake().with("api.anthropic.com/*", text_response("ok"));
    agent().with_instructions("You are helpful.").with_messages(history).prompt("next").provider("anthropic").await.unwrap();
    body(&http.sent()[0])["messages"][0].clone()
}

fn assistant_with_blocks(content: &str, replay_blocks: Vec<Value>) -> Message {
    Message::Assistant(AssistantMessage { content: content.into(), replay_blocks, ..Default::default() })
}

#[laravel::test(app = anthropic::app)]
async fn user_message_maps_to_anthropic_format(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    AssistantAgent.prompt("What is Laravel?").provider("anthropic").await.unwrap();

    http.assert_sent(|request| {
        let user = &body(request)["messages"][0];
        user["role"] == "user" && user["content"][0]["type"] == "text" && user["content"][0]["text"] == "What is Laravel?"
    });
}

#[laravel::test(app = anthropic::app)]
async fn tool_result_follow_up_maps_assistant_and_tool_result_messages(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence().push(tool_call_response("FixedNumberGenerator")).push(text_response("The number is 72019")),
    );

    ToolUsingAgent::fixed().prompt("Generate a number").provider("anthropic").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    let messages = body(&sent[1])["messages"].as_array().cloned().unwrap();

    let find = |role: &str, ty: &str| {
        messages.iter().filter(|m| m["role"] == role).flat_map(|m| m["content"].as_array().cloned().unwrap_or_default()).find(|b| b["type"] == ty)
    };
    let tool_use = find("assistant", "tool_use").expect("Follow-up should include assistant message");
    let tool_result = find("user", "tool_result").expect("Follow-up should include tool result message");

    assert_eq!(tool_use["name"], "FixedNumberGenerator");
    assert!(tool_use.get("input").is_some());
    assert_eq!(tool_result["tool_use_id"], tool_use["id"]);
    assert!(!tool_result["content"].as_str().unwrap_or_default().is_empty());
    assert!(tool_result.get("is_error").is_none());
}

#[laravel::test(app = anthropic::app)]
async fn failed_tool_result_is_flagged_as_an_error(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence().push(tool_call_response("FixedNumberGenerator")).push(text_response("The tool failed")),
    );

    ToolUsingAgent { fixed: true, tool_throws_exception: true }.prompt("Generate a number").provider("anthropic").await.unwrap();

    let tool_result = blocks(&http.sent()[1]).into_iter().find(|b| b["type"] == "tool_result").unwrap();
    assert_eq!(tool_result["content"], "The tool call failed: Forced to throw exception.");
    assert_eq!(tool_result["is_error"], true);
}

#[laravel::test(app = anthropic::app)]
async fn failed_tool_result_from_a_stored_conversation_is_flagged_as_an_error(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("ok"));

    let mut failed = ToolResult::new("toolu_123", "FixedNumberGenerator", Map::new(), "The tool call failed: boom.");
    failed.failed = true;

    agent()
        .with_messages([
            Message::user("Generate a number"),
            Message::assistant_with_tool_calls("", vec![ToolCall::new("toolu_123", "FixedNumberGenerator", Map::new())]),
            Message::tool_results(vec![failed]),
        ])
        .prompt("Try again")
        .provider("anthropic")
        .await
        .unwrap();

    http.assert_sent(|request| blocks(request).iter().find(|b| b["type"] == "tool_result").is_some_and(|b| b["is_error"] == true));
}

#[laravel::test(app = anthropic::app)]
async fn local_image_attachment_without_explicit_mime_type_detects_mime_from_file(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("I see an image"));

    prompt_with("What is in this image?", Image::from_path(RED_PNG)).await.unwrap();

    http.assert_sent(|request| {
        body(request)["messages"][0]["content"]
            .as_array()
            .and_then(|content| content.iter().find(|b| b["type"] == "image").cloned())
            .is_some_and(|image| image["source"]["type"] == "base64" && image["source"]["media_type"] == "image/png")
    });
}

#[laravel::test(app = anthropic::app)]
async fn base64_pdf_document_maps_to_document_content_block(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("I see a PDF"));

    prompt_with("What is in this PDF?", Document::from_base64(STANDARD.encode("fake-pdf-content"), Some("application/pdf"))).await.unwrap();

    http.assert_sent(|request| {
        let block = first_block(request);
        block["type"] == "document"
            && block["source"]["type"] == "base64"
            && block["source"]["media_type"] == "application/pdf"
            && block["source"]["data"] == STANDARD.encode("fake-pdf-content")
    });
}

fn is_text_source(block: &Value, data: &str) -> bool {
    block["source"]["type"] == "text" && block["source"]["media_type"] == "text/plain" && block["source"]["data"] == data
}

#[laravel::test(app = anthropic::app)]
async fn base64_text_document_maps_to_text_source_block(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    prompt_with("Read this.", Document::from_string("hello world", Some("text/plain"))).await.unwrap();

    http.assert_sent(|request| {
        let block = first_block(request);
        block["type"] == "document" && is_text_source(&block, "hello world")
    });
}

fn docs_app() -> Application {
    crate::common::configure()
        .with_config(|config, _| {
            config.section_mut::<Filesystems>().add_disk("docs", LocalDisk::new("storage/app/docs"));
            let settings = config.section_mut::<AiConfig>().providers.get_mut("anthropic").expect("anthropic is configured");
            settings.insert("key".into(), "test-key".into());
        })
        .create()
}

#[laravel::test(app = docs_app)]
async fn stored_text_document_maps_to_text_source_block(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));
    let disk = laravel::storage::fake("docs").unwrap();
    disk.put("notes.txt", "stored text contents").await.unwrap();

    prompt_with("Analyze the attached record.", Document::from_storage("notes.txt", Some("docs"))).await.unwrap();

    http.assert_sent(|request| {
        let block = first_block(request);
        block["type"] == "document" && is_text_source(&block, "stored text contents")
    });
}

#[laravel::test(app = anthropic::app)]
async fn base64_text_document_that_is_not_plain_text_is_sent_as_plain_text(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    prompt_with("Read this.", Document::from_string("email,state\na@b.it,ongoing\n", Some("text/csv"))).await.unwrap();

    http.assert_sent(|request| is_text_source(&first_block(request), "email,state\na@b.it,ongoing\n"));
}

#[laravel::test(app = anthropic::app)]
async fn local_text_document_maps_to_text_source_block(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));
    let path = std::env::temp_dir().join(format!("ai-{}.txt", std::process::id()));
    std::fs::write(&path, "local text contents").unwrap();

    let result = prompt_with("Read this.", Document::from_path(path.to_str().unwrap())).await;
    let _ = std::fs::remove_file(&path);
    result.unwrap();

    http.assert_sent(|request| {
        let block = first_block(request);
        block["type"] == "document"
            && block["source"]["type"] == "text"
            && block["source"]["media_type"].as_str().is_some_and(|mime| mime.starts_with("text/"))
            && block["source"]["data"] == "local text contents"
    });
}

#[derive(serde::Deserialize, Validate)]
#[validate(anyone)]
struct Upload {
    #[validate(required)]
    file: UploadedFile,
}

async fn prompt_with_upload(Valid(form): Valid<Upload>) -> String {
    let response = agent()
        .with_instructions("You are helpful.")
        .prompt("What is in this file?")
        .attachments([File::from(form.file)])
        .provider("anthropic")
        .await
        .unwrap();
    response.text.clone()
}

fn upload_app() -> Application {
    crate::common::configure()
        .with_config(|config, _| {
            let settings = config.section_mut::<AiConfig>().providers.get_mut("anthropic").expect("anthropic is configured");
            settings.insert("key".into(), "test-key".into());
        })
        .with_routing(|routing, _| {
            routing.api(|route| {
                route.post("/prompt", prompt_with_upload);
            });
        })
        .create()
}

#[laravel::test(app = upload_app)]
async fn uploaded_text_file_maps_to_text_source_block(app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Read it"));

    app.post("/api/prompt").attach("file", client::Attachment::from_data("uploaded text contents", "notes.txt")).await.assert_ok();

    http.assert_sent(|request| {
        let block = first_block(request);
        block["type"] == "document" && block["source"]["type"] == "text" && block["source"]["data"] == "uploaded text contents"
    });
}

#[laravel::test(app = upload_app)]
async fn uploaded_text_file_that_is_not_plain_text_is_sent_as_plain_text(app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Read it"));

    app.post("/api/prompt")
        .attach("file", client::Attachment::from_data("email,state\na@b.it,ongoing\n", "leads.csv"))
        .await
        .assert_ok();

    http.assert_sent(|request| is_text_source(&first_block(request), "email,state\na@b.it,ongoing\n"));
}

#[laravel::test(app = anthropic::app)]
async fn json_document_is_sent_as_plain_text(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    prompt_with("Read this.", Document::from_string(r#"{"state":"ongoing"}"#, Some("application/json"))).await.unwrap();

    http.assert_sent(|request| is_text_source(&first_block(request), r#"{"state":"ongoing"}"#));
}

#[laravel::test(app = anthropic::app)]
async fn document_that_is_neither_pdf_nor_plain_text_is_rejected_before_sending(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    let docx = Document::from_string(
        "PK\x03\x04\x14\x00\x00\x00\x08\x00",
        Some("application/vnd.openxmlformats-officedocument.wordprocessingml.document"),
    );
    let error = prompt_with("Read this.", docx).await.unwrap_err();

    assert!(matches!(&error, Error::InvalidArgument(message) if message.contains("must be converted first")), "{error:?}");
    http.assert_sent_count(0);
}

#[laravel::test(app = anthropic::app)]
async fn yaml_document_is_sent_as_plain_text(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    prompt_with("Read this.", Document::from_string("state: ongoing\n", Some("application/x-yaml"))).await.unwrap();

    http.assert_sent(|request| is_text_source(&first_block(request), "state: ongoing\n"));
}

#[laravel::test(app = anthropic::app)]
async fn pdf_document_without_a_mime_type_is_detected_from_its_bytes(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));
    let pdf: &[u8] = b"%PDF-1.4\n\x00binary";

    prompt_with("Read this.", Document::from_base64(STANDARD.encode(pdf), None)).await.unwrap();

    http.assert_sent(|request| {
        let block = first_block(request);
        block["source"]["type"] == "base64" && block["source"]["media_type"] == "application/pdf" && block["source"]["data"] == STANDARD.encode(pdf)
    });
}

#[laravel::test(app = anthropic::app)]
async fn remote_pdf_document_is_sent_as_a_url_source(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    prompt_with("Read this.", Document::from_url("https://example.com/report.pdf")).await.unwrap();

    http.assert_sent(|request| first_block(request)["source"] == json!({"type": "url", "url": "https://example.com/report.pdf"}));
}

#[laravel::test(app = anthropic::app)]
async fn remote_text_document_is_fetched_and_inlined_because_a_url_source_is_pdf_only(_app: Application) {
    let http = client::fake()
        .with("example.com/*", client::response().header("Content-Type", "text/csv").body("email,state\na@b.it,ongoing\n"))
        .with("api.anthropic.com/*", text_response("Hello"));

    prompt_with("Read this.", Document::from_url("https://example.com/leads.csv")).await.unwrap();

    http.assert_sent(|request| {
        request.url() == "https://api.anthropic.com/v1/messages" && is_text_source(&first_block(request), "email,state\na@b.it,ongoing\n")
    });
}

#[laravel::test(app = docs_app)]
async fn stored_document_carries_its_filename_as_the_document_title(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));
    let disk = laravel::storage::fake("docs").unwrap();
    disk.put("leads.csv", "email,state\na@b.it,ongoing\n").await.unwrap();

    prompt_with("Read this.", Document::from_storage("leads.csv", Some("docs"))).await.unwrap();

    http.assert_sent(|request| first_block(request)["title"] == "leads.csv");
}

#[laravel::test(app = anthropic::app)]
async fn document_attachment_provider_options_are_forwarded_to_the_content_block(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    let document = Document::from_string("hello world", Some("text/plain"))
        .with_provider_options(json!({"citations": {"enabled": true}, "cache_control": {"type": "ephemeral"}}));
    prompt_with("Read this.", document).await.unwrap();

    http.assert_sent(|request| {
        let block = first_block(request);
        block["type"] == "document"
            && block["source"]["data"] == "hello world"
            && block["citations"] == json!({"enabled": true})
            && block["cache_control"] == json!({"type": "ephemeral"})
    });
}

#[laravel::test(app = anthropic::app)]
async fn image_attachment_provider_options_are_forwarded_to_the_content_block(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("I see an image"));

    let image = Image::from_path(RED_PNG).with_provider_options(json!({"cache_control": {"type": "ephemeral", "ttl": "1h"}}));
    prompt_with("What is in this image?", image).await.unwrap();

    http.assert_sent(|request| {
        let block = first_block(request);
        block["type"] == "image"
            && block["source"]["media_type"] == "image/png"
            && block["cache_control"] == json!({"type": "ephemeral", "ttl": "1h"})
    });
}

#[laravel::test(app = anthropic::app)]
async fn attachment_provider_options_resolve_from_a_closure_scoped_to_the_provider(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    let document = Document::from_string("hello world", Some("text/plain")).with_provider_options_using(|provider| {
        match Lab::try_from_str(provider) {
            Some(Lab::Anthropic) => json!({"context": "Quarterly notes"}),
            _ => json!({}),
        }
    });
    prompt_with("Read this.", document).await.unwrap();

    http.assert_sent(|request| first_block(request)["context"] == "Quarterly notes");
}

#[laravel::test(app = anthropic::app)]
async fn attachment_provider_options_do_not_overwrite_the_content_block_structure(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    let document = Document::from_string("hello world", Some("text/plain"))
        .with_provider_options(json!({"type": "image", "source": {"type": "url", "url": "https://example.com"}}));
    prompt_with("Read this.", document).await.unwrap();

    http.assert_sent(|request| {
        let block = first_block(request);
        block["type"] == "document" && block["source"] == json!({"type": "text", "media_type": "text/plain", "data": "hello world"})
    });
}

#[laravel::test(app = upload_app)]
async fn uploaded_pdf_file_maps_to_document_content_block(app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("I see a PDF"));

    app.post("/api/prompt")
        .attach("file", client::Attachment::fake("report.pdf", 100).mime("application/pdf"))
        .await
        .assert_ok()
        .assert_see("I see a PDF");

    http.assert_sent(|request| {
        let block = first_block(request);
        block["type"] == "document" && block["source"]["type"] == "base64" && block["source"]["media_type"] == "application/pdf"
    });
}

#[laravel::test(app = anthropic::app)]
async fn empty_tool_arguments_serialize_as_object_on_assistant_replay(_app: Application) {
    let mapped = map_history(vec![Message::assistant_with_tool_calls("Listing.", vec![ToolCall::new("toolu_empty", "ListTool", Map::new())])]).await;

    let tool_use = mapped["content"].as_array().unwrap().iter().find(|b| b["type"] == "tool_use").cloned().unwrap();
    assert_eq!(tool_use["input"], json!({}));
}

#[laravel::test(app = anthropic::app)]
async fn non_empty_tool_arguments_preserve_shape_on_assistant_replay(_app: Application) {
    let call = ToolCall::new("toolu_args", "SearchTool", args(json!({"query": "test"})));
    let mapped = map_history(vec![Message::assistant_with_tool_calls("Searching.", vec![call])]).await;

    let tool_use = mapped["content"].as_array().unwrap().iter().find(|b| b["type"] == "tool_use").cloned().unwrap();
    assert_eq!(tool_use["input"], json!({"query": "test"}));
}

#[laravel::test(app = anthropic::app)]
async fn assistant_message_with_replay_blocks_is_replayed_verbatim_preserving_order(_app: Application) {
    let blocks = vec![
        json!({"type": "text", "text": "Let me consult the advisor."}),
        json!({"type": "server_tool_use", "id": "srvtoolu_abc", "name": "advisor", "input": []}),
        json!({
            "type": "advisor_tool_result",
            "tool_use_id": "srvtoolu_abc",
            "content": {"type": "advisor_result", "text": "Use a channel-based coordination pattern."},
        }),
        json!({"type": "tool_use", "id": "toolu_xyz", "name": "write_file", "input": {"path": "worker.go"}}),
        json!({"type": "text", "text": "Here's the implementation."}),
    ];

    let mapped = map_history(vec![assistant_with_blocks("Here's the implementation.", blocks)]).await;

    assert_eq!(mapped["role"], "assistant");
    assert_eq!(types(&mapped["content"]), ["text", "server_tool_use", "advisor_tool_result", "tool_use", "text"]);
    assert_eq!(mapped["content"][1]["input"], json!({}));
}

fn server_block_response(content: Value) -> client::FakeResponse {
    client::response().json(json!({
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": content,
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }))
}

fn first_assistant(messages: &[Message]) -> AssistantMessage {
    messages
        .iter()
        .find_map(|message| match message {
            Message::Assistant(assistant) => Some(assistant.clone()),
            _ => None,
        })
        .expect("the response has an assistant message")
}

#[laravel::test(app = anthropic::app)]
async fn parsed_response_populates_replay_blocks_on_the_assistant_message(_app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        server_block_response(json!([
            {"type": "text", "text": "Consulted the advisor."},
            {"type": "server_tool_use", "id": "srvtoolu_1", "name": "advisor", "input": {}},
            {"type": "advisor_tool_result", "tool_use_id": "srvtoolu_1", "content": {"type": "advisor_result", "text": "Proceed."}},
            {"type": "text", "text": "Done."},
        ])),
    );

    let response = AssistantAgent.prompt("hi").provider("anthropic").await.unwrap();
    let blocks = first_assistant(&response.messages).replay_blocks;

    assert_eq!(blocks.len(), 4);
    assert_eq!(blocks[0], json!({"type": "text", "text": "Consulted the advisor."}));
    assert_eq!(blocks[1]["type"], "server_tool_use");
    assert_eq!(blocks[1]["id"], "srvtoolu_1");
    assert_eq!(blocks[1]["name"], "advisor");
    assert_eq!(
        blocks[2],
        json!({"type": "advisor_tool_result", "tool_use_id": "srvtoolu_1", "content": {"type": "advisor_result", "text": "Proceed."}})
    );
    assert_eq!(blocks[3], json!({"type": "text", "text": "Done."}));
}

#[laravel::test(app = anthropic::app)]
async fn assistant_message_produced_by_parser_round_trips_through_mapping_with_server_blocks_intact(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(server_block_response(json!([
                {"type": "text", "text": "Searching."},
                {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "laravel ai"}},
                {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": [{"title": "Laravel", "url": "https://laravel.com"}]},
                {"type": "text", "text": "Found it."},
            ])))
            .push(text_response("ok")),
    );

    let response = AssistantAgent.prompt("search laravel").provider("anthropic").await.unwrap();
    let assistant = first_assistant(&response.messages);

    agent().with_messages([Message::Assistant(assistant)]).prompt("next").provider("anthropic").await.unwrap();

    let content = body(&http.sent()[1])["messages"][0]["content"].clone();
    assert_eq!(content.as_array().unwrap().len(), 4);
    assert_eq!(content[0], json!({"type": "text", "text": "Searching."}));
    assert_eq!(content[1]["type"], "server_tool_use");
    assert_eq!(content[1]["id"], "srvtoolu_1");
    assert_eq!(content[1]["name"], "web_search");
    assert_eq!(content[1]["input"], json!({"query": "laravel ai"}));
    assert_eq!(
        content[2],
        json!({"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": [{"title": "Laravel", "url": "https://laravel.com"}]})
    );
    assert_eq!(content[3], json!({"type": "text", "text": "Found it."}));
}

#[laravel::test(app = anthropic::app)]
async fn assistant_message_without_replay_blocks_falls_back_to_text_plus_tool_calls_rebuild(_app: Application) {
    let mapped = map_history(vec![Message::assistant("Hello")]).await;

    assert_eq!(mapped["role"], "assistant");
    assert_eq!(mapped["content"], json!([{"type": "text", "text": "Hello"}]));
}

#[laravel::test(app = anthropic::app)]
async fn thinking_and_redacted_thinking_blocks_are_preserved_on_replay(_app: Application) {
    let blocks = vec![
        json!({"type": "thinking", "thinking": "Considering options.", "signature": "sig_1"}),
        json!({"type": "redacted_thinking", "data": "opaque"}),
        json!({"type": "text", "text": "Answer."}),
    ];

    let mapped = map_history(vec![assistant_with_blocks("Answer.", blocks.clone())]).await;

    assert_eq!(mapped["content"], Value::Array(blocks));
}

#[laravel::test(app = anthropic::app)]
async fn system_instructions_are_not_in_messages_array(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    AssistantAgent.prompt("Hi").provider("anthropic").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["messages"].as_array().unwrap().iter().all(|m| m["role"] != "system") && body["system"].is_string()
    });
}

#[laravel::test(app = anthropic::app)]
async fn another_provider_reasoning_on_a_replayed_tool_call_is_dropped_rather_than_rebuilt_as_a_thinking_block(_app: Application) {
    let call = ToolCall::new("toolu_1", "getWeather", args(json!({"city": "Lisbon"})))
        .with_reasoning("rs_1", json!([{"type": "summary_text", "text": "They want the weather."}]));

    let mapped = map_history(vec![Message::assistant_with_tool_calls("Checking.", vec![call])]).await;

    assert_eq!(types(&mapped["content"]), ["text", "tool_use"]);
}

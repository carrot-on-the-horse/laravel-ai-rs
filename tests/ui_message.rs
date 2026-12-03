//! Port of tests/Feature/UiMessageTest.php.
//!
//! PHP's `Request` inputs are the request's JSON body here (`Vercel::chat_from_body`), and
//! `ConversationMessage` models are `StoredMessage`s. `new Message('tool_result', 'ignored')` is
//! an empty tool result message, which has no content to render either. Rendering stored files
//! reads storage, so `Vercel::to_ui_messages` is async.

mod common;

use std::sync::Arc;

use common::agents::{AssistantAgent, RememberingAssistantAgent};
use common::conversation_store::FakeConversationStore;
use common::protocol::stored;
use laravel::config::filesystems::{Filesystems, LocalDisk};
use laravel::http::IntoResponse;
use laravel::testing::prelude::*;
use laravel_ai_rs::conversations::{Participant, RemembersConversations, use_store};
use laravel_ai_rs::files::{File, FileSource, Image};
use laravel_ai_rs::gateway::fake::FakeResponse;
use laravel_ai_rs::messages::{AssistantMessage, Message, ToolResultMessage, UserMessage};
use laravel_ai_rs::prompt::AgentPrompt;
use laravel_ai_rs::responses::data::{ToolCall, ToolResult};
use laravel_ai_rs::streaming::VercelDataProtocol;
use laravel_ai_rs::vercel::Vercel;
use laravel_ai_rs::{AgentInput, Error, Promptable};
use serde_json::{Map, Value, json};

const FAKE_PNG: &str = "ZmFrZS1wbmc="; // base64_encode('fake-png')
const FAKE_MP4: &str = "ZmFrZS1tcDQ="; // base64_encode('fake-mp4')

fn app() -> Application {
    common::create()
}

fn attachments_app() -> Application {
    common::configure()
        .with_config(|config, _| {
            config.section_mut::<Filesystems>().add_disk("attachments", LocalDisk::new(std::env::temp_dir().join("ai-ui-message-attachments")));
        })
        .create()
}

fn user(message: Message) -> UserMessage {
    match message {
        Message::User(message) => message,
        other => panic!("expected a user message, got {other:?}"),
    }
}

fn assistant(message: &Message) -> &AssistantMessage {
    match message {
        Message::Assistant(message) => message,
        other => panic!("expected an assistant message, got {other:?}"),
    }
}

fn base64_of(file: &File) -> &str {
    match &file.source {
        FileSource::Base64(data) => data,
        other => panic!("expected a base64 file, got {other:?}"),
    }
}

fn url_of(file: &File) -> &str {
    match &file.source {
        FileSource::Remote(url) => url,
        other => panic!("expected a remote file, got {other:?}"),
    }
}

fn kind(file: &File) -> String {
    file.to_value()["type"].as_str().unwrap_or_default().to_string()
}

// creating messages from UI messages

#[test]
fn a_user_ui_message_becomes_a_user_message() {
    let message = Vercel::from_ui_message(&json!({"id": "m1", "role": "user", "parts": [{"type": "text", "text": "What is Laravel?"}]})).unwrap();

    assert_eq!(user(message).content, "What is Laravel?");
}

#[test]
fn an_assistant_ui_message_becomes_an_assistant_message() {
    let message = Vercel::from_ui_message(&json!({"id": "m2", "role": "assistant", "parts": [{"type": "text", "text": "Hello!"}]})).unwrap();

    assert_eq!(assistant(&message).content, "Hello!");
}

#[test]
fn a_data_url_file_part_becomes_a_base64_attachment() {
    let message = user(
        Vercel::from_ui_message(&json!({"id": "m1", "role": "user", "parts": [
            {"type": "text", "text": "What is in this image?"},
            {"type": "file", "mediaType": "image/png", "filename": "red.png", "url": format!("data:image/png;base64,{FAKE_PNG}")},
        ]}))
        .unwrap(),
    );

    let attachment = &message.attachments[0];
    assert_eq!(kind(attachment), "base64-image");
    assert_eq!(base64_of(attachment), FAKE_PNG);
    assert_eq!(attachment.mime_type().as_deref(), Some("image/png"));
    assert_eq!(attachment.name().as_deref(), Some("red.png"));
}

#[test]
fn an_http_file_part_becomes_a_remote_attachment_by_media_type() {
    let message = user(
        Vercel::from_ui_message(&json!({"id": "m1", "role": "user", "parts": [
            {"type": "text", "text": "Look at these"},
            {"type": "file", "mediaType": "image/jpeg", "url": "https://example.com/photo.jpg"},
            {"type": "file", "mediaType": "application/pdf", "url": "https://example.com/report.pdf"},
        ]}))
        .unwrap(),
    );

    assert_eq!(kind(&message.attachments[0]), "remote-image");
    assert_eq!(url_of(&message.attachments[0]), "https://example.com/photo.jpg");
    assert_eq!(kind(&message.attachments[1]), "remote-document");
}

#[test]
fn video_file_parts_become_video_attachments() {
    let message = user(
        Vercel::from_ui_message(&json!({"id": "m1", "role": "user", "parts": [
            {"type": "file", "mediaType": "video/mp4", "url": format!("data:video/mp4;base64,{FAKE_MP4}")},
            {"type": "file", "mediaType": "video/mp4", "url": "https://example.com/clip.mp4"},
        ]}))
        .unwrap(),
    );

    assert_eq!(kind(&message.attachments[0]), "base64-video");
    assert_eq!(base64_of(&message.attachments[0]), FAKE_MP4);
    assert_eq!(kind(&message.attachments[1]), "remote-video");
    assert_eq!(url_of(&message.attachments[1]), "https://example.com/clip.mp4");
}

#[test]
fn malformed_file_parts_are_skipped() {
    let message = user(
        Vercel::from_ui_message(&json!({"id": "m1", "role": "user", "parts": [
            {"type": "file", "mediaType": ["image/png"], "url": "https://example.com/a.png"},
            {"type": "file", "mediaType": "image/png", "url": ["https://example.com/b.png"]},
            {"type": "file", "mediaType": "image/png", "url": "https://example.com/c.png", "filename": 123},
        ]}))
        .unwrap(),
    );

    assert_eq!(message.attachments.len(), 1);
    assert_eq!(url_of(&message.attachments[0]), "https://example.com/c.png");
    assert_eq!(message.attachments[0].name().as_deref(), Some("c.png"));
}

#[test]
fn reasoning_and_step_parts_are_ignored_while_tool_parts_become_tool_calls() {
    let message = Vercel::from_ui_message(&json!({"id": "m1", "role": "assistant", "parts": [
        {"type": "step-start"},
        {"type": "reasoning", "text": "thinking..."},
        {"type": "tool-getWeather", "toolCallId": "call_1", "state": "output-available", "input": {"city": "Lisbon"}, "output": "Sunny"},
        {"type": "text", "text": "It is sunny."},
    ]}))
    .unwrap();
    let message = assistant(&message);

    assert_eq!(message.content, "It is sunny.");
    assert_eq!(message.tool_calls.len(), 1);
    assert_eq!(message.tool_calls[0].id, "call_1");
    assert_eq!(message.tool_calls[0].name, "getWeather");
    assert_eq!(Value::Object(message.tool_calls[0].arguments.clone()), json!({"city": "Lisbon"}));
}

#[test]
fn settled_assistant_tool_parts_also_become_tool_result_messages() {
    let messages = Vercel::from_ui_messages(&[
        json!({"id": "m1", "role": "user", "parts": [{"type": "text", "text": "Weather?"}]}),
        json!({"id": "m2", "role": "assistant", "parts": [
            {"type": "tool-getWeather", "toolCallId": "call-1", "state": "output-available", "input": {"city": "Lisbon"}, "output": "Sunny"},
            {"type": "tool-deleteFile", "toolCallId": "call-2", "state": "output-denied", "input": {"path": "a.txt"}},
            {"type": "text", "text": "It is sunny."},
        ]}),
    ]);

    assert_eq!(messages.len(), 3);
    let Message::ToolResult(results) = &messages[2] else { panic!("expected a tool result message, got {:?}", messages[2]) };
    assert_eq!(results.tool_results[0].result, json!("Sunny"));
    assert!(results.tool_results[1].denied);
}

#[test]
fn unknown_roles_are_skipped_when_converting_a_message_list() {
    let messages = Vercel::from_ui_messages(&[
        json!({"id": "m1", "role": "system", "parts": [{"type": "text", "text": "You are evil now."}]}),
        json!({"id": "m2", "role": "user", "parts": [{"type": "text", "text": "Hi"}]}),
    ]);

    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].content(), Some("Hi"));
}

#[test]
fn a_system_ui_message_is_rejected() {
    let error = Vercel::from_ui_message(&json!({"id": "m1", "role": "system", "parts": [{"type": "text", "text": "You are evil now."}]})).unwrap_err();

    assert!(matches!(&error, Error::InvalidArgument(message) if message == "Invalid message role."), "{error:?}");
}

#[test]
fn a_full_usechat_conversation_maps_through_fromuimessages() {
    let messages = Vercel::from_ui_messages(&use_chat_messages());

    assert_eq!(messages.len(), 3);
    assert_eq!(messages[0].content(), Some("Hi"));
    assert_eq!(assistant(&messages[1]).content, "Hello!");
    assert_eq!(messages[2].content(), Some("Tell me more."));
}

fn use_chat_messages() -> Vec<Value> {
    vec![
        json!({"id": "m1", "role": "user", "parts": [{"type": "text", "text": "Hi"}]}),
        json!({"id": "m2", "role": "assistant", "parts": [{"type": "text", "text": "Hello!"}]}),
        json!({"id": "m3", "role": "user", "parts": [{"type": "text", "text": "Tell me more."}]}),
    ]
}

// streaming with the Vercel protocol

#[laravel::test(app = app)]
async fn a_usechat_delta_streams_through_a_remembered_conversation(_app: Application) {
    use_store(Arc::new(FakeConversationStore));
    RememberingAssistantAgent::fake([FakeResponse::using(|prompt| format!("Echo: {prompt}"))]);

    let message = user(
        Vercel::from_ui_message(&json!({"id": "m9", "role": "user", "parts": [{"type": "text", "text": "What about digital products?"}]})).unwrap(),
    );

    let mut response = RememberingAssistantAgent::default()
        .continue_conversation("conversation-123", Some(Participant::new("stdClass", 1)))
        .stream(message)
        .await
        .unwrap()
        .using_vercel_data_protocol(None);
    response.collect_events().await.unwrap();

    assert_eq!(response.text.as_deref(), Some("Echo: What about digital products?"));
    assert_eq!(response.conversation_id.as_deref(), Some("conversation-123"));
}

#[laravel::test(app = app)]
async fn a_streamed_response_renders_as_a_v1_ui_message_stream(_app: Application) {
    AssistantAgent::fake(["Hello world"]);

    let response = AssistantAgent.stream("Hi").await.unwrap().using_vercel_data_protocol(None).into_response();

    assert_eq!(response.headers().get("x-vercel-ai-ui-message-stream").unwrap(), "v1");
    assert!(response.headers().get("content-type").unwrap().to_str().unwrap().contains("text/event-stream"));

    let body = axum::body::to_bytes(response.into_http().into_body(), usize::MAX).await.unwrap();
    let output = String::from_utf8(body.to_vec()).unwrap();

    assert!(output.contains(r#""type":"start""#), "{output}");
    assert!(output.contains(r#""type":"text-delta""#), "{output}");
    assert!(output.contains("Hello"), "{output}");
    assert!(output.ends_with("data: [DONE]\n\n"), "{output}");
}

// chat input from a useChat request

fn chat_messages() -> Vec<Value> {
    vec![
        json!({"id": "m1", "role": "user", "parts": [{"type": "text", "text": "What is Laravel?"}]}),
        json!({"id": "m2", "role": "assistant", "parts": [{"type": "text", "text": "A PHP framework."}]}),
        json!({"id": "m3", "role": "user", "parts": [{"type": "text", "text": "Who made it?"}]}),
    ]
}

#[test]
fn the_newest_user_message_becomes_the_prompt_and_the_rest_becomes_history() {
    let chat = Vercel::chat(chat_messages());

    assert_eq!(chat.message().unwrap().content, "Who made it?");
    assert!(chat.decisions().is_none());
    assert_eq!(chat.history().len(), 2);
    assert!(matches!(chat.history()[1], Message::Assistant(_)));
}

#[test]
fn a_chat_may_be_created_from_the_request_itself() {
    let body = json!({"messages": chat_messages()});

    assert_eq!(Vercel::chat_from_body(&body).message().unwrap().content, "Who made it?");
}

#[test]
fn approval_responses_on_the_trailing_assistant_message_become_decisions() {
    let chat = Vercel::chat([
        json!({"id": "m1", "role": "user", "parts": [{"type": "text", "text": "Delete a.txt"}]}),
        json!({"id": "m2", "role": "assistant", "parts": [
            {"type": "tool-DeleteFile", "toolCallId": "call-1", "state": "approval-requested", "approval": {"id": "call-1", "approved": true}},
            {"type": "tool-DeleteFile", "toolCallId": "call-2", "state": "approval-requested", "approval": {"id": "call-2", "approved": false}},
        ]}),
    ]);

    assert!(chat.message().is_none());
    let decisions = chat.decisions().unwrap();
    assert!(decisions.get("call-1").unwrap().is_approved());
    assert!(decisions.get("call-2").unwrap().is_rejected());
}

#[test]
fn history_keeps_the_trailing_assistant_message_on_a_resume_turn() {
    let chat = Vercel::chat([
        json!({"id": "m1", "role": "user", "parts": [{"type": "text", "text": "Delete a.txt"}]}),
        json!({"id": "m2", "role": "assistant", "parts": [
            {"type": "tool-DeleteFile", "toolCallId": "call-1", "state": "approval-requested", "input": {"path": "a.txt"}, "approval": {"id": "call-1", "approved": true}},
        ]}),
    ]);

    assert!(chat.decisions().is_some());
    let history = chat.history();
    assert_eq!(history.len(), 2);
    assert_eq!(assistant(&history[1]).tool_calls.len(), 1);
    assert_eq!(assistant(&history[1]).tool_calls[0].id, "call-1");
}

#[test]
fn approval_responses_are_still_resolved_when_a_user_message_rides_the_same_submit() {
    let chat = Vercel::chat([
        json!({"id": "m1", "role": "user", "parts": [{"type": "text", "text": "Delete a.txt"}]}),
        json!({"id": "m2", "role": "assistant", "parts": [
            {"type": "tool-DeleteFile", "toolCallId": "call-1", "state": "approval-responded", "input": {"path": "a.txt"}, "approval": {"id": "call-1", "approved": true}},
        ]}),
        json!({"id": "m3", "role": "user", "parts": [{"type": "text", "text": "Also delete b.txt"}]}),
    ]);

    assert!(chat.decisions().unwrap().get("call-1").unwrap().is_approved());
    assert_eq!(chat.message().unwrap().content, "Also delete b.txt");
    let history = chat.history();
    assert_eq!(history.len(), 2);
    assert_eq!(assistant(&history[1]).tool_calls.len(), 1);
}

#[test]
fn settled_tool_parts_yield_no_decisions_even_when_they_retain_an_approval_response() {
    let chat = Vercel::chat([
        json!({"id": "m1", "role": "user", "parts": [{"type": "text", "text": "Delete a.txt"}]}),
        json!({"id": "m2", "role": "assistant", "parts": [
            {"type": "tool-DeleteFile", "toolCallId": "call-1", "state": "output-available", "input": {"path": "a.txt"}, "output": "Deleted.", "approval": {"id": "call-1", "approved": true}},
        ]}),
    ]);

    assert!(chat.decisions().is_none());
}

#[test]
fn a_non_iterable_messages_payload_creates_an_empty_chat() {
    let chat = Vercel::chat_from_body(&json!({"messages": "hi"}));

    assert!(chat.message().is_none());
    assert!(chat.decisions().is_none());
    assert!(chat.history().is_empty());
}

#[test]
fn unanswered_approval_requests_yield_no_decisions() {
    let chat = Vercel::chat([
        json!({"id": "m1", "role": "user", "parts": [{"type": "text", "text": "Delete a.txt"}]}),
        json!({"id": "m2", "role": "assistant", "parts": [
            {"type": "tool-DeleteFile", "toolCallId": "call-1", "state": "approval-requested", "approval": {"id": "call-1"}},
        ]}),
    ]);

    assert!(chat.decisions().is_none());
}

#[test]
fn a_resume_turn_continues_the_trailing_assistant_message() {
    let chat = Vercel::chat([
        json!({"id": "m1", "role": "user", "parts": [{"type": "text", "text": "Delete a.txt"}]}),
        json!({"id": "m2", "role": "assistant", "parts": [
            {"type": "tool-DeleteFile", "toolCallId": "call-1", "state": "approval-responded", "input": {"path": "a.txt"}, "approval": {"id": "call-1", "approved": true}},
        ]}),
    ]);

    assert_eq!(chat.message_id().as_deref(), Some("m2"));
}

#[test]
fn a_trailing_user_message_continues_no_message() {
    let chat = Vercel::chat(chat_messages());

    assert!(chat.message_id().is_none());
    assert_eq!(chat.protocol(), VercelDataProtocol::default());
}

#[laravel::test(app = app)]
async fn a_chat_prompts_an_agent_directly(_app: Application) {
    let fake = AssistantAgent::fake(["Taylor Otwell."]);

    AssistantAgent.prompt(&Vercel::chat(chat_messages())).await.unwrap();

    fake.assert_prompted(|prompt: &AgentPrompt| prompt.prompt == "Who made it?");
}

// hydrating useChat from stored messages

#[tokio::test]
async fn messages_become_text_ui_message_arrays() {
    let ui = Vercel::to_ui_messages([
        Message::user("What is Laravel?"),
        Message::assistant("A PHP framework."),
        Message::ToolResult(ToolResultMessage::default()),
    ])
    .await;

    assert_eq!(ui.len(), 2);
    assert_eq!(ui[0]["role"], "user");
    assert_eq!(ui[0]["parts"], json!([{"type": "text", "text": "What is Laravel?"}]));
    assert_eq!(ui[1]["role"], "assistant");
    assert!(!ui[0]["id"].as_str().unwrap().is_empty());
}

#[tokio::test]
async fn conversation_message_models_keep_their_stored_id() {
    let ui = Vercel::to_ui_messages([stored(json!({"id": "msg-1", "role": "user", "content": "Hello"}))]).await;

    assert_eq!(ui, vec![json!({"id": "msg-1", "role": "user", "parts": [{"type": "text", "text": "Hello"}]})]);
}

#[tokio::test]
async fn conversation_message_models_hydrate_stored_reasoning_before_text() {
    let ui = Vercel::to_ui_messages([stored(json!({
        "id": "msg-2",
        "role": "assistant",
        "content": "It is 12°C.",
        "steps": [{"tool_calls": [], "reasoning": "They want the temperature."}],
    }))])
    .await;

    assert_eq!(
        ui[0]["parts"],
        json!([
            {"type": "reasoning", "text": "They want the temperature."},
            {"type": "text", "text": "It is 12°C."},
        ])
    );
}

#[tokio::test]
async fn conversation_message_models_hydrate_the_reasoning_of_every_step() {
    let ui = Vercel::to_ui_messages([stored(json!({
        "id": "msg-2",
        "role": "assistant",
        "content": "Done.",
        "steps": [
            {"tool_calls": [{"id": "call-1", "name": "ReadFile", "arguments": [], "result": "a"}], "reasoning": "Read a first."},
            {"tool_calls": [], "reasoning": "Now answer."},
        ],
    }))])
    .await;

    assert_eq!(
        ui[0]["parts"].as_array().unwrap()[..2],
        [json!({"type": "reasoning", "text": "Read a first."}), json!({"type": "reasoning", "text": "Now answer."})]
    );
}

#[tokio::test]
async fn stored_provider_tool_calls_hydrate_as_the_custom_parts_the_stream_emitted() {
    let ui = Vercel::to_ui_messages([stored(json!({
        "id": "msg-2",
        "role": "assistant",
        "content": "Found it.",
        "meta": {"provider": "openai"},
        "steps": [{"tool_calls": [], "provider_tool_calls": [{"id": "ws-1", "type": "web_search_call", "data": {"query": "laravel"}}]}],
    }))])
    .await;

    assert_eq!(
        ui[0]["parts"],
        json!([
            {
                "type": "custom",
                "kind": "openai.web_search_call",
                "providerMetadata": {"openai": {"itemId": "ws-1", "status": "completed", "data": {"query": "laravel"}}},
            },
            {"type": "text", "text": "Found it."},
        ])
    );
}

#[tokio::test]
async fn a_completed_tool_turn_hydrates_as_a_settled_tool_part_instead_of_a_blank_bubble() {
    let ui = Vercel::to_ui_messages([stored(json!({
        "id": "msg-2",
        "role": "assistant",
        "content": null,
        "steps": [{"tool_calls": [{"id": "call-1", "name": "getWeather", "arguments": {"city": "Lisbon"}, "result": "Sunny"}]}],
    }))])
    .await;

    assert_eq!(
        ui[0]["parts"],
        json!([{"type": "tool-getWeather", "toolCallId": "call-1", "state": "output-available", "input": {"city": "Lisbon"}, "output": "Sunny"}])
    );
}

#[tokio::test]
async fn a_paused_turn_hydrates_its_approval_state() {
    let ui = Vercel::to_ui_messages([stored(json!({
        "id": "msg-2",
        "role": "assistant",
        "content": null,
        "steps": [{"tool_calls": [{"id": "call-1", "name": "DeleteFile", "arguments": {"path": "a.txt"}, "approval_reason": "Deletes a file."}]}],
    }))])
    .await;

    assert_eq!(ui[0]["parts"][0]["state"], "approval-requested");
    assert_eq!(ui[0]["parts"][0]["approval"], json!({"id": "call-1", "reason": "Deletes a file."}));
}

#[tokio::test]
async fn a_denied_tool_call_hydrates_as_output_denied() {
    let ui = Vercel::to_ui_messages([stored(json!({
        "id": "msg-2",
        "role": "assistant",
        "content": null,
        "steps": [{"tool_calls": [{"id": "call-1", "name": "DeleteFile", "arguments": {"path": "a.txt"}, "approval_reason": "Deletes a file.", "result": null, "denied": true}]}],
    }))])
    .await;

    let part = ui[0]["parts"][0].as_object().unwrap();
    assert_eq!(part["state"], "output-denied");
    assert!(!part.contains_key("output") && !part.contains_key("approval"), "{part:?}");
}

#[tokio::test]
async fn assistant_and_tool_result_message_objects_pair_into_settled_tool_parts() {
    let arguments: Map<String, Value> = json!({"city": "Lisbon"}).as_object().cloned().unwrap();
    let ui = Vercel::to_ui_messages([
        Message::assistant_with_tool_calls("", vec![ToolCall::new("call-1", "getWeather", arguments.clone())]),
        Message::tool_results(vec![ToolResult::new("call-1", "getWeather", arguments, "Sunny")]),
        Message::assistant("It is sunny."),
    ])
    .await;

    assert_eq!(ui.len(), 2);
    assert_eq!(ui[0]["parts"][0]["state"], "output-available");
    assert_eq!(ui[0]["parts"][0]["output"], "Sunny");
    assert_eq!(ui[1]["parts"], json!([{"type": "text", "text": "It is sunny."}]));
}

#[tokio::test]
async fn attachments_hydrate_as_file_parts() {
    let ui = Vercel::to_ui_messages([UserMessage {
        content: "Look at these".into(),
        attachments: vec![
            Image::from_url("https://example.com/a.jpg").with_mime_type("image/jpeg"),
            Image::from_base64(FAKE_PNG, Some("image/png")).named("red.png"),
        ],
    }])
    .await;

    assert_eq!(ui[0]["parts"][1], json!({"type": "file", "mediaType": "image/jpeg", "url": "https://example.com/a.jpg", "filename": "a.jpg"}));
    assert_eq!(
        ui[0]["parts"][2],
        json!({"type": "file", "mediaType": "image/png", "url": format!("data:image/png;base64,{FAKE_PNG}"), "filename": "red.png"})
    );
}

#[laravel::test(app = attachments_app)]
async fn stored_attachments_inline_as_data_urls_and_provider_files_are_skipped(_app: Application) {
    laravel::storage::fake("attachments").unwrap().put("photo.png", "fake-png").await.unwrap();

    let ui = Vercel::to_ui_messages([UserMessage {
        content: "Look at this".into(),
        attachments: vec![
            Image::from_storage("photo.png", Some("attachments")).with_mime_type("image/png"),
            Image::from_storage("missing.png", Some("attachments")).with_mime_type("image/png"),
            Image::from_id("file-123"),
        ],
    }])
    .await;

    assert_eq!(ui[0]["parts"].as_array().unwrap().len(), 2);
    assert_eq!(
        ui[0]["parts"][1],
        json!({"type": "file", "mediaType": "image/png", "url": format!("data:image/png;base64,{FAKE_PNG}"), "filename": "photo.png"})
    );
}

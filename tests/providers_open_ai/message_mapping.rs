//! Ported from tests/Feature/Providers/OpenAi/MessageMappingTest.php.

use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::http::UploadedFile;
use laravel::http::client::{self, Request};
use laravel::validation::{Valid, Validate};
use laravel::testing::prelude::*;
use laravel_ai_rs::agent_user_interaction::AgentUserInteraction;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::files::{Document, File, Image};
use laravel_ai_rs::messages::Message;
use laravel_ai_rs::Lab;
use laravel_ai_rs::responses::data::{ToolCall, ToolResult};
use laravel_ai_rs::{Agent, Promptable, Tool, agent};
use serde_json::{Map, Value, json};

use crate::common::agents::{AssistantAgent, ToolUsingAgent};
use crate::common::openai::{self, body, fake_response, fake_tool_call_response};

fn input(request: &Request) -> Vec<Value> {
    body(request)["input"].as_array().cloned().unwrap_or_default()
}

fn args(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}

fn fixed_tool() -> Arc<dyn Tool> {
    ToolUsingAgent::fixed().tools().remove(0)
}

#[laravel::test(app = openai::app)]
async fn user_message_maps_to_openai_format(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("Hello"));

    AssistantAgent.prompt("What is Laravel?").provider("openai").await.unwrap();

    http.assert_sent(|request| {
        input(request)
            .iter()
            .find(|m| m["role"] == "user")
            .is_some_and(|m| m["content"][0]["type"] == "input_text" && m["content"][0]["text"] == "What is Laravel?")
    });
}

#[laravel::test(app = openai::app)]
async fn tool_result_follow_up_uses_previous_response_id(_app: Application) {
    let http = client::fake().with(
        "api.openai.com/*",
        client::sequence().push(fake_tool_call_response()).push(fake_response("The number is 72019")),
    );

    ToolUsingAgent::fixed().prompt("Generate a number").provider("openai").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    let follow_up = body(&sent[1]);
    assert_eq!(follow_up["previous_response_id"], "resp_tool_123");

    let outputs: Vec<&Value> = follow_up["input"].as_array().unwrap().iter().filter(|i| i["type"] == "function_call_output").collect();
    assert!(!outputs.is_empty());
    for item in outputs {
        assert_eq!(item["call_id"], "call_123");
        assert!(!item["output"].as_str().unwrap().is_empty());
    }
}

#[laravel::test(app = openai::app)]
async fn empty_tool_arguments_serialize_as_object_string_on_assistant_replay(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("hi"));

    agent()
        .with_instructions("Hi.")
        .with_messages([
            Message::user("list"),
            Message::assistant_with_tool_calls(
                "Listing.",
                vec![ToolCall::new("call_empty", "FixedNumberGenerator", Map::new()).with_result_id("call_empty")],
            ),
            Message::tool_results(vec![ToolResult::new("call_empty", "FixedNumberGenerator", Map::new(), "42").with_result_id("call_empty")]),
            Message::user("thanks"),
        ])
        .with_tools([fixed_tool()])
        .prompt("")
        .provider("openai")
        .await
        .unwrap();

    http.assert_sent(|request| input(request).iter().find(|i| i["type"] == "function_call").is_some_and(|c| c["arguments"] == "{}"));
}

#[laravel::test(app = openai::app)]
async fn non_empty_tool_arguments_preserve_shape_on_assistant_replay(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("hi"));

    agent()
        .with_instructions("Hi.")
        .with_messages([
            Message::user("search"),
            Message::assistant_with_tool_calls(
                "Searching.",
                vec![ToolCall::new("call_args", "FixedNumberGenerator", args(json!({"query": "test"}))).with_result_id("call_args")],
            ),
            Message::tool_results(vec![
                ToolResult::new("call_args", "FixedNumberGenerator", args(json!({"query": "test"})), "42").with_result_id("call_args"),
            ]),
            Message::user("thanks"),
        ])
        .with_tools([fixed_tool()])
        .prompt("")
        .provider("openai")
        .await
        .unwrap();

    http.assert_sent(|request| {
        input(request).iter().find(|i| i["type"] == "function_call").is_some_and(|c| {
            serde_json::from_str::<Value>(c["arguments"].as_str().unwrap_or_default()).ok() == Some(json!({"query": "test"}))
        })
    });
}

#[laravel::test(app = openai::app)]
async fn reasoning_blocks_are_interleaved_with_associated_tool_calls_on_assistant_replay(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("hi"));

    agent()
        .with_instructions("Hi.")
        .with_messages([
            Message::user("search"),
            Message::assistant_with_tool_calls(
                "Searching.",
                vec![
                    ToolCall::new("fc_1", "FixedNumberGenerator", args(json!({"q": "foo"}))).with_result_id("call_1").with_reasoning("rs_1", json!([])),
                    ToolCall::new("fc_2", "FixedNumberGenerator", args(json!({"q": "bar"}))).with_result_id("call_2").with_reasoning("rs_2", json!([])),
                    ToolCall::new("fc_3", "FixedNumberGenerator", args(json!({"q": "baz"}))).with_result_id("call_3"),
                ],
            ),
            Message::tool_results(vec![ToolResult::new("fc_1", "FixedNumberGenerator", args(json!({"q": "foo"})), "42").with_result_id("call_1")]),
            Message::user("thanks"),
        ])
        .with_tools([fixed_tool()])
        .prompt("")
        .provider("openai")
        .await
        .unwrap();

    http.assert_sent(|request| {
        let input = input(request);
        let position = |f: &dyn Fn(&Value) -> bool| input.iter().position(f);
        let rs1 = position(&|i| i["type"] == "reasoning" && i["id"] == "rs_1");
        let call1 = position(&|i| i["id"] == "fc_1");
        let rs2 = position(&|i| i["type"] == "reasoning" && i["id"] == "rs_2");
        let call2 = position(&|i| i["id"] == "fc_2");
        let call3 = input.iter().find(|i| i["call_id"] == "call_3");

        matches!((rs1, call1), (Some(r), Some(c)) if r + 1 == c)
            && matches!((rs2, call2), (Some(r), Some(c)) if r + 1 == c)
            // A call with no reasoning of its own goes out without its item id, which the API only accepts beside a reasoning item...
            && call3.is_some_and(|c| c.get("id").is_none())
    });
}

#[laravel::test(app = openai::app)]
async fn a_tool_call_another_provider_made_replays_without_an_item_id_openai_would_reject(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("hi"));

    agent()
        .with_instructions("Hi.")
        .with_messages([
            Message::user("number"),
            Message::assistant_with_tool_calls("", vec![ToolCall::new("toolu_01ABC", "FixedNumberGenerator", Map::new()).with_result_id("toolu_01ABC")]),
            Message::tool_results(vec![ToolResult::new("toolu_01ABC", "FixedNumberGenerator", Map::new(), "72019").with_result_id("toolu_01ABC")]),
            Message::user("again"),
        ])
        .with_tools([fixed_tool()])
        .prompt("")
        .provider("openai")
        .await
        .unwrap();

    http.assert_sent(|request| {
        input(request)
            .iter()
            .find(|i| i["type"] == "function_call")
            .is_some_and(|c| c.get("id").is_none() && c["call_id"] == "toolu_01ABC")
    });
}

#[laravel::test(app = openai::app)]
async fn replaying_an_ag_ui_tool_result_keeps_the_call_id_on_the_function_call(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("Yes, that account is in the list."));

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

    AssistantAgent.with_messages(chat.history()).unwrap().prompt(&chat).provider("openai").await.unwrap();

    http.assert_sent(|request| {
        let input = input(request);
        let function_call = input.iter().find(|item| item["type"] == "function_call");
        let output = input.iter().find(|item| item["type"] == "function_call_output");
        function_call.is_some_and(|c| c["call_id"] == "call_1") && output.is_some_and(|o| o["call_id"] == "call_1")
    });
}

#[laravel::test(app = openai::app)]
async fn system_instructions_are_in_input_array_as_system_role(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("Hello"));

    AssistantAgent.prompt("Hi").provider("openai").await.unwrap();

    http.assert_sent(|request| {
        input(request)
            .iter()
            .find(|m| m["role"] == "system")
            .is_some_and(|m| m["content"].as_str().unwrap_or_default().contains("helpful assistant"))
    });
}

const RED_PNG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/images/red.png");

/// The first content part of the given type in the request's user message.
fn user_part(request: &Request, ty: &str) -> Option<Value> {
    let user = input(request).into_iter().find(|m| m["role"] == "user")?;
    user["content"].as_array()?.iter().find(|part| part["type"] == ty).cloned()
}

fn text(value: &Value) -> &str {
    value.as_str().unwrap_or_default()
}

async fn prompt_with(prompt: &str, attachment: File) {
    agent().with_instructions("You are helpful.").prompt(prompt).attachments([attachment]).provider("openai").await.unwrap();
}

#[laravel::test(app = openai::app)]
async fn base64_pdf_document_maps_to_input_file(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("I see a PDF"));

    let pdf = Document::from_base64(STANDARD.encode("fake-pdf-content"), Some("application/pdf"));
    prompt_with("What is in this PDF?", pdf).await;

    http.assert_sent(|request| {
        user_part(request, "input_file").is_some_and(|part| {
            text(&part["file_data"]).contains("application/pdf") && text(&part["file_data"]).contains(&STANDARD.encode("fake-pdf-content"))
        })
    });
}

#[laravel::test(app = openai::app)]
async fn nameless_text_document_falls_back_to_derived_filename(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("Hello"));

    prompt_with("Read this.", Document::from_string("hello world", Some("text/plain"))).await;

    http.assert_sent(|request| user_part(request, "input_file").is_some_and(|part| part["filename"] == "document.txt"));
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
        .provider("openai")
        .await
        .unwrap();
    response.text.clone()
}

fn upload_app() -> Application {
    crate::common::configure()
        .with_config(|config, _| {
            let settings = config.section_mut::<AiConfig>().providers.get_mut("openai").expect("openai is configured");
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
async fn uploaded_pdf_file_maps_to_input_file(app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("I see a PDF"));

    app.post("/api/prompt")
        .attach("file", client::Attachment::fake("report.pdf", 100).mime("application/pdf"))
        .await
        .assert_ok()
        .assert_see("I see a PDF");

    http.assert_sent(|request| {
        user_part(request, "input_file")
            .is_some_and(|part| text(&part["file_data"]).contains("application/pdf") && part["filename"] == "report.pdf")
    });
}

#[laravel::test(app = openai::app)]
async fn local_image_attachment_without_explicit_mime_type_detects_mime_from_file(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("I see an image"));

    prompt_with("What is in this image?", Image::from_path(RED_PNG)).await;

    http.assert_sent(|request| {
        user_part(request, "input_image").is_some_and(|part| {
            text(&part["image_url"]).starts_with("data:image/png;base64,") && !text(&part["image_url"]).contains("data:;base64,")
        })
    });
}

#[laravel::test(app = openai::app)]
async fn image_attachment_provider_options_are_forwarded_to_the_content_part(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("I see an image"));

    prompt_with("What is in this image?", Image::from_path(RED_PNG).with_provider_options(json!({"detail": "low"}))).await;

    http.assert_sent(|request| {
        user_part(request, "input_image")
            .is_some_and(|part| part["detail"] == "low" && text(&part["image_url"]).starts_with("data:image/png;base64,"))
    });
}

#[laravel::test(app = openai::app)]
async fn document_attachment_provider_options_are_forwarded_to_the_content_part(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("I see a document"));

    let document = Document::from_string("hello world", Some("text/plain")).with_provider_options(json!({"detail": "high"}));
    prompt_with("Read this.", document).await;

    http.assert_sent(|request| {
        user_part(request, "input_file")
            .is_some_and(|part| part["detail"] == "high" && text(&part["file_data"]).contains(&STANDARD.encode("hello world")))
    });
}

#[laravel::test(app = openai::app)]
async fn attachment_provider_options_resolve_from_a_closure_scoped_to_the_provider(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("I see an image"));

    let image = Image::from_path(RED_PNG).with_provider_options_using(|provider| match Lab::try_from_str(provider) {
        Some(Lab::OpenAI) => json!({"detail": "low"}),
        _ => json!({}),
    });
    prompt_with("What is in this image?", image).await;

    http.assert_sent(|request| user_part(request, "input_image").is_some_and(|part| part["detail"] == "low"));
}

#[laravel::test(app = openai::app)]
async fn attachments_without_provider_options_map_unchanged(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("I see an image"));

    prompt_with("What is in this image?", Image::from_path(RED_PNG)).await;

    http.assert_sent(|request| user_part(request, "input_image").is_some_and(|part| part.get("detail").is_none()));
}

#[laravel::test(app = openai::app)]
async fn provider_options_cannot_overwrite_the_mapped_structural_keys(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("I see an image"));

    let image = Image::from_path(RED_PNG).with_provider_options(json!({"type": "input_text", "detail": "low"}));
    prompt_with("What is in this image?", image).await;

    http.assert_sent(|request| {
        user_part(request, "input_image").is_some_and(|part| {
            part["type"] == "input_image" && part["detail"] == "low" && text(&part["image_url"]).starts_with("data:image/png;base64,")
        })
    });
}

//! Ported from tests/Feature/Providers/AzureOpenAi/MessageMappingTest.php.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::files::{Document, File, Image};
use laravel_ai_rs::{Lab, Promptable, agent};
use serde_json::{Value, json};

use crate::common::agents::{AssistantAgent, ToolUsingAgent};
use crate::common::openai::tool_call_json;
use crate::helpers::{self, PROVIDER, body, fake_azure_response};

const HOST: &str = "my-resource.cognitiveservices.azure.com/*";

fn stateless_app() -> Application {
    helpers::app_with(|settings| {
        settings.insert("store".into(), false.into());
    })
}

/// `fakeOpenAiToolCallResponse('resp_azure_tool_123', 'gpt-4o')`.
fn tool_call_response() -> client::FakeResponse {
    let mut data = tool_call_json("resp_azure_tool_123", "fc_123", "call_123", "FixedNumberGenerator", "{}");
    data["model"] = "gpt-4o".into();
    client::response().json(data)
}

fn input(request: &Request) -> Vec<Value> {
    body(request)["input"].as_array().cloned().unwrap_or_default()
}

fn user_part(request: &Request, ty: &str) -> Option<Value> {
    let user = input(request).into_iter().find(|m| m["role"] == "user")?;
    user["content"].as_array()?.iter().find(|part| part["type"] == ty).cloned()
}

fn text(value: &Value) -> &str {
    value.as_str().unwrap_or_default()
}

async fn prompt_with(prompt: &str, attachment: File) {
    agent().with_instructions("You are helpful.").prompt(prompt).attachments([attachment]).provider(PROVIDER).await.unwrap();
}

#[laravel::test(app = helpers::app)]
async fn user_message_maps_to_azure_format(_app: Application) {
    let http = client::fake().with(HOST, fake_azure_response("Hello"));

    AssistantAgent.prompt("What is Laravel?").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| {
        input(request)
            .iter()
            .find(|m| m["role"] == "user")
            .is_some_and(|m| m["content"][0]["type"] == "input_text" && m["content"][0]["text"] == "What is Laravel?")
    });
}

#[laravel::test(app = helpers::app)]
async fn tool_result_follow_up_uses_previous_response_id(_app: Application) {
    let http = client::fake().with(HOST, client::sequence().push(tool_call_response()).push(fake_azure_response("The number is 72019")));

    ToolUsingAgent::fixed().prompt("Generate a number").provider(PROVIDER).await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    let follow_up = body(&sent[1]);
    assert_eq!(follow_up["previous_response_id"], "resp_azure_tool_123");

    let outputs: Vec<&Value> = follow_up["input"].as_array().unwrap().iter().filter(|i| i["type"] == "function_call_output").collect();
    assert!(!outputs.is_empty());
    for item in outputs {
        assert_eq!(item["call_id"], "call_123");
        assert!(!item["output"].as_str().unwrap().is_empty());
    }
}

#[laravel::test(app = stateless_app)]
async fn azure_store_false_enables_stateless_inline_conversation(_app: Application) {
    let http = client::fake().with(HOST, client::sequence().push(tool_call_response()).push(fake_azure_response("The number is 72019")));

    ToolUsingAgent::fixed().prompt("Generate a number").provider(PROVIDER).await.unwrap();

    let sent = http.sent();
    let initial = body(&sent[0]);
    let follow_up = body(&sent[1]);
    assert_eq!(initial["store"], false);
    assert!(follow_up.get("previous_response_id").is_none());
    assert_eq!(follow_up["store"], false);
}

#[laravel::test(app = helpers::app)]
async fn image_attachment_maps_to_input_image_content_block(_app: Application) {
    let http = client::fake().with(HOST, fake_azure_response("I see an image"));

    prompt_with("What is in this image?", Image::from_base64(STANDARD.encode("fake-image-data"), Some("image/png"))).await;

    http.assert_sent(|request| {
        user_part(request, "input_image").is_some_and(|part| {
            text(&part["image_url"]).contains("image/png") && text(&part["image_url"]).contains(&STANDARD.encode("fake-image-data"))
        })
    });
}

#[laravel::test(app = helpers::app)]
async fn attachment_provider_options_closure_receives_the_azure_provider(_app: Application) {
    let http = client::fake().with(HOST, fake_azure_response("I see an image"));

    let image = Image::from_base64(STANDARD.encode("fake-image-data"), Some("image/png")).with_provider_options_using(|provider| {
        match Lab::try_from_str(provider) {
            Some(Lab::Azure) => json!({"detail": "low"}),
            _ => json!({"detail": "high"}),
        }
    });
    prompt_with("What is in this image?", image).await;

    http.assert_sent(|request| user_part(request, "input_image").is_some_and(|part| part["detail"] == "low"));
}

#[laravel::test(app = helpers::app)]
async fn document_attachment_maps_to_input_file_content_block(_app: Application) {
    let http = client::fake().with(HOST, fake_azure_response("I see a PDF"));

    prompt_with("What is in this PDF?", Document::from_base64(STANDARD.encode("fake-pdf"), Some("application/pdf"))).await;

    http.assert_sent(|request| user_part(request, "input_file").is_some_and(|part| text(&part["file_data"]).contains("application/pdf")));
}

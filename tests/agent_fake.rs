//! Ported from tests/Feature/AgentFakeTest.php (prompt responses, provider enums, timeouts).
//! Streaming, approval and queue cases are ported with those features.

mod common;

use common::agents::{AssistantAgent, EmptySchemaStructuredAgent, StructuredAgent};
use laravel::testing::prelude::*;
use laravel_ai_rs::gateway::fake::{FakeResponse, FakeResponses};
use laravel_ai_rs::manager::AiManager;
use laravel_ai_rs::prompt::AgentPrompt;
use laravel_ai_rs::responses::data::{Meta, TextUsage};
use laravel_ai_rs::responses::{RawResponse, TextResponse};
use laravel_ai_rs::{Lab, Promptable};
use serde_json::json;

#[laravel::test(app = common::create)]
async fn agents_can_be_faked(_app: Application) {
    let fake = AssistantAgent::fake([
        FakeResponse::from("First response"),
        FakeResponse::using(|prompt| format!("Second response ({prompt})")),
        TextResponse::new("Third response", TextUsage::default(), Meta::default()).into(),
    ]);

    let response = AssistantAgent.prompt("First prompt").await.unwrap();
    assert_eq!(response.text, "First response");

    let response = AssistantAgent.prompt("Second prompt").await.unwrap();
    assert_eq!(response.text, "Second response (Second prompt)");

    let response = AssistantAgent.prompt("Third prompt").await.unwrap();
    assert_eq!(response.text, "Third response");

    fake.assert_prompted("First prompt");
    fake.assert_prompted_times(3);
    fake.assert_not_prompted("Missing prompt");
    fake.assert_prompted(|prompt: &AgentPrompt| prompt.prompt == "First prompt");
}

#[laravel::test(app = common::create)]
async fn can_assert_agent_was_never_prompted(_app: Application) {
    let fake = AssistantAgent::fake(());

    fake.assert_never_prompted();
}

#[laravel::test(app = common::create)]
async fn fake_responses_may_expose_a_raw_http_response(_app: Application) {
    AssistantAgent::fake([TextResponse::new("Hello", TextUsage::default(), Meta::default())
        .with_raw_response(Some(RawResponse::new(200, [("x-ratelimit-remaining-requests", "99")], "{}")))]);

    let response = AssistantAgent.prompt("Hi").await.unwrap();

    let raw = response.raw.as_ref().expect("raw response");
    assert_eq!(raw.header("x-ratelimit-remaining-requests"), Some("99"));
}

#[laravel::test(app = common::create)]
async fn agents_can_be_faked_with_no_predefined_responses(_app: Application) {
    AssistantAgent::fake(());

    let response = AssistantAgent.prompt("First prompt").await.unwrap();
    assert_eq!(response.text, "Fake response for prompt: First prompt");

    let response = AssistantAgent.prompt("Second prompt").await.unwrap();
    assert_eq!(response.text, "Fake response for prompt: Second prompt");
}

#[laravel::test(app = common::create)]
async fn agents_can_be_faked_with_a_single_closure_that_is_invoked_for_every_prompt(_app: Application) {
    AssistantAgent::fake(FakeResponses::each(|prompt| format!("Fake response for prompt: {prompt}")));

    let response = AssistantAgent.prompt("First prompt").await.unwrap();
    assert_eq!(response.text, "Fake response for prompt: First prompt");

    let response = AssistantAgent.prompt("Second prompt").await.unwrap();
    assert_eq!(response.text, "Fake response for prompt: Second prompt");
}

#[laravel::test(app = common::create)]
async fn agents_can_prevent_stray_prompts(_app: Application) {
    let _fake = AssistantAgent::fake(()).prevent_stray_prompts();

    let error = AssistantAgent.prompt("First prompt").await.unwrap_err();

    assert!(matches!(error, laravel_ai_rs::Error::Runtime(_)));
}

#[laravel::test(app = common::create)]
async fn agents_with_structured_output_can_be_faked(_app: Application) {
    StructuredAgent::fake([
        FakeResponse::from(json!({"symbol": "Au"})),
        FakeResponse::using(|prompt| json!({"symbol": format!("Ag ({prompt})")})),
        TextResponse::structured(json!({"symbol": "Pb"}), r#"{"symbol":"Pb"}"#, TextUsage::default(), Meta::default()).into(),
    ]);

    let response = StructuredAgent.prompt("Gold prompt").await.unwrap();
    assert_eq!(response["symbol"], "Au");

    let response = StructuredAgent.prompt("Silver prompt").await.unwrap();
    assert_eq!(response["symbol"], "Ag (Silver prompt)");

    let response = StructuredAgent.prompt("Lead prompt").await.unwrap();
    assert_eq!(response["symbol"], "Pb");
}

#[laravel::test(app = common::create)]
async fn agents_with_structured_output_can_be_faked_with_no_predefined_responses(_app: Application) {
    StructuredAgent::fake(());

    let response = StructuredAgent.prompt("Gold prompt").await.unwrap();

    assert!(response["symbol"].is_string());
}

#[laravel::test(app = common::create)]
async fn agents_with_structured_output_faked_with_a_string_still_return_a_structured_response(_app: Application) {
    StructuredAgent::fake(["Plain text"]);

    let response = StructuredAgent.prompt("Gold prompt").await.unwrap();

    assert_eq!(response.structured, Some(json!({})));
    assert_eq!(response.text, "Plain text");
}

#[laravel::test(app = common::create)]
#[should_panic(expected = "Something went wrong")]
async fn fake_closures_can_throw_exceptions(_app: Application) {
    AssistantAgent::fake(FakeResponses::each(|_| -> String { panic!("Something went wrong") }));

    let _ = AssistantAgent.prompt("Test prompt").await;
}

#[laravel::test(app = common::create)]
async fn structured_agents_with_empty_schemas_fall_back_to_a_text_response(_app: Application) {
    EmptySchemaStructuredAgent::fake([TextResponse::new("Hello", TextUsage::default(), Meta::default())]);

    let response = EmptySchemaStructuredAgent.prompt("Anything").await.unwrap();

    assert!(response.structured.is_none());
    assert_eq!(response.text, "Hello");
}

#[laravel::test(app = common::create)]
async fn prompt_accepts_ai_provider_enum(_app: Application) {
    let fake = AssistantAgent::fake(());

    AssistantAgent.prompt("Enum prompt").provider(Lab::Anthropic).await.unwrap();

    fake.assert_prompted(|prompt: &AgentPrompt| prompt.prompt == "Enum prompt");
}

#[laravel::test(app = common::create)]
async fn timeout_can_be_passed_to_agent_prompt(_app: Application) {
    let fake = AssistantAgent::fake(());

    AssistantAgent.prompt("Test prompt").timeout(120).await.unwrap();

    fake.assert_prompted(|prompt: &AgentPrompt| prompt.prompt == "Test prompt" && prompt.timeout == 120);
}

#[laravel::test(app = common::create)]
async fn timeout_defaults_to_sdk_default_when_not_provided(_app: Application) {
    let fake = AssistantAgent::fake(());

    AssistantAgent.prompt("Test prompt").await.unwrap();

    fake.assert_prompted(|prompt: &AgentPrompt| prompt.prompt == "Test prompt" && prompt.timeout == 60);
}

#[laravel::test(app = common::create)]
async fn timeout_is_preserved_when_revising_agent_prompt(_app: Application) {
    AssistantAgent::fake(());

    let prompt = AgentPrompt {
        agent: std::sync::Arc::new(AssistantAgent),
        prompt: "Original prompt".into(),
        attachments: vec![],
        provider: AiManager::current().text_provider("groq").unwrap(),
        model: "test-model".into(),
        timeout: 150,
        invocation_id: "test".into(),
        parent_invocation_id: None,
        parent_tool_invocation_id: None,
        approval_decisions: None,
        messages: None,
        tools: None,
    };

    let revised = prompt.revise("Revised prompt");

    assert_eq!(revised.timeout, 150);
    assert_eq!(revised.prompt, "Revised prompt");
}

//! Ported from tests/Feature/AgentFakeTest.php.
//!
//! PHP's `(object) ['id' => 1]` participants are `Participant::new("stdClass", 1)`, and
//! `Event::fake([ToolApprovalResolved::class])` is `laravel::event::fake()`.

mod common;

use common::agents::{
    AssistantAgent, ConversationalAgent, EmptySchemaStructuredAgent, MultiStepToolAgent, RememberingApprovableAgent,
    RememberingUngatedApprovableAgent, StructuredAgent,
};
use common::tools::ApprovableNumberGenerator;
use laravel::db::{self, col};
use laravel_ai_rs::approvals::{Decision, Decisions, PendingApproval};
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::conversations::{DatabaseConversationStore, Participant, RemembersConversations};
use laravel_ai_rs::events::ToolApprovalResolved;
use laravel_ai_rs::responses::AgentResponse;
use laravel_ai_rs::responses::data::{ToolCall, UrlCitation};
use laravel_ai_rs::streaming::events::StreamEvent;
use serde_json::{Map, Value};
use laravel::testing::prelude::*;
use laravel_ai_rs::gateway::fake::{FakeResponse, FakeResponses};
use laravel_ai_rs::manager::AiManager;
use laravel_ai_rs::prompt::AgentPrompt;
use laravel_ai_rs::queued::{InvokeAgent, QueuedAgentPrompt};
use laravel_ai_rs::agent::ProviderSelection;
use laravel_ai_rs::responses::data::{Meta, TextUsage};
use laravel_ai_rs::responses::{RawResponse, TextResponse};
use laravel_ai_rs::{Lab, Promptable};
use serde_json::json;
use std::sync::{Arc, Mutex};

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
async fn queued_agents_can_be_faked(_app: Application) {
    let fake = AssistantAgent::fake(());

    AssistantAgent.queue("First prompt").await.unwrap();

    fake.assert_queued("First prompt");
    fake.assert_not_queued("Second prompt");
    fake.assert_queued(|prompt: &QueuedAgentPrompt| prompt.prompt == "First prompt");
    fake.assert_not_queued(|prompt: &QueuedAgentPrompt| prompt.prompt == "Second prompt");
}

#[laravel::test(app = common::create)]
async fn queued_agents_can_be_faked_and_then_callback_is_executed(_app: Application) {
    let fake = AssistantAgent::fake(["First response"]);
    let received = Arc::new(Mutex::new(None));
    let slot = received.clone();

    AssistantAgent
        .queue("First prompt")
        .then(move |response| *slot.lock().unwrap() = Some(response.clone()))
        .await
        .unwrap();

    fake.assert_queued("First prompt");
    let response = received.lock().unwrap().take().expect("then() callback was never invoked");
    assert_eq!(response.text, "First response");
}

#[laravel::test(app = common::create)]
async fn queued_agents_can_be_faked_and_then_callback_is_not_executed_if_queue_is_faked(_app: Application) {
    let fake = AssistantAgent::fake(["First response"]);
    let queue = laravel::queue::fake();
    let received = Arc::new(Mutex::new(None));
    let slot = received.clone();

    AssistantAgent
        .queue("First prompt")
        .then(move |response| *slot.lock().unwrap() = Some(response.clone()))
        .await
        .unwrap();

    fake.assert_queued("First prompt");
    assert!(received.lock().unwrap().is_none());
    queue.assert_pushed::<InvokeAgent>();
}

#[laravel::test(app = common::create)]
async fn can_assert_agent_was_never_queued(_app: Application) {
    let fake = AssistantAgent::fake(());

    fake.assert_never_queued();
}

#[laravel::test(app = common::create)]
async fn assert_queued_does_not_throw_undefined_key_when_agent_was_never_queued(_app: Application) {
    let fake = AssistantAgent::fake(());

    let failure = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| fake.assert_queued("Some prompt")))
        .expect_err("Expected assertion to fail.");
    let message = failure.downcast_ref::<String>().cloned().or_else(|| failure.downcast_ref::<&str>().map(|s| s.to_string()));
    assert!(message.unwrap_or_default().contains("An expected queued prompt was not received."));
}

#[laravel::test(app = common::create)]
async fn assert_not_queued_does_not_throw_undefined_key_when_agent_was_never_queued(_app: Application) {
    let fake = AssistantAgent::fake(());

    fake.assert_not_queued("Some prompt");
}

#[laravel::test(app = common::create)]
async fn queued_agents_accept_ai_provider_enum(_app: Application) {
    let fake = AssistantAgent::fake(());

    AssistantAgent.queue("Enum prompt").provider(Lab::OpenAI).await.unwrap();

    fake.assert_queued(|prompt: &QueuedAgentPrompt| {
        prompt.prompt == "Enum prompt" && prompt.provider == Some(ProviderSelection::from(Lab::OpenAI))
    });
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

fn approvals_app() -> Application {
    ApprovableNumberGenerator::reset();
    common::configure_with_database()
        .with_config(|config, _| config.section_mut::<AiConfig>().conversations.generate_title = false)
        .create()
}

fn user() -> Participant {
    Participant::new("stdClass", 1)
}

fn delete_file_approval(id: &str) -> PendingApproval {
    let mut arguments = Map::new();
    arguments.insert("path".into(), "config/app.php".into());
    PendingApproval::new(id, "DeleteFile", arguments, Some("Deletes a file"))
}

fn number_approval() -> PendingApproval {
    PendingApproval::new("call-1", "ApprovableNumberGenerator", Map::new(), Some("Needs approval"))
}

fn approve(id: &str) -> Decisions {
    Decisions::new([(id, Decision::approve())]).unwrap()
}

/// The tool calls of the conversation's sole assistant row's first step.
async fn first_step_tool_calls(conversation_id: &str) -> Vec<Value> {
    let rows: Vec<String> = db::table("agent_conversation_messages")
        .filter(col("conversation_id").eq(conversation_id.to_string()) & col("role").eq("assistant"))
        .pluck("steps")
        .await
        .unwrap();
    assert_eq!(rows.len(), 1, "expected a sole assistant row");
    let steps: Value = serde_json::from_str(&rows[0]).unwrap();
    steps[0]["tool_calls"].as_array().cloned().unwrap()
}

fn position(events: &[StreamEvent], kind: &str) -> usize {
    events.iter().position(|e| e.kind() == kind).unwrap_or_else(|| panic!("no {kind} event"))
}

fn count(events: &[StreamEvent], kind: &str) -> usize {
    events.iter().filter(|e| e.kind() == kind).count()
}

#[laravel::test(app = common::create)]
async fn agents_can_fake_paused_approval_responses_and_assert_resume_prompts(_app: Application) {
    let fake = ConversationalAgent::fake([
        FakeResponse::from(AgentResponse::fake_with_pending_approvals(vec![delete_file_approval("call-1")])),
        FakeResponse::from("Resumed"),
    ]);

    let response = ConversationalAgent.prompt("Delete config/app.php").await.unwrap();

    assert!(response.has_pending_approvals());
    assert_eq!(response.pending_approvals.len(), 1);

    ConversationalAgent.prompt(Decisions::new([("call-1", true)]).unwrap()).await.unwrap();

    fake.assert_prompted(|prompt: &AgentPrompt| {
        prompt.approval_decisions.as_ref().and_then(|d| d.get("call-1")).is_some_and(Decision::is_approved)
    });
}

#[laravel::test(app = approvals_app)]
async fn faked_paused_approval_responses_persist_the_pending_tool_call(_app: Application) {
    let approval = PendingApproval::new("call-1", "ApprovableNumberGenerator", Map::new(), Some("Needs approval"));

    RememberingApprovableAgent::fake([AgentResponse::fake_with_pending_approvals(vec![approval.clone()])]);

    let response = RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").await.unwrap();

    let conversation_id = response.conversation_id.clone().unwrap();
    assert_eq!(DatabaseConversationStore::new(None).pending_approvals_for(&conversation_id).await.unwrap(), vec![approval]);
}

#[laravel::test(app = common::create)]
async fn agent_streams_can_be_faked(_app: Application) {
    AssistantAgent::fake([
        FakeResponse::from("First response"),
        FakeResponse::using(|prompt| format!("Second response ({prompt})")),
        TextResponse::new("Third response", TextUsage::default(), Meta::default()).into(),
    ]);

    let mut response = AssistantAgent.stream("First prompt").await.unwrap();
    response.each(|_| true).await.unwrap();
    assert_eq!(response.text.as_deref(), Some("First response"));
    assert_eq!(response.events.len(), 6);

    let mut response = AssistantAgent.stream("Second prompt").await.unwrap();
    response.each(|_| true).await.unwrap();
    assert_eq!(response.text.as_deref(), Some("Second response (Second prompt)"));
    assert_eq!(response.events.len(), 8);

    let mut response = AssistantAgent.stream("Third prompt").await.unwrap();
    response.each(|_| true).await.unwrap();
    assert_eq!(response.text.as_deref(), Some("Third response"));
    assert_eq!(response.events.len(), 6);
}

#[laravel::test(app = common::create)]
async fn faked_agents_can_stream_the_reasoning_that_preceded_an_answer(_app: Application) {
    AssistantAgent::fake([AgentResponse::fake_with_reasoning("They want the temperature.", "It is 12°C.")]);

    let mut response = AssistantAgent.stream("How cold is it?").await.unwrap();
    response.each(|_| true).await.unwrap();

    assert_eq!(response.reasoning, "They want the temperature.");
    assert_eq!(response.text.as_deref(), Some("It is 12°C."));
    assert_eq!(count(&response.events, "reasoning_start"), 1);
    assert_eq!(count(&response.events, "reasoning_end"), 1);
}

#[laravel::test(app = common::create)]
async fn a_faked_stream_reports_no_reasoning_when_the_model_did_not_reason(_app: Application) {
    AssistantAgent::fake(["It is 12°C."]);

    let mut response = AssistantAgent.stream("How cold is it?").await.unwrap();
    response.each(|_| true).await.unwrap();

    assert_eq!(response.reasoning, "");
    assert_eq!(count(&response.events, "reasoning_delta"), 0);
}

#[laravel::test(app = common::create)]
async fn faked_agents_can_stream_the_sources_an_answer_cited(_app: Application) {
    let mut meta = Meta::new("anthropic", "test-model");
    meta.citations = vec![UrlCitation::new("https://laravel.com/docs/mcp", Some("Laravel MCP"))];
    AssistantAgent::fake([TextResponse::new("Laravel MCP ships an MCP server.", TextUsage::default(), meta)]);

    let mut response = AssistantAgent.stream("What does Laravel MCP do?").await.unwrap();
    response.each(|_| true).await.unwrap();

    assert_eq!(count(&response.events, "citation"), 1);
    assert_eq!(response.citations.iter().map(|c| c.url.as_str()).collect::<Vec<_>>(), ["https://laravel.com/docs/mcp"]);
}

#[laravel::test(app = common::create)]
async fn a_faked_stream_reports_no_sources_when_the_answer_cited_nothing(_app: Application) {
    AssistantAgent::fake(["It is 12°C."]);

    let mut response = AssistantAgent.stream("How cold is it?").await.unwrap();
    response.each(|_| true).await.unwrap();

    assert_eq!(count(&response.events, "citation"), 0);
    assert!(response.citations.is_empty());
}

#[laravel::test(app = common::create)]
async fn faked_stream_events_share_the_response_invocation_id(_app: Application) {
    AssistantAgent::fake(["Hello world"]);

    let mut response = AssistantAgent.stream("First prompt").await.unwrap();
    response.each(|_| true).await.unwrap();

    assert!(!response.events.is_empty());
    for event in &response.events {
        assert_eq!(event.invocation_id(), Some(response.invocation_id.as_str()));
    }
}

#[laravel::test(app = common::create)]
async fn faked_empty_response_streams_without_text_events(_app: Application) {
    AssistantAgent::fake([""]);

    let mut response = AssistantAgent.stream("First prompt").await.unwrap();
    response.each(|_| true).await.unwrap();

    assert_eq!(response.text.as_deref().unwrap_or_default(), "");
    assert_eq!(response.events.len(), 2);
    assert_eq!(count(&response.events, "text_start"), 0);
}

#[laravel::test(app = common::create)]
async fn faked_tool_calls_emit_a_tool_call_event_while_streaming(_app: Application) {
    MultiStepToolAgent::fake([
        FakeResponse::from(ToolCall::new("call_123", "FixedNumberGenerator", Map::new())),
        FakeResponse::from("The number is 72019."),
    ]);

    let mut response = MultiStepToolAgent.stream("Generate a number").await.unwrap();
    response.each(|_| true).await.unwrap();

    let tool_call = response.events.iter().find_map(|e| match e {
        StreamEvent::ToolCall(call) => Some(call),
        _ => None,
    });
    assert_eq!(tool_call.expect("a tool call event").tool_call.name, "FixedNumberGenerator");
    assert!(position(&response.events, "tool_call") < position(&response.events, "tool_result"));
}

#[laravel::test(app = common::create)]
async fn faked_paused_approval_responses_emit_a_tool_call_event_before_the_approval_request(_app: Application) {
    ConversationalAgent::fake([AgentResponse::fake_with_pending_approvals(vec![delete_file_approval("call-1")])]);

    let mut response = ConversationalAgent.stream("Delete config/app.php").await.unwrap();
    response.each(|_| true).await.unwrap();

    let tool_call = response.events.iter().find_map(|e| match e {
        StreamEvent::ToolCall(call) => Some(call),
        _ => None,
    });
    assert_eq!(tool_call.map(|c| c.tool_call.id.as_str()), Some("call-1"));
    assert!(position(&response.events, "tool_call") < position(&response.events, "tool_approval_request"));
}

/// The sole `ToolResult` event's result.
fn sole_tool_result(events: &[StreamEvent]) -> Value {
    let results: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::ToolResult(r) => Some(r.tool_result.result.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(results.len(), 1, "expected a sole tool result event");
    results[0].clone()
}

#[laravel::test(app = approvals_app)]
async fn a_faked_agent_runs_an_approved_tool_when_resuming_its_paused_tool_call(_app: Application) {
    RememberingApprovableAgent::fake([
        FakeResponse::from(ToolCall::new("call-1", "ApprovableNumberGenerator", Map::new())),
        FakeResponse::from("Done."),
    ]);

    let mut paused = RememberingApprovableAgent::default().for_user(user()).stream("Generate a number").await.unwrap();
    paused.each(|_| true).await.unwrap();
    let conversation_id = paused.conversation_id.clone().unwrap();

    let mut resumed =
        RememberingApprovableAgent::default().continue_conversation(conversation_id.clone(), Some(user())).stream(approve("call-1")).await.unwrap();
    resumed.each(|_| true).await.unwrap();

    assert_eq!(sole_tool_result(&resumed.events), "72019");
    assert_eq!(ApprovableNumberGenerator::invocations(), 1);
    assert_eq!(resumed.text.as_deref(), Some("Done."));

    let calls = first_step_tool_calls(&conversation_id).await;
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["id"], "call-1");
    assert_eq!(calls[0]["result"], "72019");
}

#[laravel::test(app = approvals_app)]
async fn a_faked_agent_resumes_a_pause_faked_with_pending_approvals(_app: Application) {
    RememberingApprovableAgent::fake([
        FakeResponse::from(AgentResponse::fake_with_pending_approvals(vec![number_approval()])),
        FakeResponse::from("Done."),
    ]);

    let mut paused = RememberingApprovableAgent::default().for_user(user()).stream("Generate a number").await.unwrap();
    paused.each(|_| true).await.unwrap();
    let conversation_id = paused.conversation_id.clone().unwrap();

    let mut resumed =
        RememberingApprovableAgent::default().continue_conversation(conversation_id, Some(user())).stream(approve("call-1")).await.unwrap();
    resumed.each(|_| true).await.unwrap();

    assert_eq!(sole_tool_result(&resumed.events), "72019");
    assert_eq!(ApprovableNumberGenerator::invocations(), 1);
    assert_eq!(resumed.text.as_deref(), Some("Done."));
}

#[laravel::test(app = approvals_app)]
async fn a_faked_agent_runs_an_approved_tool_when_resuming_with_prompt(_app: Application) {
    let events = laravel::event::fake();

    RememberingApprovableAgent::fake([
        FakeResponse::from(ToolCall::new("call-1", "ApprovableNumberGenerator", Map::new())),
        FakeResponse::from("Done."),
    ]);

    let paused = RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").await.unwrap();
    let conversation_id = paused.conversation_id.clone().unwrap();

    let resumed =
        RememberingApprovableAgent::default().continue_conversation(conversation_id.clone(), Some(user())).prompt(approve("call-1")).await.unwrap();

    assert_eq!(resumed.tool_results.len(), 1);
    assert_eq!(resumed.tool_results[0].result, "72019");
    assert_eq!(ApprovableNumberGenerator::invocations(), 1);
    assert_eq!(resumed.text, "Done.");

    let expected = conversation_id.clone();
    events.assert_dispatched_where::<ToolApprovalResolved>(move |event| {
        event.conversation_id.as_deref() == Some(expected.as_str()) && event.tool_results.len() == 1 && event.tool_results[0].result == "72019"
    });

    let calls = first_step_tool_calls(&conversation_id).await;
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["id"], "call-1");
    assert_eq!(calls[0]["result"], "72019");
}

#[laravel::test(app = approvals_app)]
async fn a_faked_agent_rejects_decisions_that_do_not_match_its_paused_tool_call_like_the_real_gateway(_app: Application) {
    RememberingApprovableAgent::fake([
        FakeResponse::from(ToolCall::new("call-1", "ApprovableNumberGenerator", Map::new())),
        FakeResponse::from("Done."),
    ]);

    let paused = RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").await.unwrap();

    let error = RememberingApprovableAgent::default()
        .continue_conversation(paused.conversation_id.clone().unwrap(), Some(user()))
        .prompt(approve("call-9"))
        .await
        .unwrap_err();

    assert!(matches!(error, laravel_ai_rs::Error::ApprovalMismatch { .. }), "{error:?}");
}

#[laravel::test(app = approvals_app)]
async fn a_faked_agent_keeps_answering_a_wildcard_over_a_pause_that_includes_a_tool_it_does_not_have(_app: Application) {
    RememberingApprovableAgent::fake([
        FakeResponse::from(AgentResponse::fake_with_pending_approvals(vec![number_approval(), delete_file_approval("call-2")])),
        FakeResponse::from("Resumed"),
    ]);

    let paused =
        RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number and delete config/app.php").await.unwrap();

    let resumed = RememberingApprovableAgent::default()
        .continue_conversation(paused.conversation_id.clone().unwrap(), Some(user()))
        .prompt(Decisions::new([("*", true)]).unwrap())
        .await
        .unwrap();

    assert!(resumed.tool_results.is_empty());
    assert_eq!(ApprovableNumberGenerator::invocations(), 0);
    assert_eq!(resumed.text, "Resumed");
}

#[laravel::test(app = approvals_app)]
async fn a_faked_agent_keeps_answering_a_pause_for_an_approvable_tool_that_does_not_require_approval(_app: Application) {
    RememberingUngatedApprovableAgent::fake([
        FakeResponse::from(AgentResponse::fake_with_pending_approvals(vec![number_approval()])),
        FakeResponse::from("Resumed"),
    ]);

    let paused = RememberingUngatedApprovableAgent::default().for_user(user()).prompt("Generate a number").await.unwrap();

    let resumed = RememberingUngatedApprovableAgent::default()
        .continue_conversation(paused.conversation_id.clone().unwrap(), Some(user()))
        .prompt(Decisions::new([("call-1", true)]).unwrap())
        .await
        .unwrap();

    assert!(resumed.tool_results.is_empty());
    assert_eq!(ApprovableNumberGenerator::invocations(), 0);
    assert_eq!(resumed.text, "Resumed");
}

#[laravel::test(app = common::create)]
async fn stream_accepts_ai_provider_enum(_app: Application) {
    let fake = AssistantAgent::fake(());

    let mut response = AssistantAgent.stream("Enum stream").provider(Lab::Gemini).await.unwrap();
    response.each(|_| true).await.unwrap();

    fake.assert_prompted(|prompt: &AgentPrompt| prompt.prompt == "Enum stream");
}

#[laravel::test(app = common::create)]
async fn timeout_can_be_passed_to_agent_stream(_app: Application) {
    let fake = AssistantAgent::fake(());

    let mut response = AssistantAgent.stream("Test prompt").timeout(120).await.unwrap();
    response.each(|_| true).await.unwrap();

    fake.assert_prompted(|prompt: &AgentPrompt| prompt.prompt == "Test prompt" && prompt.timeout == 120);
}

#[laravel::test(app = common::create)]
async fn revising_a_resume_prompt_is_a_no_op_since_it_carries_no_prompt_text(_app: Application) {
    let prompt = AgentPrompt {
        agent: std::sync::Arc::new(AssistantAgent),
        prompt: String::new(),
        attachments: vec![],
        provider: AiManager::current().text_provider("groq").unwrap(),
        model: "test-model".into(),
        timeout: 60,
        invocation_id: "test".into(),
        parent_invocation_id: None,
        parent_tool_invocation_id: None,
        approval_decisions: Some(approve("call-1")),
        messages: None,
        tools: None,
    };

    let revised = prompt.append("extra context");

    assert_eq!(revised.prompt, "");
    assert_eq!(revised.approval_decisions, prompt.approval_decisions);
    assert!(Arc::ptr_eq(&revised.provider, &prompt.provider));
}

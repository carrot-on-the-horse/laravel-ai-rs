//! Ported from tests/Feature/ToolApprovalTest.php.
//!
//! Not ported: PHP's `Decision::normalize` type errors for strings and arrays can't happen in
//! Rust, where a decision is a `Decision` or a `bool` by type.

mod common;

use common::agents::{ConversationalAgent, RememberingApprovableAgent};
use common::tools::ApprovableNumberGenerator;
use laravel::broadcast::Channel;
use laravel::event;
use laravel::http::client::{self, FakeResponse};
use laravel::http::{IntoResponse, StatusCode};
use laravel::testing::prelude::*;
use laravel_ai_rs::approvals::{Decision, Decisions, PendingApproval};
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::conversations::{Participant, RemembersConversations};
use laravel_ai_rs::prompt::AgentPrompt;
use laravel_ai_rs::queued::QueuedAgentPrompt;
use laravel_ai_rs::events::{ToolApprovalRequested, ToolApprovalResolved};
use laravel_ai_rs::responses::AgentResponse;
use laravel_ai_rs::responses::data::{Meta, TextUsage};
use laravel_ai_rs::responses::TextResponse;
use laravel_ai_rs::{Error, Promptable, Tool, ToolApprovalExt, ToolRequest};
use serde_json::{Map, Value, json};

fn app() -> Application {
    common::configure_with_database()
        .with_config(|config, _| config.section_mut::<AiConfig>().conversations.generate_title = false)
        .create()
}

fn user() -> Participant {
    Participant::new("stdClass", 1)
}

fn args(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap()
}

fn anthropic_message(id: &str, content: Value, stop_reason: &str) -> FakeResponse {
    client::response().json(json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": content,
        "stop_reason": stop_reason,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }))
}

fn tool_use(ids: &[&str]) -> FakeResponse {
    let content: Vec<Value> =
        ids.iter().map(|id| json!({"type": "tool_use", "id": id, "name": "ApprovableNumberGenerator", "input": {}})).collect();
    anthropic_message("msg_tool_1", Value::Array(content), "tool_use")
}

#[laravel::test]
async fn an_approval_mismatch_renders_as_a_409_carrying_the_pending_approvals() {
    let error = Error::ApprovalMismatch {
        message: "Approval decisions do not match the pending tool calls.".into(),
        pending: vec![PendingApproval::new(
            "call-1",
            "DeleteFile",
            args(json!({"path": "config/app.php"})),
            Some("Deletes a tracked project file"),
        )],
    };

    let response = error.into_response().into_http();

    assert_eq!(response.status(), StatusCode::CONFLICT);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX).await.unwrap();
    assert_eq!(
        serde_json::from_slice::<Value>(&body).unwrap(),
        json!({
            "message": "Approval decisions do not match the pending tool calls.",
            "approvals": [{
                "id": "call-1",
                "tool": "DeleteFile",
                "arguments": {"path": "config/app.php"},
                "reason": "Deletes a tracked project file",
            }],
        })
    );
}

#[test]
fn decision_maps_normalize_booleans_blank_reasons_and_blanket_helpers() {
    let approval = Decisions::new([
        ("call-1", Decision::from(true)),
        ("call-2", Decision::from(false)),
        ("call-3", Decision::edit(args(json!({"path": "/tmp/file"})))),
    ])
    .unwrap();
    let approve_all = Decision::approve_all();
    let reject_all = Decision::reject_all(None);

    assert!(approval.get("call-1").unwrap().is_approved());
    assert!(approval.get("call-2").unwrap().is_rejected());
    assert!(approval.get("call-3").unwrap().is_edited());
    assert_eq!(approval.get("call-3").unwrap().arguments(), Some(&args(json!({"path": "/tmp/file"}))));
    assert_eq!(Decision::reject(Some("")).result(), None);
    assert_eq!(Decision::reject(Some("   ")).result(), None);
    assert_eq!(Decision::reject(Some("Already handled")).result(), Some("Already handled"));
    assert!(approve_all.get("*").unwrap().is_approved());
    assert!(reject_all.get("*").unwrap().is_rejected());
    assert_eq!(reject_all.get("*").unwrap().result(), None);
}

#[test]
fn decision_maps_may_approve_or_reject_every_remaining_tool_call() {
    let approved = Decisions::new([("call-1", false)]).unwrap().approve_remaining();
    let rejected = Decisions::new([("call-1", true)]).unwrap().reject_remaining(Some("Not now"));

    assert!(approved.get("call-1").unwrap().is_rejected());
    assert!(approved.get("*").unwrap().is_approved());
    assert!(rejected.get("call-1").unwrap().is_approved());
    assert!(rejected.get("*").unwrap().is_rejected());
    assert_eq!(rejected.get("*").unwrap().result(), Some("Not now"));
}

#[test]
fn invalid_decision_maps_are_rejected() {
    let wildcard_edit = Decisions::new([("*", Decision::edit(args(json!({"path": "/tmp/file"}))))]).unwrap_err();
    let empty = Decisions::new(Vec::<(String, Decision)>::new()).unwrap_err();

    assert_eq!(wildcard_edit.to_string(), "The wildcard decision may not use the edit action.");
    assert_eq!(empty.to_string(), "Tool approval decisions may not be empty.");
}

#[test]
fn a_paused_response_exposes_everything_a_controller_needs_to_build_its_own_approval_envelope() {
    let pending = PendingApproval::new("call-1", "DeleteFile", args(json!({"path": "config/app.php"})), Some("Deletes a file"));

    let paused = AgentResponse::fake_with_pending_approvals(vec![pending.clone()]).within_conversation("conversation-1");

    assert!(paused.has_pending_approvals());
    assert_eq!(paused.conversation_id.as_deref(), Some("conversation-1"));
    assert_eq!(paused.pending_approvals.iter().map(PendingApproval::to_value).collect::<Vec<_>>(), vec![pending.to_value()]);
}

#[test]
fn non_paused_responses_render_without_the_approval_envelope() {
    let complete = AgentResponse::new("invocation-1", TextResponse::new("Done", TextUsage::default(), Meta::default()))
        .within_conversation("conversation-1");
    let structured = AgentResponse::new(
        "invocation-1",
        TextResponse::structured(json!({"number": 72019}), "72019", TextUsage::default(), Meta::default()),
    );

    assert!(!complete.has_pending_approvals());
    assert_eq!(complete.conversation_id.as_deref(), Some("conversation-1"));
    assert_eq!(complete.text, "Done");
    assert_eq!(complete.to_string(), "Done");
    assert_eq!(structured.to_string(), json!({"number": 72019}).to_string());
    assert_eq!(structured.to_value(), json!({"number": 72019}));
}

#[test]
fn approval_overrides_take_precedence_over_the_tool_default() {
    let request = || ToolRequest::new(Map::new());
    let approval = |tool: &dyn Tool| laravel_ai_rs::tool::approval_for(tool, &request());

    assert!(approval(&ApprovableNumberGenerator).is_some());
    assert!(approval(ApprovableNumberGenerator.without_approval().as_ref()).is_none());
    assert!(approval(ApprovableNumberGenerator.require_approval(Some("Dangerous")).as_ref()).is_some());
    assert_eq!(approval(ApprovableNumberGenerator.require_approval(Some("Dangerous")).as_ref()).unwrap().reason.as_deref(), Some("Dangerous"));
}

#[laravel::test(app = app)]
async fn a_paused_prompt_dispatches_the_tool_approval_requested_event_with_its_conversation(_app: Application) {
    let events = event::fake();
    let _http = client::fake().with("api.anthropic.com/*", tool_use(&["toolu_1"]));

    let paused = RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").provider("anthropic").await.unwrap();

    events.assert_dispatched_where::<ToolApprovalRequested>(|e| {
        e.pending_approvals.len() == 1
            && e.pending_approvals[0].id == "toolu_1"
            && e.conversation_id == paused.conversation_id
            && e.conversation_id.is_some()
    });
}

#[laravel::test(app = app)]
async fn a_paused_stream_dispatches_the_tool_approval_requested_event(_app: Application) {
    let events = event::fake();
    ConversationalAgent::fake([AgentResponse::fake_with_pending_approvals(vec![PendingApproval::new(
        "call-1",
        "DeleteFile",
        args(json!({"path": "config/app.php"})),
        Some("Deletes a file"),
    )])]);

    let mut response = ConversationalAgent.stream("Delete config/app.php").await.unwrap();
    response.collect_events().await.unwrap();

    events.assert_dispatched_where::<ToolApprovalRequested>(|e| e.pending_approvals.len() == 1 && e.pending_approvals[0].id == "call-1");
}

#[laravel::test(app = common::create)]
async fn approval_resumes_flow_through_queue_and_broadcast_delivery_styles(_app: Application) {
    let fake = ConversationalAgent::fake(());
    let approves = |id: &'static str| {
        move |decisions: Option<&Decisions>| decisions.and_then(|d| d.get(id)).is_some_and(Decision::is_approved)
    };
    let call_1 = || Decisions::new([("call-1", true)]).unwrap();

    ConversationalAgent.queue(call_1()).await.unwrap();

    fake.assert_queued(|prompt: &QueuedAgentPrompt| approves("call-1")(prompt.approval_decisions.as_ref()));

    let mut response = ConversationalAgent.broadcast(call_1(), Channel::public("approvals").unwrap()).await.unwrap();
    response.each(|_| true).await.unwrap();

    fake.assert_prompted(|prompt: &AgentPrompt| approves("call-1")(prompt.approval_decisions.as_ref()));

    ConversationalAgent.broadcast_on_queue(call_1(), Channel::public("approvals").unwrap()).await.unwrap();

    fake.assert_queued(|prompt: &QueuedAgentPrompt| approves("call-1")(prompt.approval_decisions.as_ref()));

    ConversationalAgent.queue(Decision::approve_all()).await.unwrap();

    fake.assert_queued(|prompt: &QueuedAgentPrompt| approves("*")(prompt.approval_decisions.as_ref()));
}

#[laravel::test(app = app)]
async fn a_run_that_only_pauses_does_not_dispatch_the_tool_approval_resolved_event(_app: Application) {
    let events = event::fake();
    let _http = client::fake().with("api.anthropic.com/*", tool_use(&["toolu_1"]));

    RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").provider("anthropic").await.unwrap();

    events.assert_not_dispatched::<ToolApprovalResolved>();
}

#[laravel::test(app = app)]
async fn a_mixed_resume_dispatches_the_tool_approval_resolved_event_with_approved_and_denied_results(_app: Application) {
    let events = event::fake();
    let _http = client::fake().with("api.anthropic.com/*", tool_use(&["toolu_1", "toolu_2"]));

    let paused = RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").provider("anthropic").await.unwrap();
    RememberingApprovableAgent::default()
        .continue_conversation(paused.conversation_id.clone().unwrap(), Some(user()))
        .prompt(Decisions::new([("toolu_1", true), ("toolu_2", false)]).unwrap())
        .provider("anthropic")
        .await
        .unwrap();

    events.assert_dispatched_where::<ToolApprovalResolved>(|e| {
        e.tool_results.len() == 2
            && e.tool_results[0].id == "toolu_1"
            && !e.tool_results[0].denied
            && e.tool_results[1].id == "toolu_2"
            && e.tool_results[1].denied
            && e.conversation_id.is_some()
    });
}

#[laravel::test(app = app)]
async fn an_approved_streamed_resume_dispatches_the_tool_approval_resolved_event(_app: Application) {
    let events = event::fake();
    let _http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(tool_use(&["toolu_1"]))
            .push(anthropic_message("msg_2", json!([{"type": "text", "text": "The number is 72019."}]), "end_turn")),
    );

    let paused = RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").provider("anthropic").await.unwrap();
    let mut response = RememberingApprovableAgent::default()
        .continue_conversation(paused.conversation_id.clone().unwrap(), Some(user()))
        .stream(Decisions::new([("toolu_1", true)]).unwrap())
        .provider("anthropic")
        .await
        .unwrap();
    response.collect_events().await.unwrap();

    events.assert_dispatched_where::<ToolApprovalResolved>(|e| {
        e.tool_results.len() == 1 && e.tool_results[0].id == "toolu_1" && !e.tool_results[0].denied
    });
}

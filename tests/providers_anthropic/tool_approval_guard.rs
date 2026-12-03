//! Ported from tests/Feature/Providers/Anthropic/ToolApprovalGuardTest.php.
//!
//! PHP's `ApprovalNotResumableException` is `Error::ApprovalNotResumable`, and the fixtures'
//! static counters are per thread.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::gateway::fake::FakeResponse as FakeAgentResponse;
use laravel_ai_rs::messages::Message;
use laravel_ai_rs::responses::data::ToolCall;
use laravel_ai_rs::streaming::events::StreamEvent;
use laravel_ai_rs::vercel::Vercel;
use laravel_ai_rs::{Error, Promptable};
use serde_json::{Map, Value, json};

use crate::common::agents::{RememberingApprovableAgent, StatelessApprovableAgent, StatelessMixedToolsAgent};
use crate::common::tools::{ApprovableNumberGenerator, SideEffectRecorder};

fn database_app() -> Application {
    crate::common::configure_with_database()
        .with_config(|config, _| config.section_mut::<AiConfig>().conversations.generate_title = false)
        .create()
}

fn message(id: &str, content: Value, stop_reason: &str) -> FakeResponse {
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

fn tool_use(id: &str, name: &str) -> Value {
    json!({"type": "tool_use", "id": id, "name": name, "input": {}})
}

fn gated_call() -> FakeResponse {
    message("msg_tool_1", json!([tool_use("toolu_1", "ApprovableNumberGenerator")]), "tool_use")
}

#[laravel::test(app = crate::common::create)]
async fn a_gated_tool_on_a_non_conversational_agent_throws_when_it_pauses(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", gated_call());

    let error = StatelessApprovableAgent.prompt("Generate a number").provider("anthropic").await.unwrap_err();

    assert!(matches!(error, Error::ApprovalNotResumable), "{error:?}");
}

#[laravel::test(app = crate::common::create)]
async fn a_gated_tool_on_a_non_conversational_agent_throws_before_streaming_a_pause_to_the_client(_app: Application) {
    StatelessApprovableAgent::fake([FakeAgentResponse::from(ToolCall::new("toolu_1", "ApprovableNumberGenerator", Map::new()).with_result_id("result-1"))]);

    let mut stream = StatelessApprovableAgent.stream("Generate a number").await.unwrap();
    let mut events = Vec::new();
    let result = stream
        .each(|event| {
            events.push(event.clone());
            true
        })
        .await;

    assert!(matches!(result, Err(Error::ApprovalNotResumable)), "{result:?}");
    assert!(!events.iter().any(|event| matches!(event, StreamEvent::ToolApprovalRequest(_))));
}

#[laravel::test(app = crate::common::create)]
async fn a_gated_tool_pauses_instead_of_throwing_when_the_client_replays_history_even_on_the_first_turn(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", gated_call());

    let paused = StatelessApprovableAgent.with_messages(Vec::<Message>::new()).unwrap().prompt("Generate a number").provider("anthropic").await.unwrap();

    assert!(paused.has_pending_approvals());
    assert_eq!(paused.pending_approvals[0].id, "toolu_1");
}

#[laravel::test(app = crate::common::create)]
async fn a_stateless_pause_resumes_from_client_replayed_history_when_approved(_app: Application) {
    ApprovableNumberGenerator::reset();
    let _http = client::fake().with("api.anthropic.com/*", message("msg_2", json!([{"type": "text", "text": "The number is 72019."}]), "end_turn"));

    let chat = Vercel::chat([
        json!({"id": "m1", "role": "user", "parts": [{"type": "text", "text": "Generate a number"}]}),
        json!({"id": "m2", "role": "assistant", "parts": [
            {"type": "tool-ApprovableNumberGenerator", "toolCallId": "toolu_1", "state": "approval-responded", "input": {}, "approval": {"id": "toolu_1", "approved": true}},
        ]}),
    ]);

    let response = StatelessApprovableAgent.with_messages(chat.history()).unwrap().prompt(&chat).provider("anthropic").await.unwrap();

    assert_eq!(ApprovableNumberGenerator::invocations(), 1);
    assert_eq!(response.text, "The number is 72019.");
}

#[laravel::test(app = database_app)]
async fn a_gated_tool_on_a_conversational_agent_pauses_ownerless_instead_of_throwing(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", gated_call());

    let paused = RememberingApprovableAgent::default().prompt("Generate a number").provider("anthropic").await.unwrap();

    assert!(paused.has_pending_approvals());
    assert!(paused.conversation_id.is_some());
    assert!(paused.conversation_participant.is_none());
}

#[laravel::test(app = crate::common::create)]
async fn a_non_resumable_pause_runs_its_step_then_throws(_app: Application) {
    SideEffectRecorder::reset();
    let _http = client::fake().with(
        "api.anthropic.com/*",
        message(
            "msg_tool_1",
            json!([tool_use("toolu_side", "SideEffectRecorder"), tool_use("toolu_gated", "ApprovableNumberGenerator")]),
            "tool_use",
        ),
    );

    // The pause is rejected because the agent cannot resume; its ungated companion runs first, as any step's would.
    let error = StatelessMixedToolsAgent.prompt("Record and generate").provider("anthropic").await.unwrap_err();

    assert!(matches!(error, Error::ApprovalNotResumable), "{error:?}");
    assert_eq!(SideEffectRecorder::invocations(), 1);
}

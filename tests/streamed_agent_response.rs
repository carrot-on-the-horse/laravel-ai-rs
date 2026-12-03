//! Ported from tests/Unit/Responses/StreamedAgentResponseTest.php.

use laravel_ai_rs::approvals::PendingApproval;
use laravel_ai_rs::responses::data::{FinishReason, Meta, Step, TextUsage};
use laravel_ai_rs::streaming::events::{StreamEnd, ToolApprovalRequest};
use laravel_ai_rs::streaming::{StreamEvent, StreamedAgentResponse};
use serde_json::{Map, json};

fn streamed_response_for(events: Vec<StreamEvent>) -> StreamedAgentResponse {
    StreamedAgentResponse::new("invocation-id", events, Meta::default())
}

fn streamed_step(text: &str) -> Step {
    Step {
        text: text.into(),
        finish_reason: FinishReason::Stop,
        reasoning: "I thought about it.".into(),
        replay_blocks: vec![json!({"type": "thinking", "signature": "sig-1"})],
        ..Step::default()
    }
}

#[test]
fn a_paused_stream_exposes_the_steps_carried_by_the_approval_request() {
    let response = streamed_response_for(vec![
        ToolApprovalRequest {
            id: "e1".into(),
            invocation_id: None,
            pending_approvals: vec![PendingApproval::new("call-1", "DeleteFile", Map::new(), Some("Deletes a file"))],
            steps: vec![streamed_step("")],
            timestamp: 1,
        }
        .into(),
    ]);

    assert_eq!(response.response.response.steps[0].replay_blocks, vec![json!({"type": "thinking", "signature": "sig-1"})]);
}

#[test]
fn a_completed_stream_exposes_the_steps_carried_by_the_stream_end() {
    let response = streamed_response_for(vec![
        StreamEnd { id: "e1".into(), invocation_id: None, reason: "stop".into(), usage: TextUsage::default(), steps: vec![streamed_step("Done.")], timestamp: 1 }
            .into(),
    ]);

    let steps = &response.response.response.steps;
    assert_eq!(steps.len(), 1);
    assert_eq!(steps[0].text, "Done.");
    assert_eq!(steps[0].reasoning, "I thought about it.");
}

#[test]
fn a_stream_carrying_neither_event_exposes_no_steps() {
    assert!(streamed_response_for(Vec::new()).response.response.steps.is_empty());
}

//! Ported from tests/Unit/Streaming/ToolApprovalRequestTest.php.
//!
//! PHP's `toArray()` is `StreamEvent::to_value()`.

use laravel_ai_rs::approvals::PendingApproval;
use laravel_ai_rs::responses::data::{FinishReason, Step};
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::ToolApprovalRequest;
use serde_json::{Map, json};

fn paused_step() -> Step {
    Step { finish_reason: FinishReason::ToolCalls, replay_blocks: vec![json!({"type": "thinking", "signature": "sig-1"})], ..Step::default() }
}

#[test]
fn the_replay_state_never_reaches_a_serialized_event() {
    let event = StreamEvent::from(ToolApprovalRequest {
        id: "event-id".into(),
        invocation_id: None,
        pending_approvals: vec![PendingApproval::new("call-1", "DeleteFile", Map::new(), Some("Deletes a file"))],
        steps: vec![paused_step()],
        timestamp: 1,
    });

    let array = event.to_value();

    assert!(array.get("steps").is_none());
    assert_eq!(array["type"], "tool_approval_request");
}

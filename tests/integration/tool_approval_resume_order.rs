//! Ported from tests/Integration/ToolApprovalResumeOrderTest.php.
//!
//! It runs Claude Sonnet at maximum effort through three turns, so it also needs
//! `AI_LIVE_EXPENSIVE=1`. PHP's `(object) ['id' => 1]` participant is
//! `Participant::new("stdClass", 1)`.

use std::sync::Arc;

use crate::common::tools::{ApprovableNumberGenerator, FixedNumberGenerator};
use crate::live;
use laravel::testing::prelude::*;
use laravel_ai_rs::approvals::Decisions;
use laravel_ai_rs::conversations::{Conversation, Participant, RemembersConversations};
use laravel_ai_rs::{Agent, Promptable, Tool};
use serde_json::{Map, Value, json};

const MODEL: &str = "claude-sonnet-5-5";

#[derive(Default)]
struct ResumeOrderAgent {
    conversation: Conversation,
}

impl Agent for ResumeOrderAgent {
    fn instructions(&self) -> String {
        "In your first response, call ApprovableNumberGenerator and FixedNumberGenerator together, ApprovableNumberGenerator first. \
         Once you have both results, call ApprovableNumberGenerator exactly once more, alone. Then reply with one short sentence listing the numbers. \
         Before every tool call, think carefully about whether the numbers so far look cryptographically plausible."
            .into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(ApprovableNumberGenerator), Arc::new(FixedNumberGenerator::default())]
    }

    fn provider_options(&self, _provider: &str) -> Option<Map<String, Value>> {
        json!({
            "thinking": {"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}},
            "output_config": {"effort": "max"},
        })
        .as_object()
        .cloned()
    }

    fn conversation(&self) -> Option<&Conversation> {
        Some(&self.conversation)
    }
}

fn app() -> Application {
    live::configure_with_database()
        .with_config(|config, _| {
            let ai = config.section_mut::<laravel_ai_rs::config::AiConfig>();
            ai.conversations.generate_title = false;
            ai.provider_mut("anthropic").insert("anthropic_beta".into(), "thinking-binding-controls-2026-08-01".into());
        })
        .create()
}

#[laravel::test(app = app)]
#[ignore = "live: set AI_LIVE=1 and AI_LIVE_EXPENSIVE=1"]
async fn a_second_resume_replays_a_mixed_batch_so_the_thinking_signed_after_the_first_resume_still_verifies(_app: Application) {
    if !live::requires(&["anthropic"]) || !live::expensive() {
        return;
    }
    let user = Participant::new("stdClass", 1);

    let paused = ResumeOrderAgent::default().for_user(user.clone()).prompt("Generate the numbers.").provider("anthropic").model(MODEL).await.unwrap();

    assert_eq!(paused.tool_calls.iter().map(|call| call.name.as_str()).collect::<Vec<_>>(), ["ApprovableNumberGenerator", "FixedNumberGenerator"]);
    let conversation_id = paused.conversation_id.clone().expect("a conversation");

    let paused_again = ResumeOrderAgent::default()
        .continue_conversation(conversation_id.clone(), Some(user.clone()))
        .prompt(Decisions::new([(paused.pending_approvals[0].id.clone(), true)]).unwrap())
        .provider("anthropic")
        .model(MODEL)
        .await
        .unwrap();

    assert!(paused_again.has_pending_approvals());

    let resumed = ResumeOrderAgent::default()
        .continue_conversation(conversation_id, Some(user))
        .prompt(Decisions::new([(paused_again.pending_approvals[0].id.clone(), true)]).unwrap())
        .provider("anthropic")
        .model(MODEL)
        .await
        .unwrap();

    assert!(!resumed.has_pending_approvals());
    assert!(!resumed.text.is_empty());
}

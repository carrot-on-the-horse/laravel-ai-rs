//! Ported from tests/Integration/CodeExecutionTest.php.

use std::sync::Arc;

use crate::live::{self, CODE_EXECUTION_PROVIDERS};
use laravel::testing::prelude::*;
use laravel_ai_rs::provider_tools::CodeExecution;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::{AnonymousAgent, Promptable, Tool, agent};

const INSTRUCTIONS: &str = "Use the code execution tool to compute the answer. Reply with the hex digest only.";
const QUESTION: &str = "What is the SHA-256 hex digest of the exact ASCII string laravel-ai-code-execution?";
const DIGEST: &str = "914b82ea0d8d6269b1eb6a8ea80c929ea3035c7286daa71bfafb051a16fd3a9e";

fn executing_agent() -> AnonymousAgent {
    agent().with_instructions(INSTRUCTIONS).with_tools([Arc::new(CodeExecution::new()) as Arc<dyn Tool>])
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn agents_answer_using_the_hosted_code_execution_tool(_app: Application) {
    for case in live::cases(CODE_EXECUTION_PROVIDERS) {
        case.announce();

        let response = executing_agent().prompt(QUESTION).provider(case.provider).model(case.model()).await.unwrap();

        assert!(response.text.contains(DIGEST), "{}", response.text);
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn agents_stream_provider_tool_events_while_using_the_hosted_code_execution_tool(_app: Application) {
    for case in live::cases(CODE_EXECUTION_PROVIDERS) {
        case.announce();

        let mut response = executing_agent().stream(QUESTION).provider(case.provider).model(case.model()).await.unwrap();
        let events = response.collect_events().await.unwrap();

        let provider_events: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                StreamEvent::ProviderToolEvent(event) => Some(event),
                _ => None,
            })
            .collect();
        let text: String = events
            .iter()
            .filter_map(|event| match event {
                StreamEvent::TextDelta(delta) => Some(delta.delta.as_str()),
                _ => None,
            })
            .collect();

        assert!(provider_events.iter().any(|event| event.data.to_string().contains("sha256")));
        assert_eq!(provider_events[0].provider, case.provider);
        assert!(text.contains(DIGEST), "{text}");
    }
}

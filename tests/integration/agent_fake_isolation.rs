//! Ported from tests/Integration/AgentFakeIsolationTest.php.

use crate::common::agents::AssistantAgent;
use crate::live;
use laravel::testing::prelude::*;
use laravel_ai_rs::{Agent, Promptable};

const QUESTION: &str = "What is the name of the PHP framework created by Taylor Otwell?";

/// tests/Fixtures/Agents/SecondaryAssistantAgent.php
struct SecondaryAssistantAgent;

impl Agent for SecondaryAssistantAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that responds extremely concisely to all queries.".into()
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn faking_one_agent_doesnt_affect_another_agent(_app: Application) {
    if !live::requires(&["groq"]) {
        return;
    }
    AssistantAgent::fake(["Fake response"]);

    let fake = AssistantAgent.prompt(QUESTION).provider("groq").model("openai/gpt-oss-20b").await.unwrap();
    let real = SecondaryAssistantAgent.prompt(QUESTION).provider("groq").model("openai/gpt-oss-20b").await.unwrap();

    assert_eq!(fake.text, "Fake response");
    assert!(real.text.contains("Laravel"), "{}", real.text);
}

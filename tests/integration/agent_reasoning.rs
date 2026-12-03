//! Ported from tests/Integration/AgentReasoningTest.php.
//!
//! PHP's `(object) ['id' => 1]` participant is `Participant::new("stdClass", 1)`.

use std::sync::Arc;

use crate::common::tools::FixedNumberGenerator;
use crate::live::{self, TOOL_REPLAY_PROVIDERS};
use laravel::db::{self, col};
use laravel::testing::prelude::*;
use laravel_ai_rs::conversations::{Conversation, Participant, RemembersConversations};
use laravel_ai_rs::messages::Message;
use laravel_ai_rs::{Agent, Lab, Promptable, Tool};
use serde_json::{Map, Value, json};

/// The anonymous agent of "models can replay conversation history with tool calls".
struct ReplayingAgent {
    messages: Vec<Message>,
    is_reasoning: bool,
}

impl Agent for ReplayingAgent {
    fn instructions(&self) -> String {
        "For every request, call the FixedNumberGenerator tool before answering. Answer with one short sentence.".into()
    }

    fn conversational(&self) -> bool {
        true
    }

    fn messages(&self) -> Vec<Message> {
        self.messages.clone()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(FixedNumberGenerator::default())]
    }

    fn provider_options(&self, provider: &str) -> Option<Map<String, Value>> {
        let reasoning = self.is_reasoning && matches!(Lab::try_from_str(provider), Some(Lab::OpenAI | Lab::Azure));
        reasoning.then(|| json!({"reasoning": {"effort": "high"}}).as_object().cloned().unwrap())
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn models_can_replay_conversation_history_with_tool_calls(_app: Application) {
    for (label, provider, model, is_reasoning) in live::rows(TOOL_REPLAY_PROVIDERS, |row| row.1) {
        eprintln!("--- {label} ({provider} / {model})");
        let first_prompt = "What fixed number is available?";

        // First turn: the model calls the tool (with or without reasoning blocks)...
        let first = ReplayingAgent { messages: Vec::new(), is_reasoning }.prompt(first_prompt).provider(provider).model(model).await.unwrap();

        assert_eq!(first.tool_calls.len(), 1);
        assert!(!first.text.is_empty());

        // Second turn: replay the full history, including any reasoning and tool calls...
        let mut history = vec![Message::user(first_prompt)];
        history.extend(first.messages.clone());
        let second = ReplayingAgent { messages: history, is_reasoning }
            .prompt("Thanks. Confirm the fixed number again.")
            .provider(provider)
            .model(model)
            .await
            .unwrap();

        assert!(second.text.contains("72019"), "{}", second.text);
    }
}

/// tests/Fixtures/Agents/RememberingToolAgent.php
#[derive(Default)]
struct RememberingToolAgent {
    conversation: Conversation,
    extra_provider_options: Option<Map<String, Value>>,
}

impl Agent for RememberingToolAgent {
    fn instructions(&self) -> String {
        "Call the FixedNumberGenerator tool before answering. Answer with one short sentence.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(FixedNumberGenerator::default())]
    }

    fn provider_options(&self, _provider: &str) -> Option<Map<String, Value>> {
        self.extra_provider_options.clone()
    }

    fn conversation(&self) -> Option<&Conversation> {
        Some(&self.conversation)
    }
}

#[derive(Debug, db::FromRow)]
struct Row {
    steps: String,
}

#[laravel::test(app = live::app_with_database)]
#[ignore = "live: set AI_LIVE=1"]
async fn reasoning_conversation_roundtrips_through_database_storage(_app: Application) {
    if !live::requires(&["openai"]) {
        return;
    }
    let user = Participant::new("stdClass", 1);
    let agent = RememberingToolAgent { extra_provider_options: json!({"reasoning": {"effort": "high"}}).as_object().cloned(), ..Default::default() };

    let first = agent.for_user(user.clone()).prompt("What fixed number is available?").provider("openai").model("gpt-6-luna").await.unwrap();

    assert_eq!(first.tool_calls.len(), 1);
    assert!(!first.text.is_empty());
    let conversation_id = first.conversation_id.clone().expect("a conversation");

    let row: Row = db::table("agent_conversation_messages")
        .select(["steps"])
        .filter(col("conversation_id").eq(conversation_id.clone()) & col("role").eq("assistant"))
        .first()
        .await
        .unwrap()
        .expect("an assistant row");
    let step = serde_json::from_str::<Value>(&row.steps).unwrap()[0].clone();

    assert_eq!(step["tool_calls"].as_array().map(Vec::len), Some(1));
    assert!(step["tool_calls"][0].get("reasoning_id").is_none());
    assert!(step["replay_blocks"].as_array().into_iter().flatten().any(|block| block["type"] == "reasoning"));

    let second = RememberingToolAgent::default()
        .continue_conversation(conversation_id, Some(user))
        .prompt("Confirm the fixed number again.")
        .provider("openai")
        .model("gpt-4.1")
        .await
        .unwrap();

    assert!(second.text.contains("72019"), "{}", second.text);
}

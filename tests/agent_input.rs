//! Ported from tests/Feature/AgentInputTest.php.
//!
//! An agent is moved into the prompt it sends, so ad-hoc history set with
//! `Promptable::with_messages` goes with that one prompt by construction; "ad-hoc message
//! history does not leak into a later prompt" checks the second prompt carries none. PHP's
//! `LogicException` from `withMessages()` is an `Error::Logic` result.
//!
//! PHP's `broadcastOnQueue(.., [])` passes no channels; the Rust tests pass an empty list.

mod common;

use common::agents::{AssistantAgent, ConversationalAgent};
use laravel::testing::prelude::*;
use laravel_ai_rs::approvals::{Decision, Decisions};
use laravel_ai_rs::files::Image;
use laravel_ai_rs::messages::{Message, UserMessage};
use laravel_ai_rs::prompt::AgentPrompt;
use laravel_ai_rs::queued::QueuedAgentPrompt;
use laravel::broadcast::Channel;
use laravel_ai_rs::{AgentInput, Error, Promptable};
use serde_json::json;

fn app() -> Application {
    common::create()
}

/// `agentInput()`.
struct Input {
    message: Option<UserMessage>,
    decisions: Option<Decisions>,
}

impl AgentInput for Input {
    fn message(&self) -> Option<UserMessage> {
        self.message.clone()
    }

    fn decisions(&self) -> Option<Decisions> {
        self.decisions.clone()
    }
}

fn user_message(content: &str) -> UserMessage {
    UserMessage { content: content.into(), attachments: Vec::new() }
}

#[laravel::test(app = app)]
async fn a_user_message_may_be_given_as_the_prompt(_app: Application) {
    let fake = AssistantAgent::fake(["Hello there."]);

    let image = Image::from_base64("aW1hZ2U=" /* base64_encode('image') */, Some("image/png"));
    let response = AssistantAgent.prompt(UserMessage { content: "Hello".into(), attachments: vec![image] }).await.unwrap();

    assert_eq!(response.text, "Hello there.");
    fake.assert_prompted(|prompt: &AgentPrompt| {
        prompt.prompt == "Hello" && prompt.attachments.len() == 1 && prompt.attachments[0].to_value()["type"] == "base64-image"
    });
}

#[laravel::test(app = app)]
async fn a_user_message_may_be_given_as_the_prompt_when_streaming(_app: Application) {
    let fake = AssistantAgent::fake(["Hello there."]);

    AssistantAgent.stream(user_message("Hello")).await.unwrap().collect_events().await.unwrap();

    fake.assert_prompted("Hello");
}

#[laravel::test(app = app)]
async fn agent_input_resolves_to_its_user_message(_app: Application) {
    let fake = AssistantAgent::fake(["Hello there."]);

    AssistantAgent.prompt(&Input { message: Some(user_message("From agent input")), decisions: None }).await.unwrap();

    fake.assert_prompted("From agent input");
}

#[laravel::test(app = app)]
async fn agent_input_resolves_to_its_approval_decisions_before_its_user_message(_app: Application) {
    let _queue = laravel::queue::fake();
    let fake = AssistantAgent::fake(());

    AssistantAgent
        .queue(&Input { message: Some(user_message("Ignored")), decisions: Some(Decision::approve_all()) })
        .await
        .unwrap();

    fake.assert_queued(|prompt: &QueuedAgentPrompt| prompt.has_approval_decisions());
}

#[laravel::test(app = app)]
async fn empty_agent_input_is_rejected(_app: Application) {
    AssistantAgent::fake(());

    let error = AssistantAgent.prompt(&Input { message: None, decisions: None }).await.unwrap_err();

    assert!(matches!(error, Error::InvalidArgument(_)));
    assert_eq!(error.to_string(), "The agent input contains no user message or approval decisions.");
}

#[laravel::test(app = app)]
async fn ad_hoc_message_history_is_sent_ahead_of_the_prompt(_app: Application) {
    let fake = AssistantAgent::fake(["How can I help?"]);

    let history = vec![Message::user("Hello"), Message::assistant("Hi! How can I help you today?")];

    AssistantAgent.with_messages(history.clone()).unwrap().prompt("What is Laravel?").await.unwrap();

    fake.assert_prompted(|prompt: &AgentPrompt| prompt.messages.as_ref() == Some(&history) && prompt.prompt == "What is Laravel?");
}

#[laravel::test(app = app)]
async fn ad_hoc_message_history_may_be_given_as_raw_arrays(_app: Application) {
    let fake = AssistantAgent::fake(["Sure."]);

    AssistantAgent.with_messages([json!({"role": "user", "content": "Hello"})]).unwrap().prompt("Continue").await.unwrap();

    fake.assert_prompted(|prompt: &AgentPrompt| {
        prompt.messages.as_ref().is_some_and(|messages| messages.len() == 1 && messages[0] == Message::user("Hello"))
    });
}

#[laravel::test(app = app)]
async fn ad_hoc_message_history_may_be_given_as_ui_message_arrays(_app: Application) {
    let fake = AssistantAgent::fake(["Sure."]);

    AssistantAgent
        .with_messages([json!({"role": "user", "parts": [{"type": "text", "text": "Hello"}]})])
        .unwrap()
        .prompt("Continue")
        .await
        .unwrap();

    fake.assert_prompted(|prompt: &AgentPrompt| {
        prompt.messages.as_ref().is_some_and(|messages| messages.len() == 1 && messages[0].content() == Some("Hello"))
    });
}

#[test]
fn ad_hoc_message_history_may_not_be_combined_with_a_conversational_agent() {
    let result = ConversationalAgent.with_messages([user_message("Hello")]);

    assert!(matches!(result, Err(Error::Logic(_))));
}

#[laravel::test(app = app)]
async fn ad_hoc_message_history_does_not_leak_into_a_later_prompt(_app: Application) {
    let fake = AssistantAgent::fake(["First.", "Second."]);

    AssistantAgent.with_messages([user_message("Hello")]).unwrap().prompt("First prompt").await.unwrap();
    AssistantAgent.prompt("Second prompt").await.unwrap();

    fake.assert_prompted(|prompt: &AgentPrompt| prompt.prompt == "First prompt" && prompt.messages.as_ref().is_some_and(|m| m.len() == 1));
    fake.assert_prompted(|prompt: &AgentPrompt| prompt.prompt == "Second prompt" && prompt.messages.is_none());
}

#[laravel::test(app = app)]
async fn agent_input_resolves_to_its_approval_decisions_when_broadcasting_on_the_queue(_app: Application) {
    let _queue = laravel::queue::fake();
    let fake = AssistantAgent::fake(());

    AssistantAgent
        .broadcast_on_queue(&Input { message: Some(user_message("Ignored")), decisions: Some(Decision::approve_all()) }, Vec::<Channel>::new())
        .await
        .unwrap();

    fake.assert_queued(|prompt: &QueuedAgentPrompt| prompt.has_approval_decisions());
}

#[laravel::test(app = app)]
async fn a_user_message_keeps_its_attachments_when_broadcasting_on_the_queue(_app: Application) {
    let _queue = laravel::queue::fake();
    let fake = AssistantAgent::fake(());

    let image = Image::from_base64("aW1hZ2U=" /* base64_encode('image') */, Some("image/png"));
    AssistantAgent
        .broadcast_on_queue(UserMessage { content: "Hello".into(), attachments: vec![image] }, Vec::<Channel>::new())
        .await
        .unwrap();

    fake.assert_queued(|prompt: &QueuedAgentPrompt| {
        prompt.prompt == "Hello" && prompt.attachments.len() == 1 && prompt.attachments[0].to_value()["type"] == "base64-image"
    });
}

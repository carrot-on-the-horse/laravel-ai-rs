//! Ported from tests/Feature/RemembersConversationsTest.php.
//!
//! PHP reads a participant's type and key from an Eloquent model or an object with an `id`;
//! Rust passes a [`Participant`] (implement `From<&YourModel>` for it).

mod common;

use std::sync::{Arc, Mutex};

use common::agents::RememberingAssistantAgent;
use laravel::db;
use laravel::testing::prelude::*;
use laravel_ai_rs::conversations::{ConversationStore, Participant, ParticipantKey, RemembersConversations, use_store};
use laravel_ai_rs::messages::{Message, UserMessage};
use laravel_ai_rs::prompt::AgentPrompt;
use laravel_ai_rs::responses::AgentResponse;
use laravel_ai_rs::responses::data::ToolResult;
use laravel_ai_rs::{Agent, Error, Promptable};

fn app() -> Application {
    common::create_with_database()
}

fn app_without_titles() -> Application {
    common::configure_with_database()
        .with_config(|config, _| config.section_mut::<laravel_ai_rs::config::AiConfig>().conversations.generate_title = false)
        .create()
}

/// A store that records what it was asked and answers from a closure.
#[derive(Default)]
struct RecordingStore {
    received: Mutex<Option<(String, ParticipantKey, String)>>,
    latest: Option<fn(&str) -> Option<String>>,
}

#[async_trait::async_trait]
impl ConversationStore for RecordingStore {
    async fn latest_conversation_id(&self, participant_type: &str, participant_id: &ParticipantKey, agent: &str) -> Result<Option<String>, Error> {
        *self.received.lock().unwrap() = Some((participant_type.into(), participant_id.clone(), agent.into()));
        Ok(self.latest.map_or(Some("conversation-1".into()), |latest| latest(participant_type)))
    }

    async fn store_conversation(&self, _: Option<&str>, _: Option<&ParticipantKey>, _: &str, _: Option<String>) -> Result<String, Error> {
        Ok("conversation-1".into())
    }

    async fn store_user_message(&self, _: &str, _: Option<&str>, _: Option<&ParticipantKey>, _: &str, _: &UserMessage) -> Result<String, Error> {
        Ok("user-1".into())
    }

    async fn store_assistant_message(
        &self,
        _: &str,
        _: Option<&str>,
        _: Option<&ParticipantKey>,
        _: &AgentPrompt,
        _: &AgentResponse,
        _: Option<&Error>,
    ) -> Result<Option<String>, Error> {
        Ok(Some("assistant-1".into()))
    }

    async fn latest_conversation_messages(&self, _: &str, _: usize) -> Result<Vec<Message>, Error> {
        Ok(Vec::new())
    }

    async fn store_approval_results(&self, _: &str, _: &[ToolResult]) -> Result<(), Error> {
        Ok(())
    }
}

#[laravel::test(app = app)]
async fn it_threads_the_participant_type_into_latest_conversation_id_when_continuing_the_last_conversation(_app: Application) {
    let store = Arc::new(RecordingStore {
        latest: Some(|kind| (kind == "admin").then(|| "conversation-admin".to_string())),
        ..Default::default()
    });
    use_store(store.clone());

    let agent = RememberingAssistantAgent::default().continue_last_conversation(Participant::new("admin", 7)).await.unwrap();

    // The participant's morph type reaches the store, so it resolves that participant's own conversation...
    let (kind, _, stored_agent) = store.received.lock().unwrap().clone().unwrap();
    assert_eq!(kind, "admin");
    assert_eq!(stored_agent, RememberingAssistantAgent::default().stored_name());
    assert_eq!(agent.current_conversation().as_deref(), Some("conversation-admin"));
}

#[laravel::test(app = app)]
async fn it_continues_the_last_conversation_through_a_store_that_ignores_the_participant_type(_app: Application) {
    use_store(Arc::new(RecordingStore::default()));

    let agent = RememberingAssistantAgent::default().continue_last_conversation(Participant::new("stdClass", 7)).await.unwrap();

    assert_eq!(agent.current_conversation().as_deref(), Some("conversation-1"));
}

#[laravel::test(app = app)]
async fn it_resolves_the_participant_id_via_get_key_for_models_with_custom_primary_keys(_app: Application) {
    let store = Arc::new(RecordingStore::default());
    use_store(store.clone());

    RememberingAssistantAgent::default().continue_last_conversation(Participant::new("App\\Models\\Device", "uuid-123")).await.unwrap();

    // The participant's real primary key reaches the store, even when it is not named "id"...
    let (_, key, _) = store.received.lock().unwrap().clone().unwrap();
    assert_eq!(key, ParticipantKey::String("uuid-123".into()));
}

#[test]
fn it_starts_a_conversation_for_the_participant_when_no_conversation_id_is_given() {
    let participant = Participant::new("stdClass", 7);

    let agent = RememberingAssistantAgent::default().continue_or_start(None::<String>, &participant);

    assert_eq!(agent.current_conversation(), None);
    assert_eq!(agent.conversation_participant(), Some(participant));
}

#[test]
fn it_continues_the_given_conversation_for_the_participant() {
    let participant = Participant::new("stdClass", 7);

    let agent = RememberingAssistantAgent::default().continue_or_start(Some("conversation-1"), &participant);

    assert_eq!(agent.current_conversation().as_deref(), Some("conversation-1"));
    assert_eq!(agent.conversation_participant(), Some(participant));
}

#[laravel::test(app = app_without_titles)]
async fn it_starts_a_conversation_on_the_first_turn_and_continues_it_on_the_next(_app: Application) {
    let participant = Participant::new("stdClass", 7);
    RememberingAssistantAgent::fake(["First answer.", "Second answer."]);

    // A route passes whatever the request carried, which is nothing on the first turn...
    let first = RememberingAssistantAgent::default().continue_or_start(None::<String>, &participant).prompt("Hello.").await.unwrap();
    let second = RememberingAssistantAgent::default()
        .continue_or_start(first.conversation_id.clone(), &participant)
        .prompt("Tell me more.")
        .await
        .unwrap();

    assert!(first.conversation_id.is_some());
    assert_eq!(second.conversation_id, first.conversation_id);
    assert_eq!(db::table("agent_conversations").count().await.unwrap(), 1);
    assert_eq!(db::table("agent_conversation_messages").count().await.unwrap(), 4);
}

#[laravel::test(app = app_without_titles)]
async fn a_continued_conversation_sends_its_stored_messages_with_the_next_prompt(_app: Application) {
    let participant = Participant::new("stdClass", 7);
    let fake = RememberingAssistantAgent::fake(["First answer.", "Second answer."]);

    let first = RememberingAssistantAgent::default().for_user(&participant).prompt("Hello.").await.unwrap();
    RememberingAssistantAgent::default()
        .continue_conversation(first.conversation_id.clone().unwrap(), Some(participant))
        .prompt("Tell me more.")
        .await
        .unwrap();

    let prompts = fake.prompts();
    let history = prompts[1].agent.conversation().unwrap().history();
    assert_eq!(history.len(), 2);
    assert!(matches!(&history[0], Message::User(m) if m.content == "Hello."));
    assert!(matches!(&history[1], Message::Assistant(m) if m.content == "First answer."));
}

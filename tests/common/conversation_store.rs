//! tests/Fixtures/FakeConversationStore.php

use laravel_ai_rs::Error;
use laravel_ai_rs::conversations::{ConversationStore, ParticipantKey};
use laravel_ai_rs::messages::{Message, UserMessage};
use laravel_ai_rs::prompt::AgentPrompt;
use laravel_ai_rs::responses::AgentResponse;
use laravel_ai_rs::responses::data::ToolResult;

/// tests/Fixtures/FakeConversationStore.php
pub struct FakeConversationStore;

#[async_trait::async_trait]
impl ConversationStore for FakeConversationStore {
    async fn latest_conversation_id(&self, _: &str, _: &ParticipantKey, _: &str) -> Result<Option<String>, Error> {
        Ok(None)
    }

    async fn store_conversation(&self, _: Option<&str>, _: Option<&ParticipantKey>, _: &str, id: Option<String>) -> Result<String, Error> {
        Ok(id.unwrap_or_else(|| "conversation-123".into()))
    }

    async fn store_user_message(&self, _: &str, _: Option<&str>, _: Option<&ParticipantKey>, _: &str, _: &UserMessage) -> Result<String, Error> {
        Ok("user-message-123".into())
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
        Ok(Some("assistant-message-123".into()))
    }

    async fn latest_conversation_messages(&self, _: &str, _: usize) -> Result<Vec<Message>, Error> {
        Ok(Vec::new())
    }

    async fn store_approval_results(&self, _: &str, _: &[ToolResult]) -> Result<(), Error> {
        Ok(())
    }
}

/// A stored conversation's participant type, participant id and title.
pub type StoredConversation = (Option<String>, Option<ParticipantKey>, String);

/// tests/Fixtures/ConversationStores/InMemoryConversationStore.php: conversations and messages
/// kept in memory, shared by clones.
#[derive(Clone, Default)]
pub struct InMemoryConversationStore {
    /// Conversation ids in creation order, with their participant and title.
    pub conversations: std::sync::Arc<std::sync::Mutex<indexmap::IndexMap<String, StoredConversation>>>,
    /// `{id, conversation_id, role, content}` rows.
    pub messages: std::sync::Arc<std::sync::Mutex<Vec<serde_json::Value>>>,
}

impl InMemoryConversationStore {
    pub fn conversations(&self) -> indexmap::IndexMap<String, StoredConversation> {
        self.conversations.lock().unwrap().clone()
    }

    pub fn messages(&self) -> Vec<serde_json::Value> {
        self.messages.lock().unwrap().clone()
    }

    fn push(&self, conversation_id: &str, role: &str, content: &str) -> String {
        let id = laravel_ai_rs::support::uuid();
        self.messages.lock().unwrap().push(serde_json::json!({"id": id, "conversation_id": conversation_id, "role": role, "content": content}));
        id
    }
}

#[async_trait::async_trait]
impl ConversationStore for InMemoryConversationStore {
    async fn latest_conversation_id(&self, participant_type: &str, participant_id: &ParticipantKey, _: &str) -> Result<Option<String>, Error> {
        Ok(self
            .conversations()
            .iter()
            .filter(|(_, (kind, id, _))| kind.as_deref() == Some(participant_type) && id.as_ref() == Some(participant_id))
            .map(|(id, _)| id.clone())
            .next_back())
    }

    async fn store_conversation(&self, participant_type: Option<&str>, participant_id: Option<&ParticipantKey>, title: &str, id: Option<String>) -> Result<String, Error> {
        let id = id.unwrap_or_else(laravel_ai_rs::support::uuid);
        self.conversations.lock().unwrap().insert(id.clone(), (participant_type.map(str::to_string), participant_id.cloned(), title.to_string()));
        Ok(id)
    }

    async fn store_user_message(&self, conversation_id: &str, _: Option<&str>, _: Option<&ParticipantKey>, _: &str, message: &UserMessage) -> Result<String, Error> {
        Ok(self.push(conversation_id, "user", &message.content))
    }

    async fn store_assistant_message(
        &self,
        conversation_id: &str,
        _: Option<&str>,
        _: Option<&ParticipantKey>,
        _: &AgentPrompt,
        response: &AgentResponse,
        _: Option<&Error>,
    ) -> Result<Option<String>, Error> {
        Ok(Some(self.push(conversation_id, "assistant", &response.text)))
    }

    async fn latest_conversation_messages(&self, conversation_id: &str, limit: usize) -> Result<Vec<Message>, Error> {
        Ok(self
            .messages()
            .iter()
            .filter(|m| m["conversation_id"] == conversation_id)
            .take(limit)
            .filter_map(|m| Message::new(m["role"].as_str().unwrap_or_default(), m["content"].as_str().unwrap_or_default()).ok())
            .collect())
    }

    async fn store_approval_results(&self, _: &str, _: &[ToolResult]) -> Result<(), Error> {
        Ok(())
    }
}

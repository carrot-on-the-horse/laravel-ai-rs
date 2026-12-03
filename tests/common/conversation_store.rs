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

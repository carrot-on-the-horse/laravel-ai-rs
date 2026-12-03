//! Ported from tests/Feature/ConversationRelationshipTest.php.
//!
//! There are no Eloquent models yet (`Conversation`, `ConversationMessage`, `HasConversations`),
//! so the two message tests read the conversation's messages through
//! `DatabaseConversationStore::paginate_conversation_messages`, whose `StoredMessage` flattens tool
//! calls and results the way the model's accessors do. The model's `toArray()` appending
//! `tool_calls` and `tool_results` has no counterpart and is left out.
//!
//! Skipped, as they need the Eloquent models:
//! - "model can retrieve conversations using relationship" (`HasConversations::conversations()`).
//! - "conversation can retrieve its participant using relationship" (the `participant` morph).
//! - "conversation and message keep their string keys when created" (`Conversation::create()`).
//! - "conversation model uses configured database connection" (`Conversation::find()`); the store
//!   on `ai.conversations.connection` is covered by tests/database_conversation_store.rs.

mod common;

use laravel::db::{self, values};
use laravel::testing::prelude::*;
use laravel_ai_rs::conversations::DatabaseConversationStore;
use serde_json::{Map, Value, json};

fn app() -> Application {
    common::create_with_database()
}

async fn insert_conversation(id: &str) {
    let now = laravel::now().timestamp();
    db::table("agent_conversations")
        .insert(values! {
            id: id.to_string(),
            participant_type: "ConversationRelationshipUser".to_string(),
            participant_id: 1,
            title: "Conversation".to_string(),
            created_at: now,
            updated_at: now,
        })
        .await
        .unwrap();
}

async fn insert_message(conversation_id: &str, role: &str, content: &str, steps: Value) {
    let now = laravel::now().timestamp();
    db::table("agent_conversation_messages")
        .insert(values! {
            id: "message-1".to_string(),
            conversation_id: conversation_id.to_string(),
            participant_type: "ConversationRelationshipUser".to_string(),
            participant_id: 1,
            agent: "Agent".to_string(),
            role: role.to_string(),
            content: content.to_string(),
            attachments: "[]".to_string(),
            steps: steps.to_string(),
            usage: "[]".to_string(),
            meta: "[]".to_string(),
            status: "completed".to_string(),
            created_at: now,
            updated_at: now,
        })
        .await
        .unwrap();
}

/// `$conversation->messages`.
async fn messages(conversation_id: &str) -> Vec<laravel_ai_rs::conversations::StoredMessage> {
    DatabaseConversationStore::new(None).paginate_conversation_messages(conversation_id, 15, None).await.unwrap().items
}

fn object(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap()
}

#[laravel::test(app = app)]
async fn conversation_can_retrieve_messages_using_relationship(_app: Application) {
    insert_conversation("conversation-1").await;
    insert_message("conversation-1", "user", "Hello", json!([])).await;

    let messages = messages("conversation-1").await;

    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].content, "Hello");
    assert!(messages[0].attachments.is_empty());
}

#[laravel::test(app = app)]
async fn message_tool_calls_and_results_flatten_across_steps_in_order_and_serialize_with_the_model(_app: Application) {
    insert_conversation("conversation-1").await;
    insert_message(
        "conversation-1",
        "assistant",
        "Done",
        json!([
            {"tool_calls": [{"id": "call-1", "name": "a", "arguments": [], "result": "x", "reasoning_encrypted_content": "gAAAAA"}], "replay_blocks": []},
            {"tool_calls": [{"id": "call-2", "name": "b", "arguments": [], "result": "y"}], "replay_blocks": []},
        ]),
    )
    .await;

    let message = messages("conversation-1").await.remove(0);

    let ids: Vec<Value> = message.tool_calls().into_iter().map(|call| call["id"].clone()).collect();
    assert_eq!(ids, [json!("call-1"), json!("call-2")]);
    assert_eq!(
        message.tool_results(),
        [
            object(json!({"id": "call-1", "name": "a", "arguments": [], "result": "x"})),
            object(json!({"id": "call-2", "name": "b", "arguments": [], "result": "y"})),
        ]
    );
}

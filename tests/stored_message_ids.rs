//! Ported from tests/Feature/StoredMessageIdsTest.php.
//!
//! PHP's anonymous participant object with an `id` is `Participant::new("stdClass", 1)`.

mod common;

use common::agents::RememberingAssistantAgent;
use laravel::db::{self, col};
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use laravel_ai_rs::conversations::{Participant, RemembersConversations};

fn app() -> Application {
    common::create_with_database()
}

fn participant() -> Participant {
    Participant::new("stdClass", 1)
}

/// `DB::table('agent_conversation_messages')->where('id', $id)->value('role')`.
async fn role_of(id: &str) -> Option<String> {
    #[derive(db::FromRow)]
    struct Row {
        role: String,
    }
    db::table("agent_conversation_messages")
        .select(["role"])
        .filter(col("id").eq(id.to_string()))
        .first::<Row>()
        .await
        .unwrap()
        .map(|row| row.role)
}

#[laravel::test(app = app)]
async fn a_remembered_turn_reports_the_rows_it_wrote(_app: Application) {
    RememberingAssistantAgent::fake(["Hello world"]);

    let response = RememberingAssistantAgent::default().for_user(participant()).prompt("Hi").await.unwrap();

    assert!(response.conversation_id.is_some());
    let user_message_id = response.user_message_id.clone().expect("a user message id");
    let assistant_message_id = response.assistant_message_id.clone().expect("an assistant message id");

    // The IDs name real rows, not just the stream's own identifiers...
    assert_eq!(role_of(&user_message_id).await.as_deref(), Some("user"));
    assert_eq!(role_of(&assistant_message_id).await.as_deref(), Some("assistant"));
}

#[laravel::test(app = app)]
async fn a_streamed_turn_reports_the_rows_it_wrote_once_it_has_been_consumed(_app: Application) {
    RememberingAssistantAgent::fake(["Hello world"]);

    let mut response = RememberingAssistantAgent::default().for_user(participant()).stream("Hi").await.unwrap();
    response.collect_events().await.unwrap();

    let assistant_message_id = response.assistant_message_id.clone().expect("an assistant message id");
    assert_eq!(role_of(&assistant_message_id).await.as_deref(), Some("assistant"));
}

#[laravel::test(app = app)]
async fn a_turn_that_stores_nothing_reports_no_ids(_app: Application) {
    RememberingAssistantAgent::fake(["Hello world"]);

    // No participant and no conversation, so nothing is remembered...
    let response = RememberingAssistantAgent::default().prompt("Hi").await.unwrap();

    assert!(response.conversation_id.is_none());
    assert!(response.user_message_id.is_none());
    assert!(response.assistant_message_id.is_none());
}

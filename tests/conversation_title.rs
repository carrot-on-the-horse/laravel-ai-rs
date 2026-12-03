//! Ported from tests/Feature/ConversationTitleTest.php.
//!
//! PHP's `app()->bind(ConversationTitleAgent::class, SupportTitleAgent::class)` is
//! `conversations::use_title_agent::<SupportTitleAgent>()`, and the static
//! `ConversationTitleAgent::assertPrompted()` on the fake the SDK set up itself reads that fake
//! through `ConversationTitleAgent::faked()`. `Conversation::find($id)->title` reads the row.

mod common;

use std::any::TypeId;

use common::agents::{RememberingAssistantAgent, SupportTitleAgent};
use laravel::db::{self, col};
use laravel::event;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::conversations::{ConversationTitleAgent, Participant, RemembersConversations, use_title_agent};
use laravel_ai_rs::events::AgentPrompted;
use serde_json::json;

fn configure(generate_title: bool) -> Application {
    common::configure_with_database()
        .with_config(move |config, _| {
            let ai = config.section_mut::<AiConfig>();
            ai.conversations.generate_title = generate_title;
            ai.provider_mut("groq").insert("key".into(), "test-key".into());
        })
        .create()
}

fn app() -> Application {
    configure(true)
}

fn app_without_titles() -> Application {
    configure(false)
}

fn user() -> Participant {
    Participant::new("stdClass", 1)
}

/// `fakeGroqResponse()`.
fn groq_response(text: &str) -> client::FakeResponse {
    client::response().json(json!({
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": "openai/gpt-oss-20b",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }))
}

/// `Conversation::find($id)->title`.
async fn title_of(conversation_id: &str) -> String {
    #[derive(db::FromRow)]
    struct Row {
        title: String,
    }
    db::table("agent_conversations")
        .select(["title"])
        .filter(col("id").eq(conversation_id.to_string()))
        .first::<Row>()
        .await
        .unwrap()
        .expect("a conversation")
        .title
}

/// `titleOfConversationStartedWith()`, on Groq unless the agent is faked.
async fn title_of_conversation_started_with(message: &str, provider: Option<&str>) -> String {
    let prompt = RememberingAssistantAgent::default().for_user(user()).prompt(message);
    let response = match provider {
        Some(provider) => prompt.provider(provider).await,
        None => prompt.await,
    }
    .unwrap();
    title_of(&response.conversation_id.unwrap()).await
}

#[laravel::test(app = app)]
async fn a_conversation_is_titled_by_the_title_agent_on_the_cheapest_model_of_its_provider(_app: Application) {
    let events = event::fake();
    let _http = client::fake()
        .prevent_stray_requests()
        .with("*", client::sequence().push(groq_response("Hello there.")).push(groq_response("Greeting Conversation")));

    let response = RememberingAssistantAgent::default().for_user(user()).prompt("Hello").provider("groq").await.unwrap();

    assert_eq!(title_of(response.conversation_id.as_deref().unwrap()).await, "Greeting Conversation");
    events.assert_dispatched_where::<AgentPrompted>(|e| {
        e.prompt.agent.agent_type_id() == TypeId::of::<ConversationTitleAgent>()
            && e.prompt.prompt == "Hello"
            && e.prompt.model == "openai/gpt-oss-20b"
            && e.prompt.parent_invocation_id.as_deref() == Some(response.invocation_id.as_str())
    });
}

#[laravel::test(app = app)]
async fn a_title_agent_bound_in_the_container_titles_the_conversation(_app: Application) {
    let events = event::fake();
    use_title_agent::<SupportTitleAgent>();
    let _http = client::fake()
        .prevent_stray_requests()
        .with("*", client::sequence().push(groq_response("Hello there.")).push(groq_response("Billing Refund Request")));

    assert_eq!(title_of_conversation_started_with("I want a refund", Some("groq")).await, "Billing Refund Request");
    events.assert_dispatched_where::<AgentPrompted>(|e| {
        e.prompt.agent.agent_type_id() == TypeId::of::<SupportTitleAgent>() && e.prompt.model == "llama-3.1-8b-instant"
    });
}

#[laravel::test(app = app)]
async fn a_failed_title_run_falls_back_to_the_message(_app: Application) {
    let _http = client::fake()
        .prevent_stray_requests()
        .with("*", client::sequence().push(groq_response("Hello there.")).push(client::response().status(500)));

    let message = "word ".repeat(30);

    // `Str::limit($message, 100, preserveWords: true)`...
    let expected = format!("{}...", ["word"; 19].join(" "));
    assert_eq!(title_of_conversation_started_with(&message, Some("groq")).await, expected);
}

#[laravel::test(app = app_without_titles)]
async fn disabled_title_generation_shortens_the_message_without_a_title_run(_app: Application) {
    let http = client::fake().prevent_stray_requests().with("*", client::sequence().push(groq_response("Hello there.")));

    assert_eq!(
        title_of_conversation_started_with(&"word ".repeat(20), Some("groq")).await,
        "word word word word word word word word word..."
    );
    http.assert_sent_count(1);
}

#[laravel::test(app = app)]
async fn a_faked_conversation_fakes_its_title_run_instead_of_spending_its_own_responses(_app: Application) {
    let _http = client::fake().prevent_stray_requests();
    RememberingAssistantAgent::fake(["First answer", "Second answer"]);

    let first = RememberingAssistantAgent::default().for_user(user()).prompt("Hello").await.unwrap();
    let second = RememberingAssistantAgent::default()
        .continue_conversation(first.conversation_id.clone().unwrap(), Some(user()))
        .prompt("Again")
        .await
        .unwrap();

    assert_eq!(second.text, "Second answer");
    assert_eq!(title_of(first.conversation_id.as_deref().unwrap()).await, "Fake response for prompt: Hello");
    ConversationTitleAgent::faked().expect("the title agent was faked").assert_prompted("Hello");
}

#[laravel::test(app = app)]
async fn a_faked_title_agent_titles_a_faked_conversation(_app: Application) {
    let _http = client::fake().prevent_stray_requests();
    RememberingAssistantAgent::fake(["First answer"]);
    ConversationTitleAgent::fake(["Greeting Conversation"]);

    let response = RememberingAssistantAgent::default().for_user(user()).prompt("Hello").await.unwrap();

    assert_eq!(response.text, "First answer");
    assert_eq!(title_of(response.conversation_id.as_deref().unwrap()).await, "Greeting Conversation");
}

#[laravel::test(app = app)]
async fn a_bound_title_agent_is_faked_under_its_own_class(_app: Application) {
    let _http = client::fake().prevent_stray_requests();
    use_title_agent::<SupportTitleAgent>();
    RememberingAssistantAgent::fake(["First answer"]);
    SupportTitleAgent::fake(["Billing Refund Request"]);

    assert_eq!(title_of_conversation_started_with("I want a refund", None).await, "Billing Refund Request");
}

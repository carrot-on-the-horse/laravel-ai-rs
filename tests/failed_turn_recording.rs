//! Ported from tests/Feature/FailedTurnRecordingTest.php.
//!
//! PHP's `RequestException` is `Error::Request`. A `ToolFailed` listener that rethrows is a
//! listener returning an error with the tool's message. The Pest dataset of "a replayed
//! interrupted call keeps the call id the Responses API pairs its output by" runs both providers
//! in the one Rust test.

mod common;

use common::agents::{RememberingAssistantAgent, RememberingFailingToolAgent, RememberingToolUsingAgent};
use common::anthropic::{content_block_delta, content_block_start, content_block_stop, message_delta, sse_response};
use laravel::db::{self, col};
use laravel::event::Event;
use laravel::foundation::ApplicationBuilder;
use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::conversations::{ConversationStore, DatabaseConversationStore, Participant, RemembersConversations};
use laravel_ai_rs::events::ToolFailed;
use laravel_ai_rs::messages::Message;
use laravel_ai_rs::{Error, Promptable};
use serde_json::{Value, json};

const MESSAGES: &str = "agent_conversation_messages";
const CONVERSATIONS: &str = "agent_conversations";

fn configure(generate_title: bool) -> ApplicationBuilder {
    common::configure_with_database().with_config(move |config, _| {
        let ai = config.section_mut::<AiConfig>();
        ai.conversations.generate_title = generate_title;
        ai.provider_mut("anthropic").insert("key".into(), "test-key".into());
        for name in ["openai", "xai"] {
            ai.provider_mut(name).insert("key".into(), "test-key".into());
        }
        for name in ["primary", "backup"] {
            let settings = ai.provider_mut(name);
            settings.insert("driver".into(), "groq".into());
            settings.insert("key".into(), "test-key".into());
        }
    })
}

fn app() -> Application {
    configure(false).create()
}

fn app_with_titles() -> Application {
    configure(true).create()
}

fn app_rethrowing_tool_failures() -> Application {
    configure(false)
        .with_events(|events, _| {
            events.listen(|event: Event<ToolFailed>| async move { Err::<(), _>(laravel::Error::msg(event.error.clone())) });
        })
        .create()
}

fn user() -> Participant {
    Participant::new("stdClass", 1)
}

fn anthropic_message(id: &str, content: Value, stop_reason: &str) -> FakeResponse {
    client::response().json(json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": content,
        "stop_reason": stop_reason,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }))
}

/// `anthropicToolTurn()`.
fn tool_turn(id: &str) -> FakeResponse {
    anthropic_message(&format!("msg_{id}"), json!([{"type": "tool_use", "id": id, "name": "FixedNumberGenerator", "input": {}}]), "tool_use")
}

/// `anthropicToolStream()`.
fn tool_stream(id: &str) -> FakeResponse {
    sse_response(&[
        json!({"type": "message_start", "message": {"id": "msg_1", "model": "claude-sonnet-4-6", "role": "assistant", "content": [], "usage": {"input_tokens": 10, "output_tokens": 0}}}),
        content_block_start(0, json!({"type": "tool_use", "id": id, "name": "FixedNumberGenerator", "input": {}})),
        content_block_delta(0, json!({"type": "input_json_delta", "partial_json": "{}"})),
        content_block_stop(0),
        message_delta("tool_use", 5, None),
    ])
}

fn server_error() -> FakeResponse {
    client::response().status(500)
}

/// A tool turn, then the server fails every retry.
fn dies_after(first: FakeResponse) -> client::Sequence {
    client::sequence().push(first).push(server_error()).push(server_error()).push(server_error())
}

#[derive(Debug, db::FromRow)]
struct Row {
    content: String,
    steps: String,
    meta: String,
    status: String,
}

impl Row {
    fn steps(&self) -> Vec<Value> {
        serde_json::from_str(&self.steps).unwrap()
    }

    fn calls(&self, step: usize) -> Vec<Value> {
        self.steps()[step]["tool_calls"].as_array().cloned().unwrap()
    }
}

/// `failedAssistantRow()`.
async fn failed_assistant_row() -> Row {
    db::table(MESSAGES)
        .select(["content", "steps", "meta", "status"])
        .filter(col("role").eq("assistant"))
        .first()
        .await
        .unwrap()
        .expect("an assistant row")
}

async fn count(table: &str) -> u64 {
    db::table(table).count().await.unwrap()
}

async fn conversation_column(column: &str) -> Option<String> {
    #[derive(db::FromRow)]
    struct Value {
        value: String,
    }
    db::table(CONVERSATIONS).select([format!("{column} as value")]).first::<Value>().await.unwrap().map(|row| row.value)
}

fn is_request_error(result: &Result<impl std::fmt::Debug, Error>) -> bool {
    matches!(result, Err(Error::Request(_)))
}

#[laravel::test(app = app)]
async fn a_turn_that_dies_after_a_tool_ran_keeps_the_step_and_its_result(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", dies_after(tool_turn("toolu_1")));

    let result = RememberingToolUsingAgent::default().for_user(user()).prompt("Go").provider("anthropic").await;
    assert!(is_request_error(&result), "{result:?}");

    let row = failed_assistant_row().await;
    let meta: Value = serde_json::from_str(&row.meta).unwrap();
    assert_eq!(row.status, "failed");
    assert!(meta["error"].as_str().is_some_and(|e| !e.is_empty()));
    assert_eq!(row.steps().len(), 1);
    let calls = row.calls(0);
    assert_eq!(calls.len(), 1);
    assert_eq!((calls[0]["id"].as_str(), calls[0]["result"].as_str()), (Some("toolu_1"), Some("72019")));
    assert_eq!(db::table(MESSAGES).filter(col("role").eq("user")).count().await.unwrap(), 1);
}

#[laravel::test(app = app)]
async fn a_failed_turn_replays_its_answered_call_and_flags_the_one_it_never_answered(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", dies_after(tool_turn("toolu_1")));

    let result = RememberingToolUsingAgent::default().for_user(user()).prompt("Go").provider("anthropic").await;
    assert!(is_request_error(&result), "{result:?}");

    let conversation_id = conversation_column("id").await.unwrap();
    let messages = DatabaseConversationStore::new(None).latest_conversation_messages(&conversation_id, 10).await.unwrap();

    let Some(Message::ToolResult(last)) = messages.last() else { panic!("the last message answers the call: {messages:?}") };
    assert_eq!(last.tool_results.len(), 1);
    assert_eq!((last.tool_results[0].id.as_str(), &last.tool_results[0].result), ("toolu_1", &json!("72019")));
    let Message::Assistant(assistant) = &messages[1] else { panic!("an assistant message") };
    assert_eq!(assistant.tool_calls.len(), 1);
    assert_eq!(assistant.tool_calls[0].id, "toolu_1");
}

#[laravel::test(app = app)]
async fn a_turn_that_dies_before_any_step_records_nothing(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", client::response().status(500).json(json!({"error": "boom"})));

    let result = RememberingAssistantAgent::default().for_user(user()).prompt("Go").provider("anthropic").await;
    assert!(is_request_error(&result), "{result:?}");

    assert_eq!(count(MESSAGES).await, 0);
    assert_eq!(count(CONVERSATIONS).await, 0);
}

#[laravel::test(app = app)]
async fn an_agent_with_nothing_to_remember_records_nothing_when_it_dies(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", dies_after(tool_turn("toolu_1")));

    let result = RememberingToolUsingAgent::default().prompt("Go").provider("anthropic").await;
    assert!(is_request_error(&result), "{result:?}");

    assert_eq!(count(MESSAGES).await, 0);
}

#[laravel::test(app = app)]
async fn an_attempt_that_fails_over_to_another_provider_leaves_no_failed_turn_behind(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::sequence().push(client::response().status(429)).push(client::response().json(json!({
            "id": "chat-1",
            "model": "llama",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Done."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }))),
    );

    RememberingAssistantAgent::default().for_user(user()).prompt("Go").provider(["primary", "backup"]).await.unwrap();

    #[derive(db::FromRow)]
    struct Status {
        status: String,
    }
    let statuses: Vec<String> = db::table(MESSAGES)
        .select(["status"])
        .filter(col("role").eq("assistant"))
        .get::<Status>()
        .await
        .unwrap()
        .into_iter()
        .map(|row| row.status)
        .collect();
    assert_eq!(statuses, ["completed"]);
}

#[laravel::test(app = app)]
async fn a_stream_that_dies_mid_flight_keeps_the_steps_it_completed(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", dies_after(tool_stream("toolu_1")));

    let mut stream = RememberingToolUsingAgent::default().for_user(user()).stream("Go").provider("anthropic").await.unwrap();
    let result = stream.collect_events().await;
    assert!(is_request_error(&result), "{result:?}");

    let row = failed_assistant_row().await;
    assert_eq!(row.status, "failed");
    assert_eq!(row.steps().len(), 1);
    let calls = row.calls(0);
    assert_eq!(calls.len(), 1);
    assert_eq!((calls[0]["id"].as_str(), calls[0]["result"].as_str()), (Some("toolu_1"), Some("72019")));
}

#[laravel::test(app = app)]
async fn a_stream_that_dies_records_the_conversation_the_client_was_already_handed(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", dies_after(tool_stream("toolu_1")));

    let mut stream = RememberingToolUsingAgent::default().for_user(user()).stream("Go").provider("anthropic").await.unwrap();
    let surfaced = stream.conversation_id.clone();
    let result = stream.collect_events().await;
    assert!(is_request_error(&result), "{result:?}");

    assert!(surfaced.is_some());
    assert_eq!(conversation_column("id").await, surfaced);
}

#[laravel::test(app = app)]
async fn a_turn_that_dies_keeps_the_text_it_had_already_produced(_app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        dies_after(anthropic_message(
            "msg_1",
            json!([
                {"type": "text", "text": "Let me generate that number."},
                {"type": "tool_use", "id": "toolu_1", "name": "FixedNumberGenerator", "input": {}},
            ]),
            "tool_use",
        )),
    );

    let result = RememberingToolUsingAgent::default().for_user(user()).prompt("Go").provider("anthropic").await;
    assert!(is_request_error(&result), "{result:?}");

    assert_eq!(failed_assistant_row().await.content, "Let me generate that number.");
}

#[laravel::test(app = app_rethrowing_tool_failures)]
async fn a_step_that_dies_on_its_second_call_keeps_the_result_of_the_first(_app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        anthropic_message(
            "msg_1",
            json!([
                {"type": "tool_use", "id": "toolu_1", "name": "SecretCodeGenerator", "input": {}},
                {"type": "tool_use", "id": "toolu_2", "name": "FixedNumberGenerator", "input": {}},
            ]),
            "tool_use",
        ),
    );

    let result = RememberingFailingToolAgent::default().for_user(user()).prompt("Go").provider("anthropic").await;
    let error = result.expect_err("the tool failure is rethrown");
    assert!(error.to_string().contains("Forced to throw exception."), "{error}");

    let calls = failed_assistant_row().await.calls(0);
    assert_eq!((calls[0]["id"].as_str(), calls[0]["result"].as_str()), (Some("toolu_1"), Some("ZEBRA-4417")));
    assert!(calls[1].get("result").is_none());

    let conversation_id = conversation_column("id").await.unwrap();
    let messages = DatabaseConversationStore::new(None).latest_conversation_messages(&conversation_id, 10).await.unwrap();
    let Some(Message::ToolResult(last)) = messages.last() else { panic!("the last message answers the calls: {messages:?}") };
    assert_eq!(
        last.tool_results.iter().map(|r| r.result.clone()).collect::<Vec<_>>(),
        [json!("ZEBRA-4417"), json!("This tool call was interrupted before a result was recorded, so it may or may not have run.")]
    );
}

#[laravel::test(app = app_with_titles)]
async fn a_conversation_opened_by_a_failed_turn_is_titled_the_way_a_completed_one_is(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", dies_after(tool_turn("toolu_1")));

    let prompt = "Generate a number for the quarterly report and then explain how you arrived at it in detail";
    let result = RememberingToolUsingAgent::default().for_user(user()).prompt(prompt).provider("anthropic").await;
    assert!(is_request_error(&result), "{result:?}");

    let title = conversation_column("title").await.unwrap();
    assert!(title.contains("arrived at it"), "{title}");
}

#[laravel::test(app = app_rethrowing_tool_failures)]
async fn a_replayed_interrupted_call_keeps_the_call_id_the_responses_api_pairs_its_output_by(_app: Application) {
    for provider in ["openai", "xai"] {
        let http = client::fake().with(
            "*",
            client::sequence()
                .push(client::response().json(json!({
                    "id": "resp_1",
                    "object": "response",
                    "status": "completed",
                    "output": [{
                        "type": "function_call",
                        "id": "fc_1",
                        "call_id": "call_1",
                        "name": "FixedNumberGenerator",
                        "arguments": "{}",
                        "status": "completed",
                    }],
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                })))
                .push(client::response().json(json!({
                    "id": "resp_2",
                    "object": "response",
                    "status": "completed",
                    "output": [{
                        "type": "message",
                        "id": "msg_2",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Done.", "annotations": []}],
                    }],
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                }))),
        );
        // Each provider gets a conversation of its own...
        let participant = Participant::new("stdClass", if provider == "openai" { 1 } else { 2 });

        let result = RememberingFailingToolAgent::default().for_user(participant.clone()).prompt("Go").provider(provider).await;
        let error = result.expect_err("the tool failure is rethrown");
        assert!(error.to_string().contains("Forced to throw exception."), "{provider}: {error}");

        RememberingFailingToolAgent::default()
            .continue_last_conversation(participant)
            .await
            .unwrap()
            .prompt("Again")
            .provider(provider)
            .await
            .unwrap();

        let input = http.sent()[1].data()["input"].as_array().cloned().unwrap();
        let call = input.iter().find(|item| item["type"] == "function_call").expect("a function_call");
        let output = input.iter().find(|item| item["type"] == "function_call_output").expect("a function_call_output");
        assert_eq!(call["call_id"], "call_1", "{provider}");
        assert_eq!(output["call_id"], "call_1", "{provider}");
    }
}

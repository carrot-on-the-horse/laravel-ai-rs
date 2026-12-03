//! Ported from tests/Feature/Storage/DatabaseConversationStoreTest.php.
//!
//! Differences from PHP:
//! - Rust pagination takes the cursor as an argument (`next_cursor` of the previous page)
//!   rather than reading it from the request, so "it reads the cursor from the given query
//!   parameter name" has nothing to port and is skipped; "it advances to the next cursor page"
//!   passes the cursor along instead of setting `?cursor=`.
//! - A user message without attachments is a `Message::User` with no attachments; Rust has no
//!   separate plain `Message` type.
//! - There are no Eloquent models yet, so the `ConversationMessage` assertion of "provider tool
//!   calls are stored per step and exposed on the stored message and model" is left out.
//! - There is no DeepSeek gateway yet, so the two "it records the reasoning a ... turn produced"
//!   tests run against Gemini's thought summaries instead.
//! - Each PHP dataset row (`prompted`, `streamed`) runs in the one Rust test, each in its own
//!   conversation.
//! - A streamed response is stored as the `AgentResponse` that `StreamedAgentResponse` builds
//!   from its events, which is what the stream's remembering stores.

mod common;

use std::sync::Arc;

use common::agents::{RememberingAssistantAgent, RememberingToolUsingAgent, ToolUsingAgent};
use common::assert::{JsonLen, assert_canonical_eq, assert_subset};
use common::gemini;
use laravel::db::{self, col, values};
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel::time::{Dates, ToSpan};
use laravel_ai_rs::approvals::{Decision, Decisions, PendingApproval};
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::conversations::{
    ConversationStore, DatabaseConversationStore, MessageStatus, Participant, ParticipantKey, RemembersConversations,
};
use laravel_ai_rs::files::{FileKind, FileSource, Image};
use laravel_ai_rs::manager::AiManager;
use laravel_ai_rs::messages::{Message, UserMessage};
use laravel_ai_rs::prompt::AgentPrompt;
use laravel_ai_rs::responses::data::{FinishReason, Meta, ProviderToolCall, Step, TextUsage, ToolCall, ToolResult, UrlCitation};
use laravel_ai_rs::responses::{AgentResponse, TextResponse};
use laravel_ai_rs::streaming::StreamedAgentResponse;
use laravel_ai_rs::streaming::events::{self as stream, StreamEvent};
use laravel_ai_rs::{Agent, Error, Promptable};
use serde_json::{Map, Value, json};

const CONVERSATIONS: &str = "agent_conversations";
const MESSAGES: &str = "agent_conversation_messages";
const GEMINI: &str = "generativelanguage.googleapis.com/*";

fn app() -> Application {
    common::create_with_database()
}

fn app_without_titles() -> Application {
    common::configure_with_database()
        .with_config(|config, _| config.section_mut::<AiConfig>().conversations.generate_title = false)
        .create()
}

fn app_with_custom_tables() -> Application {
    common::configure_with_database()
        .with_config(|config, _| {
            let conversations = &mut config.section_mut::<AiConfig>().conversations;
            conversations.conversations_table = "custom_conversations".into();
            conversations.messages_table = "custom_conversation_messages".into();
        })
        .create()
}

fn store() -> DatabaseConversationStore {
    DatabaseConversationStore::new(None)
}

fn user() -> ParticipantKey {
    ParticipantKey::Int(1)
}

/// `$store->storeConversation('user', 1, $title)`.
async fn conversation(store: &DatabaseConversationStore, title: &str) -> String {
    store.store_conversation(Some("user"), Some(&user()), title, None).await.unwrap()
}

fn tool_using_agent() -> String {
    ToolUsingAgent::default().stored_name()
}

fn args(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}

/// `new AgentPrompt(new ToolUsingAgent, $prompt, [], Double::for(TextProvider::class), 'test-model', approvalDecisions: ...)`.
fn prompt(text: &str, decisions: Option<Decisions>) -> AgentPrompt {
    AgentPrompt {
        agent: Arc::new(ToolUsingAgent::default()),
        prompt: text.into(),
        attachments: vec![],
        provider: AiManager::current().text_provider("openai").unwrap(),
        model: "test-model".into(),
        timeout: 60,
        invocation_id: "test".into(),
        parent_invocation_id: None,
        parent_tool_invocation_id: None,
        approval_decisions: decisions,
        messages: None,
        tools: None,
    }
}

fn approve(id: &str) -> Option<Decisions> {
    Some(Decisions::new([(id, Decision::approve())]).unwrap())
}

fn response(text: &str, usage: TextUsage, meta: Meta) -> AgentResponse {
    AgentResponse::new("invocation-id", TextResponse::new(text, usage, meta))
}

fn meta(provider: &str, model: Option<&str>) -> Meta {
    Meta { provider: Some(provider.into()), model: model.map(str::to_string), citations: vec![] }
}

/// `new Step($text, $toolCalls, $toolResults, $finishReason, new TextUsage, new Meta, '', $replayBlocks)`.
fn step(text: &str, tool_calls: Vec<ToolCall>, tool_results: Vec<ToolResult>, finish_reason: FinishReason, replay_blocks: Value) -> Step {
    Step {
        text: text.into(),
        tool_calls,
        tool_results,
        finish_reason,
        replay_blocks: replay_blocks.as_array().cloned().unwrap_or_default(),
        ..Default::default()
    }
}

fn call(id: &str, name: &str, arguments: Value) -> ToolCall {
    ToolCall::new(id, name, args(arguments))
}

fn result(id: &str, name: &str, arguments: Value, result: impl Into<Value>) -> ToolResult {
    ToolResult::new(id, name, args(arguments), result)
}

fn text_delta(id: &str, message_id: &str, delta: &str) -> StreamEvent {
    StreamEvent::TextDelta(stream::TextDelta {
        id: id.into(),
        invocation_id: None,
        message_id: message_id.into(),
        delta: delta.into(),
        timestamp: 0,
    })
}

fn stream_end(id: &str, usage: TextUsage, steps: Vec<Step>) -> StreamEvent {
    StreamEvent::StreamEnd(stream::StreamEnd { id: id.into(), invocation_id: None, reason: "stop".into(), usage, steps, timestamp: 0 })
}

fn approval_request(id: &str, pending: Vec<PendingApproval>, steps: Vec<Step>) -> StreamEvent {
    StreamEvent::ToolApprovalRequest(stream::ToolApprovalRequest {
        id: id.into(),
        invocation_id: None,
        pending_approvals: pending,
        steps,
        timestamp: 0,
    })
}

fn citation(url: &str, title: &str) -> StreamEvent {
    StreamEvent::Citation(stream::Citation {
        id: stream::event_id(),
        invocation_id: None,
        message_id: "message-1".into(),
        citation: UrlCitation::new(url, Some(title)),
        timestamp: 0,
    })
}

fn streamed(events: Vec<StreamEvent>, meta: Meta) -> AgentResponse {
    StreamedAgentResponse::new("invocation-id", events, meta).response
}

/// The columns of a stored message row, as PHP's `storedConversationMessageAttributes()` writes them.
#[derive(Clone)]
struct Attributes {
    id: String,
    conversation_id: String,
    participant_type: Option<String>,
    participant_id: Option<i64>,
    agent: String,
    role: String,
    content: String,
    attachments: String,
    steps: String,
    usage: String,
    meta: String,
    status: String,
}

/// `storedConversationMessageAttributes()`.
fn attributes(id: &str, conversation_id: &str, content: &str) -> Attributes {
    Attributes {
        id: id.into(),
        conversation_id: conversation_id.into(),
        participant_type: Some("user".into()),
        participant_id: Some(1),
        agent: tool_using_agent(),
        role: "user".into(),
        content: content.into(),
        attachments: "[]".into(),
        steps: "[]".into(),
        usage: "[]".into(),
        meta: "[]".into(),
        status: "completed".into(),
    }
}

async fn insert(row: Attributes) {
    let now = laravel::now().timestamp();
    db::table(MESSAGES)
        .insert(values! {
            id: row.id,
            conversation_id: row.conversation_id,
            participant_type: row.participant_type,
            participant_id: row.participant_id,
            agent: row.agent,
            role: row.role,
            content: row.content,
            attachments: row.attachments,
            steps: row.steps,
            usage: row.usage,
            meta: row.meta,
            status: row.status,
            created_at: now,
            updated_at: now,
        })
        .await
        .unwrap();
}

/// `insertStoredConversationMessages()`.
async fn insert_messages(conversation_id: &str, ids: &[&str]) {
    for id in ids {
        insert(attributes(id, conversation_id, &format!("Content for {id}"))).await;
    }
}

/// `assistantStep()`: the calls, each with the result, denied and failed keys of its result.
fn assistant_step(tool_calls: Value, tool_results: Value, replay_blocks: Value, content: &str) -> Value {
    let results = tool_results.as_array().cloned().unwrap_or_default();
    let calls: Vec<Value> = tool_calls
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .map(|mut call| {
            if let Some(result) = results.iter().find(|r| r["id"] == call["id"]) {
                for key in ["result", "denied", "failed"] {
                    if let Some(value) = result.get(key) {
                        call[key] = value.clone();
                    }
                }
            }
            call
        })
        .collect();
    json!({"content": content, "tool_calls": calls, "replay_blocks": replay_blocks})
}

fn calls_step(tool_calls: Value) -> Value {
    assistant_step(tool_calls, json!([]), json!([]), "")
}

fn answered_step(tool_calls: Value, tool_results: Value) -> Value {
    assistant_step(tool_calls, tool_results, json!([]), "")
}

/// `insertAssistantTurn()`: `pending` holds the reasons keyed by the calls still awaiting a
/// decision, or is `None` when the turn never paused.
async fn insert_assistant_turn(conversation_id: &str, id: &str, content: &str, mut steps: Vec<Value>, pending: Option<Value>, meta: Value) {
    if let Some(last) = steps.last_mut()
        && last["content"] == ""
    {
        last["content"] = content.into();
    }
    let reasons = pending.clone().and_then(|p| p.as_object().cloned()).unwrap_or_default();
    for step in &mut steps {
        for call in step["tool_calls"].as_array_mut().unwrap() {
            let id = call["id"].as_str().unwrap().to_string();
            if let Some(reason) = reasons.get(&id) {
                call["approval_reason"] = reason.clone();
            }
        }
    }
    insert(Attributes {
        role: "assistant".into(),
        steps: Value::Array(steps).to_string(),
        meta: meta.to_string(),
        status: if pending.is_none() { "completed" } else { "paused" }.into(),
        ..attributes(id, conversation_id, content)
    })
    .await;
}

/// `insertPausedConversationTurn()`.
async fn insert_paused_turn(conversation_id: &str, id: &str, tool_calls: Value, pending: Value) {
    insert_assistant_turn(conversation_id, id, "Waiting on you.", vec![calls_step(tool_calls)], Some(pending), json!([])).await;
}

#[derive(Debug, db::FromRow)]
struct Row {
    conversation_id: String,
    agent: String,
    role: String,
    content: String,
    attachments: String,
    steps: String,
    usage: String,
    meta: String,
    status: String,
}

const ROW_COLUMNS: [&str; 9] = ["conversation_id", "agent", "role", "content", "attachments", "steps", "usage", "meta", "status"];

async fn row(id: &str) -> Row {
    db::table(MESSAGES).select(ROW_COLUMNS).filter(col("id").eq(id.to_string())).first().await.unwrap().expect("a stored row")
}

/// `DB::table('agent_conversation_messages')->where('role', 'assistant')->first()`.
async fn assistant_row() -> Row {
    db::table(MESSAGES).select(ROW_COLUMNS).filter(col("role").eq("assistant")).first().await.unwrap().expect("an assistant row")
}

async fn assistant_rows_in(conversation_id: &str) -> Vec<Row> {
    db::table(MESSAGES)
        .select(ROW_COLUMNS)
        .filter(col("role").eq("assistant") & col("conversation_id").eq(conversation_id.to_string()))
        .get()
        .await
        .unwrap()
}

/// `->sole()` over the conversation's assistant rows.
async fn sole_assistant_row(conversation_id: &str) -> Row {
    let mut rows = assistant_rows_in(conversation_id).await;
    assert_eq!(rows.len(), 1, "expected one assistant row");
    rows.remove(0)
}

fn decoded(json: &str) -> Value {
    serde_json::from_str(json).unwrap()
}

fn ids(messages: &[laravel_ai_rs::conversations::StoredMessage]) -> Vec<&str> {
    messages.iter().map(|m| m.id.as_str()).collect()
}

fn assistant(message: &Message) -> &laravel_ai_rs::messages::AssistantMessage {
    match message {
        Message::Assistant(message) => message,
        other => panic!("expected an assistant message, got {other:?}"),
    }
}

fn tool_results(message: &Message) -> &[ToolResult] {
    match message {
        Message::ToolResult(message) => &message.tool_results,
        other => panic!("expected a tool result message, got {other:?}"),
    }
}

fn first_tool_result(messages: &[Message]) -> Option<ToolResult> {
    messages.iter().find_map(|m| match m {
        Message::ToolResult(m) => m.tool_results.first().cloned(),
        _ => None,
    })
}

fn call_ids(message: &Message) -> Vec<&str> {
    assistant(message).tool_calls.iter().map(|c| c.id.as_str()).collect()
}

#[laravel::test(app = app)]
async fn it_writes_conversations_to_the_default_tables(_app: Application) {
    let conversation_id = store().store_conversation(Some("user"), Some(&user()), "Hello", None).await.unwrap();

    assert!(db::table(CONVERSATIONS).filter(col("id").eq(conversation_id) & col("title").eq("Hello")).exists().await.unwrap());
}

#[laravel::test(app = app_with_custom_tables)]
async fn it_writes_to_overridden_table_names_from_config(_app: Application) {
    // The migrations create the configured tables; PHP creates them in the test, after migrating.
    db::transaction(async |tx| {
        if tx.schema().has_table("custom_conversations").await? {
            return Ok(());
        }
        tx.schema()
            .create("custom_conversations", |table| {
                table.string("id").length(36).primary();
                table.string("participant_type").nullable();
                table.string("participant_id").nullable();
                table.string("title");
                table.timestamps();
            })
            .await
    })
    .await
    .unwrap();

    let conversation_id = store().store_conversation(Some("user"), Some(&user()), "Hello", None).await.unwrap();

    assert!(db::table("custom_conversations").filter(col("id").eq(conversation_id.clone())).exists().await.unwrap());
    let default_table = db::connection("sqlite").unwrap().schema().has_table(CONVERSATIONS).await.unwrap();
    assert!(!default_table || !db::table(CONVERSATIONS).filter(col("id").eq(conversation_id)).exists().await.unwrap());
}

#[laravel::test(app = app)]
async fn it_routes_queries_through_the_configured_connection(_app: Application) {
    let path = format!("{}/target/test-database/secondary-{}.sqlite", env!("CARGO_MANIFEST_DIR"), laravel_ai_rs::support::uuid());
    db::manager().add_connection(
        "secondary",
        laravel::config::database::ConnectionConfig::new(format!("sqlite://{path}?mode=rwc")),
    );
    let secondary = db::connection("secondary").unwrap();
    secondary
        .schema()
        .create(CONVERSATIONS, |table| {
            table.string("id").length(36).primary();
            table.string("participant_type").nullable();
            table.string("participant_id").nullable();
            table.string("title");
            table.timestamps();
        })
        .await
        .unwrap();

    let conversation_id = DatabaseConversationStore::new(Some("secondary".into()))
        .store_conversation(Some("user"), Some(&user()), "Hello", None)
        .await
        .unwrap();

    let on_secondary = db::table(CONVERSATIONS).connection("secondary").filter(col("id").eq(conversation_id.clone())).exists().await.unwrap();
    let on_default = db::table(CONVERSATIONS).filter(col("id").eq(conversation_id)).exists().await.unwrap();
    db::manager().remove_connection("secondary");
    let _ = std::fs::remove_file(&path);
    assert!(on_secondary);
    assert!(!on_default);
}

#[laravel::test(app = app)]
async fn it_paginates_conversation_messages_newest_first_scoped_to_the_conversation(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Target transcript").await;
    let other_conversation_id = conversation(&store, "Other transcript").await;

    insert_messages(&conversation_id, &["message-001", "message-003", "message-005"]).await;
    insert_messages(&other_conversation_id, &["message-002", "message-004"]).await;

    let page = store.paginate_conversation_messages(&conversation_id, 10, None).await.unwrap();

    assert_eq!(ids(&page.items), ["message-005", "message-003", "message-001"]);
    assert_eq!(page.next_cursor, None);
}

#[laravel::test(app = app)]
async fn it_verifies_which_participant_a_conversation_was_stored_for(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Mine").await;

    assert!(store.conversation_belongs_to(&conversation_id, Some("user"), Some(&1.into())).await.unwrap());
    assert!(!store.conversation_belongs_to(&conversation_id, Some("user"), Some(&2.into())).await.unwrap());
    assert!(!store.conversation_belongs_to(&conversation_id, Some("team"), Some(&1.into())).await.unwrap());
}

#[laravel::test(app = app)]
async fn it_compares_a_participant_key_stored_as_a_string_against_an_integer(_app: Application) {
    let store = store();

    // The key comes from another table, so the column it was written to and the value a caller holds need not agree on type...
    let stored_as_string = store.store_conversation(Some("user"), Some(&"7".into()), "Mine", None).await.unwrap();
    let stored_as_int = store.store_conversation(Some("user"), Some(&7.into()), "Mine", None).await.unwrap();

    assert!(store.conversation_belongs_to(&stored_as_string, Some("user"), Some(&7.into())).await.unwrap());
    assert!(store.conversation_belongs_to(&stored_as_int, Some("user"), Some(&"7".into())).await.unwrap());
}

#[laravel::test(app = app)]
async fn it_refuses_a_half_matching_participant(_app: Application) {
    let store = store();
    let ownerless = store.store_conversation(None, None, "Ownerless", None).await.unwrap();
    let owned = conversation(&store, "Owned").await;

    assert!(!store.conversation_belongs_to(&ownerless, Some("user"), None).await.unwrap());
    assert!(!store.conversation_belongs_to(&ownerless, None, Some(&1.into())).await.unwrap());
    assert!(!store.conversation_belongs_to(&owned, Some("user"), None).await.unwrap());
    assert!(!store.conversation_belongs_to(&owned, None, Some(&1.into())).await.unwrap());
}

#[laravel::test(app = app)]
async fn it_refuses_a_conversation_that_does_not_exist(_app: Application) {
    assert!(!store().conversation_belongs_to("missing-conversation", Some("user"), Some(&1.into())).await.unwrap());
}

#[laravel::test(app = app)]
async fn it_matches_an_ownerless_conversation_only_to_a_null_participant(_app: Application) {
    let store = store();
    let ownerless = store.store_conversation(None, None, "Ownerless", None).await.unwrap();

    assert!(store.conversation_belongs_to(&ownerless, None, None).await.unwrap());
    assert!(!store.conversation_belongs_to(&ownerless, Some("user"), Some(&1.into())).await.unwrap());
}

#[laravel::test(app = app)]
async fn it_decodes_the_stored_json_columns(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Transcript").await;

    insert(Attributes {
        role: "assistant".into(),
        meta: json!({"provider": "openai", "citations": [{"url": "https://laravel.com"}]}).to_string(),
        steps: json!([calls_step(json!([{"id": "call-1", "name": "save_note", "arguments": {"a": 1}}]))]).to_string(),
        usage: json!({"input_tokens": 12}).to_string(),
        ..attributes("message-001", &conversation_id, "Saved the note.")
    })
    .await;

    let message = store.paginate_conversation_messages(&conversation_id, 1, None).await.unwrap().items.remove(0);

    assert_eq!(message.meta["provider"], "openai");
    assert_eq!(message.meta["citations"][0]["url"], "https://laravel.com");
    assert_eq!(message.tool_calls()[0]["name"], "save_note");
    assert_eq!(message.usage["input_tokens"], 12);
    assert!(message.tool_results().is_empty());
    assert_eq!(message.status, MessageStatus::Completed);
    assert!(message.created_at.is_some());
}

#[laravel::test(app = app)]
async fn a_stored_tool_result_is_narrowed_to_its_own_keys_so_provider_replay_state_stays_out_of_a_rendered_transcript(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Transcript").await;

    insert(Attributes {
        role: "assistant".into(),
        steps: json!([answered_step(
            json!([{"id": "call-1", "name": "save_note", "arguments": {"a": 1}, "reasoning_id": "rs_1", "reasoning_encrypted_content": "gAAAAA"}]),
            json!([{"id": "call-1", "result": "Saved"}]),
        )])
        .to_string(),
        ..attributes("message-001", &conversation_id, "Saved the note.")
    })
    .await;

    let message = store.paginate_conversation_messages(&conversation_id, 1, None).await.unwrap().items.remove(0);

    assert_eq!(
        message.tool_results().into_iter().map(Value::Object).collect::<Vec<_>>(),
        [json!({"id": "call-1", "name": "save_note", "arguments": {"a": 1}, "result": "Saved"})]
    );
    assert!(message.tool_calls()[0].contains_key("reasoning_encrypted_content"));
}

#[laravel::test(app = app)]
async fn it_advances_to_the_next_cursor_page(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Transcript").await;

    insert_messages(&conversation_id, &["message-001", "message-002", "message-003", "message-004", "message-005"]).await;

    let first_page = store.paginate_conversation_messages(&conversation_id, 2, None).await.unwrap();
    let second_page = store.paginate_conversation_messages(&conversation_id, 2, first_page.next_cursor.as_deref()).await.unwrap();

    assert_eq!(ids(&first_page.items), ["message-005", "message-004"]);
    assert_eq!(ids(&second_page.items), ["message-003", "message-002"]);
}

#[laravel::test(app = app)]
async fn it_accepts_a_cursor_passed_directly_without_a_request(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Transcript").await;

    insert_messages(&conversation_id, &["message-001", "message-002", "message-003", "message-004", "message-005"]).await;

    let first_page = store.paginate_conversation_messages(&conversation_id, 2, None).await.unwrap();
    let second_page = store.paginate_conversation_messages(&conversation_id, 2, first_page.next_cursor.as_deref()).await.unwrap();
    let last_page = store.paginate_conversation_messages(&conversation_id, 2, second_page.next_cursor.as_deref()).await.unwrap();

    assert_eq!(ids(&second_page.items), ["message-003", "message-002"]);
    assert_eq!(ids(&last_page.items), ["message-001"]);
    assert_eq!(last_page.next_cursor, None);
}

#[laravel::test(app = app)]
async fn it_reports_the_tool_calls_a_paused_turn_is_waiting_on(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Paused").await;

    insert_paused_turn(
        &conversation_id,
        "message-001",
        json!([
            {"id": "call-1", "name": "DeleteFile", "arguments": {"path": "a.txt"}},
            {"id": "call-2", "name": "SendEmail", "arguments": {"to": "a@b.test"}},
        ]),
        json!({"call-1": "Deletes a file.", "call-2": null}),
    )
    .await;

    let pending = store.pending_approvals_for(&conversation_id).await.unwrap();

    assert_eq!(pending.len(), 2);
    assert_eq!(pending[0].id, "call-1");
    assert_eq!(pending[0].tool, "DeleteFile");
    assert_eq!(pending[0].arguments, args(json!({"path": "a.txt"})));
    assert_eq!(pending[0].reason.as_deref(), Some("Deletes a file."));
    assert_eq!(pending[1].reason, None);
}

#[laravel::test(app = app)]
async fn it_drops_a_call_that_already_has_a_result(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Resumed").await;

    let calls = json!([
        {"id": "call-1", "name": "DeleteFile", "arguments": []},
        {"id": "call-2", "name": "SendEmail", "arguments": []},
    ]);

    insert_assistant_turn(
        &conversation_id,
        "message-001",
        "Waiting on you.",
        vec![answered_step(calls, json!([{"id": "call-1", "name": "DeleteFile", "result": "Deleted."}]))],
        Some(json!({"call-1": null, "call-2": null})),
        json!([]),
    )
    .await;

    let pending = store.pending_approvals_for(&conversation_id).await.unwrap();
    assert_eq!(pending.iter().map(|p| p.id.as_str()).collect::<Vec<_>>(), ["call-2"]);
}

#[laravel::test(app = app)]
async fn it_reports_nothing_when_the_newest_turn_is_not_paused(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Answered").await;

    insert_messages(&conversation_id, &["message-001"]).await;

    assert!(store.pending_approvals_for(&conversation_id).await.unwrap().is_empty());
    assert!(store.pending_approvals_for("missing-conversation").await.unwrap().is_empty());
}

/// `storeTestGeminiInteraction()`.
fn gemini_interaction(steps: Value) -> client::FakeResponse {
    client::response().json(json!({
        "id": "int_store",
        "model": "gemini-3.5-flash",
        "status": "completed",
        "steps": steps,
        "usage": {"total_input_tokens": 10, "total_output_tokens": 5, "total_tokens": 15},
    }))
}

#[laravel::test(app = app)]
async fn it_stores_one_step_per_model_round_trip_from_a_remembered_agent_prompt(_app: Application) {
    let _http = client::fake().with(
        GEMINI,
        client::sequence()
            .push(gemini_interaction(json!([{"type": "function_call", "id": "call_123", "name": "FixedNumberGenerator", "arguments": {}}])))
            .push(gemini_interaction(json!([{"type": "model_output", "content": [{"type": "text", "text": "The number is 72019"}]}]))),
    );

    let user = Participant::new("stdClass", 1);
    let conversation_id = conversation(&store(), "Tool conversation").await;

    RememberingToolUsingAgent::default()
        .continue_conversation(conversation_id, Some(user))
        .prompt("Generate a random number")
        .provider("gemini")
        .await
        .unwrap();

    let record = assistant_row().await;
    let user_steps: Option<String> = db::table(MESSAGES).filter(col("role").eq("user")).value("steps").await.unwrap();
    assert_eq!(user_steps.as_deref(), Some("[]"));
    assert_eq!(record.content, "The number is 72019");
    let steps = decoded(&record.steps);
    assert_eq!(steps.len(), 2);
    assert_subset(&steps[0], json!({"replay_blocks": []}));
    assert_eq!(steps[0]["tool_calls"].len(), 1);
    assert_subset(&steps[0]["tool_calls"][0], json!({"id": "call_123", "name": "FixedNumberGenerator", "result": "72019"}));
    assert_subset(&steps[1], json!({"tool_calls": [], "replay_blocks": []}));
}

#[laravel::test(app = app)]
async fn it_preserves_the_gemini_thought_signature_across_a_persisted_tool_conversation(_app: Application) {
    let http = client::fake().with(
        GEMINI,
        client::sequence()
            .push(gemini_interaction(json!([
                {"type": "thought", "summary": [{"type": "text", "text": "Thinking."}], "signature": "sig_persist_777"},
                {"type": "model_output", "content": [{"type": "text", "text": "Let me generate one."}]},
                {"type": "function_call", "id": "call_123", "name": "FixedNumberGenerator", "arguments": {}},
            ])))
            .push(gemini_interaction(json!([{"type": "model_output", "content": [{"type": "text", "text": "The number is 72019"}]}])))
            .push(gemini_interaction(json!([{"type": "model_output", "content": [{"type": "text", "text": "The second number is 99"}]}]))),
    );

    let user = Participant::new("stdClass", 1);
    let conversation_id = conversation(&store(), "Tool conversation").await;

    RememberingToolUsingAgent::default()
        .continue_conversation(conversation_id.clone(), Some(user.clone()))
        .prompt("Generate a random number")
        .provider("gemini")
        .await
        .unwrap();

    let record = assistant_row().await;
    assert_eq!(decoded(&record.steps)[0]["tool_calls"][0]["thought_signature"], "sig_persist_777");

    RememberingToolUsingAgent::default()
        .continue_conversation(conversation_id, Some(user))
        .prompt("Generate another")
        .provider("gemini")
        .await
        .unwrap();

    let sent = http.sent();
    let input = gemini::body(sent.last().unwrap())["input"].as_array().cloned().unwrap();
    let types: Vec<&str> = input.iter().map(|step| step["type"].as_str().unwrap()).collect();
    assert_eq!(types, ["user_input", "thought", "model_output", "function_call", "function_result", "model_output", "user_input"]);
    assert_eq!(input[1], json!({"type": "thought", "signature": "sig_persist_777"}));
}

#[laravel::test(app = app)]
async fn it_stores_a_response_built_without_steps_as_a_single_step_of_lists(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    let mut response = response("The order has shipped.", TextUsage::default(), Meta::default());
    response.response = response.response.clone().with_tool_calls_and_results(
        vec![call("call-1", "lookup_order", json!({"id": 1})), call("call-2", "lookup_carrier", json!({"id": 1}))],
        vec![
            result("call-1", "lookup_order", json!({"id": 1}), json!({"status": "shipped"})),
            result("call-2", "lookup_carrier", json!({"id": 1}), json!({"carrier": "UPS"})),
        ],
    );

    store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("Check my order status.", None), &response, None).await.unwrap();

    let steps = decoded(&assistant_row().await.steps);
    assert_eq!(steps.len(), 1);
    let calls = steps[0]["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0]["id"], "call-1");
    assert_eq!(calls[0]["result"], json!({"status": "shipped"}));
    assert_eq!(calls[1]["id"], "call-2");
    assert_eq!(calls[1]["result"], json!({"carrier": "UPS"}));
}

#[laravel::test(app = app)]
async fn it_scopes_the_latest_conversation_lookup_to_conversations_the_agent_has_participated_in(_app: Application) {
    let store = store();

    let first = conversation(&store, "First").await;
    let second = conversation(&store, "Second").await;

    let tool_using = tool_using_agent();
    let remembering = RememberingToolUsingAgent::default().stored_name();
    let insert_message = async |id: &str, conversation_id: &str, agent: &str| {
        insert(Attributes { agent: agent.into(), ..attributes(id, conversation_id, "Hello") }).await;
    };

    insert_message("message-1", &first, &tool_using).await;
    insert_message("message-2", &second, &remembering).await;

    assert_eq!(store.latest_conversation_id("user", &user(), &tool_using).await.unwrap(), Some(first));
    assert_eq!(store.latest_conversation_id("user", &user(), &remembering).await.unwrap(), Some(second.clone()));
    assert_eq!(store.latest_conversation_id("user", &user(), "App\\Agents\\Unknown").await.unwrap(), None);

    insert_message("message-3", &second, &tool_using).await;

    assert_eq!(store.latest_conversation_id("user", &user(), &tool_using).await.unwrap(), Some(second));
}

#[laravel::test(app = app)]
async fn it_round_trips_tool_result_failure_status_through_storage(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    let mut failed = result("call-1", "query-resources", json!({}), "Tool not found");
    failed.failed = true;
    let mut response = response("", TextUsage::default(), Meta::default());
    response.response = response.response.clone().with_tool_calls_and_results(vec![call("call-1", "query-resources", json!({}))], vec![failed]);

    store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("Where is Berlin?", None), &response, None).await.unwrap();

    let result = first_tool_result(&store.latest_conversation_messages(&conversation_id, 10).await.unwrap()).expect("a tool result");
    assert!(!result.successful());
    assert_eq!(result.error(), Some("Tool not found"));
}

#[laravel::test(app = app)]
async fn it_stores_a_tool_result_id_on_the_call_that_made_it(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    let arguments = json!({"path": "a.txt", "contents": "alpha"});
    let response = AgentResponse::new(
        "invocation-1",
        TextResponse::new("Wrote it.", TextUsage::default(), Meta::new("openai", "gpt-5")).with_steps(vec![Step {
            meta: Meta::new("openai", "gpt-5"),
            ..step(
                "Wrote it.",
                vec![call("call-1", "WriteFile", arguments.clone()).with_result_id("result-1")],
                vec![result("call-1", "WriteFile", arguments.clone(), "Wrote 5 bytes.").with_result_id("result-1")],
                FinishReason::Stop,
                json!([]),
            )
        }]),
    );

    store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("Write the file", None), &response, None).await.unwrap();

    let stored = decoded(&assistant_row().await.steps);
    assert_eq!(stored[0]["tool_calls"].len(), 1);
    assert_subset(
        &stored[0]["tool_calls"][0],
        json!({"id": "call-1", "name": "WriteFile", "arguments": arguments, "result": "Wrote 5 bytes.", "result_id": "result-1"}),
    );

    let result = first_tool_result(&store.latest_conversation_messages(&conversation_id, 10).await.unwrap()).expect("a tool result");
    assert_eq!(result.arguments, args(arguments));
    assert_eq!(result.result, "Wrote 5 bytes.");
    assert_eq!(result.result_id.as_deref(), Some("result-1"));
}

#[laravel::test(app = app)]
async fn it_treats_tool_results_stored_before_the_failed_flag_as_successful(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    insert_assistant_turn(
        &conversation_id,
        "message-1",
        "",
        vec![answered_step(
            json!([{"id": "call-1", "name": "query-resources", "arguments": []}]),
            json!([{"id": "call-1", "name": "query-resources", "arguments": [], "result": "Berlin", "result_id": null}]),
        )],
        None,
        json!([]),
    )
    .await;

    let messages = store.latest_conversation_messages(&conversation_id, 10).await.unwrap();
    let result = first_tool_result(&messages).expect("a tool result");
    assert!(result.successful());
    assert_eq!(result.error(), None);
    // PHP stores empty arguments as `[]`; the call still replays ahead of its result...
    assert_eq!(call_ids(&messages[0]), ["call-1"]);
}

#[laravel::test(app = app)]
async fn a_bare_rejection_resume_does_not_persist_a_blank_assistant_row(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Approval conversation").await;

    insert_assistant_turn(
        &conversation_id,
        "paused-1",
        "",
        vec![answered_step(
            json!([{"id": "call-1", "name": "DeleteFile", "arguments": []}]),
            json!([{"id": "call-1", "name": "DeleteFile", "arguments": [], "result": "The user rejected this tool call.", "result_id": null}]),
        )],
        Some(json!({})),
        json!([]),
    )
    .await;

    let decisions = Decisions::new([("call-1", Decision::reject(None))]).unwrap();
    let mut response = response("", TextUsage::default(), Meta::default());
    response.response.tool_results = vec![result("call-1", "DeleteFile", json!({}), "The user rejected this tool call.")];

    let message_id =
        store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("", Some(decisions)), &response, None).await.unwrap();

    assert_eq!(message_id.as_deref(), Some("paused-1"));
    assert_eq!(db::table(MESSAGES).filter(col("role").eq("assistant")).count().await.unwrap(), 1);
}

#[laravel::test(app = app)]
async fn a_resume_folds_its_steps_text_and_usage_into_the_paused_row(_app: Application) {
    for streamed_response in [false, true] {
        let store = store();
        let conversation_id = conversation(&store, "Approval conversation").await;
        let paused_id = format!("paused-{streamed_response}");

        insert_assistant_turn(
            &conversation_id,
            &paused_id,
            "Let me check.",
            vec![answered_step(
                json!([{"id": "call-1", "name": "DeleteFile", "arguments": []}]),
                json!([{"id": "call-1", "name": "DeleteFile", "arguments": [], "result": "Deleted", "result_id": null}]),
            )],
            Some(json!({})),
            json!([]),
        )
        .await;
        db::table(MESSAGES)
            .filter(col("id").eq(paused_id.clone()))
            .update(values! { usage: json!({"input_tokens": 10, "output_tokens": 5}).to_string() })
            .await
            .unwrap();

        let done = Step { usage: TextUsage::new(20, 7), ..step("Done.", vec![], vec![], FinishReason::Stop, json!([])) };
        let response = if streamed_response {
            streamed(
                vec![text_delta("event-1", "message-1", "Done."), stream_end("event-2", TextUsage::new(20, 7), vec![done])],
                Meta::new("openai", "gpt-5"),
            )
        } else {
            let mut response = response("Done.", TextUsage::new(20, 7), Meta::new("openai", "gpt-5"));
            response.response.steps = vec![done];
            response
        };

        let message_id = store
            .store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("", approve("call-1")), &response, None)
            .await
            .unwrap();

        let row = sole_assistant_row(&conversation_id).await;
        assert_eq!(message_id, Some(paused_id));
        assert_eq!(row.content, "Let me check.\n\nDone.");
        let steps = decoded(&row.steps);
        assert_eq!(steps.len(), 2);
        assert_eq!(steps[1]["content"], "Done.");
        assert_subset(&decoded(&row.usage), json!({"input_tokens": 30, "output_tokens": 12}));
        assert_subset(&decoded(&row.meta), json!({"provider": "openai", "model": "gpt-5"}));
    }
}

#[laravel::test(app = app)]
async fn a_prompted_turn_stores_the_text_of_every_step_when_its_final_step_is_empty(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    let mut response = response("", TextUsage::default(), Meta::new("openai", "gpt-5"));
    response.response.steps = vec![
        step(
            "Here is the answer.",
            vec![call("call-1", "LogAnswer", json!({}))],
            vec![result("call-1", "LogAnswer", json!({}), "Logged")],
            FinishReason::ToolCalls,
            json!([]),
        ),
        step("", vec![], vec![], FinishReason::Stop, json!([])),
    ];

    store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("Answer", None), &response, None).await.unwrap();

    assert_eq!(assistant_row().await.content, "Here is the answer.");
}

#[laravel::test(app = app)]
async fn a_turn_joins_continuation_steps_without_a_paragraph_break(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    let mut response = response("It is 12°C.", TextUsage::default(), Meta::new("anthropic", "claude"));
    response.response.steps = vec![
        step("Laravel 13 is current, which", vec![], vec![], FinishReason::Continue, json!([])),
        step(
            " shipped in March.",
            vec![call("call-1", "GetWeather", json!({}))],
            vec![result("call-1", "GetWeather", json!({}), "12°C")],
            FinishReason::ToolCalls,
            json!([]),
        ),
        step("It is 12°C.", vec![], vec![], FinishReason::Stop, json!([])),
    ];

    store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("Weather?", None), &response, None).await.unwrap();

    assert_eq!(assistant_row().await.content, "Laravel 13 is current, which shipped in March.\n\nIt is 12°C.");
}

#[laravel::test(app = app)]
async fn a_resume_joins_its_continuation_steps_without_a_paragraph_break(_app: Application) {
    for streamed_response in [false, true] {
        let store = store();
        let conversation_id = conversation(&store, "Approval conversation").await;

        insert_assistant_turn(
            &conversation_id,
            &format!("paused-{streamed_response}"),
            "Let me check.",
            vec![answered_step(
                json!([{"id": "call-1", "name": "DeleteFile", "arguments": []}]),
                json!([{"id": "call-1", "name": "DeleteFile", "arguments": [], "result": "Deleted", "result_id": null}]),
            )],
            Some(json!({})),
            json!([]),
        )
        .await;

        let steps = vec![
            step("Revenue grew", vec![], vec![], FinishReason::Continue, json!([])),
            step(" 4%.", vec![], vec![], FinishReason::Stop, json!([])),
        ];
        let response = if streamed_response {
            streamed(
                vec![
                    text_delta("event-1", "message-1", "Revenue grew"),
                    text_delta("event-2", "message-1", " 4%."),
                    stream_end("event-3", TextUsage::default(), steps),
                ],
                Meta::new("anthropic", "claude"),
            )
        } else {
            let mut response = response(" 4%.", TextUsage::default(), Meta::new("anthropic", "claude"));
            response.response.steps = steps;
            response
        };

        store
            .store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("", approve("call-1")), &response, None)
            .await
            .unwrap();

        assert_eq!(sole_assistant_row(&conversation_id).await.content, "Let me check.\n\nRevenue grew 4%.");
    }
}

#[laravel::test(app = app)]
async fn a_structured_turn_stores_its_structured_text_rather_than_the_text_of_every_step(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Structured conversation").await;

    let response = AgentResponse::new(
        "invocation-id",
        TextResponse::structured(json!({"answer": 42}), r#"{"answer":42}"#, TextUsage::default(), Meta::new("openai", "gpt-5")).with_steps(vec![
            step(
                "Let me check.",
                vec![call("call-1", "Lookup", json!({}))],
                vec![result("call-1", "Lookup", json!({}), "42")],
                FinishReason::ToolCalls,
                json!([]),
            ),
            step(r#"{"answer":42}"#, vec![], vec![], FinishReason::Stop, json!([])),
        ]),
    );

    store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("Answer", None), &response, None).await.unwrap();

    assert_eq!(assistant_row().await.content, r#"{"answer":42}"#);
}

#[laravel::test(app = app)]
async fn a_streamed_turn_that_pauses_twice_keeps_the_text_of_every_step(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Approval conversation").await;

    insert_assistant_turn(
        &conversation_id,
        "paused-1",
        "Let me check.",
        vec![calls_step(json!([{"id": "call-1", "name": "DeleteFile", "arguments": []}]))],
        Some(json!({"call-1": "Deletes a file"})),
        json!([]),
    )
    .await;

    let first = streamed(
        vec![
            text_delta("event-1", "message-1", "Deleting."),
            approval_request(
                "event-2",
                vec![PendingApproval::new("call-2", "DeleteFile", Map::new(), Some("Deletes a file"))],
                vec![step("Deleting.", vec![call("call-2", "DeleteFile", json!({}))], vec![], FinishReason::ToolCalls, json!([]))],
            ),
        ],
        Meta::new("openai", "gpt-5"),
    );
    store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("", approve("call-1")), &first, None).await.unwrap();

    let second = streamed(
        vec![
            text_delta("event-3", "message-2", "Done."),
            stream_end("event-4", TextUsage::default(), vec![step("Done.", vec![], vec![], FinishReason::Stop, json!([]))]),
        ],
        Meta::new("openai", "gpt-5"),
    );
    store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("", approve("call-2")), &second, None).await.unwrap();

    let row = sole_assistant_row(&conversation_id).await;
    assert_eq!(row.content, "Let me check.\n\nDeleting.\n\nDone.");
    assert_eq!(row.status, "completed");
}

#[laravel::test(app = app)]
async fn a_resume_keeps_the_citations_the_paused_half_of_the_turn_collected(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Approval conversation").await;

    insert_assistant_turn(
        &conversation_id,
        "paused-1",
        "",
        vec![calls_step(json!([{"id": "call-1", "name": "DeleteFile", "arguments": []}]))],
        Some(json!({"call-1": "Deletes a file"})),
        json!({"provider": "anthropic", "model": "claude-sonnet-4-5", "citations": [UrlCitation::new("https://laravel.com/docs/ai", None)]}),
    )
    .await;

    let meta = Meta { citations: vec![UrlCitation::new("https://laravel.com/docs/mcp", None)], ..Meta::new("anthropic", "claude-sonnet-4-6") };
    let response = AgentResponse::new(
        "invocation-id",
        TextResponse::new("Deleted.", TextUsage::default(), meta.clone())
            .with_steps(vec![Step { meta, ..step("Deleted.", vec![], vec![], FinishReason::Stop, json!([])) }]),
    );

    store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("", approve("call-1")), &response, None).await.unwrap();

    let meta = decoded(&row("paused-1").await.meta);
    assert_eq!(meta["model"], "claude-sonnet-4-6");
    assert_eq!(meta["citations"].len(), 2);
    assert_eq!(meta["citations"][0]["url"], "https://laravel.com/docs/ai");
    assert_eq!(meta["citations"][1]["url"], "https://laravel.com/docs/mcp");
}

#[laravel::test(app = app)]
async fn a_fold_that_recorded_no_result_does_not_leave_the_row_reporting_a_pending_approval(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Approval conversation").await;

    insert_assistant_turn(
        &conversation_id,
        "paused-1",
        "Waiting.",
        vec![calls_step(json!([{"id": "call-1", "name": "DeleteFile", "arguments": []}]))],
        Some(json!({"call-1": "Deletes a file"})),
        json!([]),
    )
    .await;

    let response = AgentResponse::new(
        "invocation-id",
        TextResponse::new("Done.", TextUsage::default(), Meta::default())
            .with_steps(vec![step("Done.", vec![], vec![], FinishReason::Stop, json!([]))]),
    );

    store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("", approve("call-1")), &response, None).await.unwrap();

    assert!(store.pending_approvals_for(&conversation_id).await.unwrap().is_empty());
}

#[laravel::test(app = app)]
async fn a_resume_does_not_fold_into_a_settled_row_once_a_newer_plain_turn_follows_it(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Approval conversation").await;

    insert_assistant_turn(&conversation_id, "paused-1", "Old.", vec![calls_step(json!([]))], Some(json!({})), json!([])).await;
    insert_assistant_turn(&conversation_id, "plain-2", "Hi.", vec![calls_step(json!([]))], None, json!([])).await;

    let mut response = response("Done.", TextUsage::default(), Meta::default());
    response.response.steps = vec![step("Done.", vec![], vec![], FinishReason::Stop, json!([]))];

    let message_id = store
        .store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("", approve("call-1")), &response, None)
        .await
        .unwrap()
        .expect("a new row");

    assert!(!["paused-1", "plain-2"].contains(&message_id.as_str()));
    assert_eq!(row("paused-1").await.content, "Old.");
}

#[laravel::test(app = app)]
async fn it_replays_a_completed_multi_step_turn_with_each_result_answering_its_own_step(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    insert_assistant_turn(
        &conversation_id,
        "message-1",
        "Done.",
        vec![
            assistant_step(
                json!([{"id": "call-1", "name": "read_file", "arguments": {"path": "a"}, "result_id": "result-1"}]),
                json!([{"id": "call-1", "name": "read_file", "arguments": {"path": "a"}, "result": "contents of a", "result_id": "result-1"}]),
                json!([]),
                "Reading a first.",
            ),
            answered_step(
                json!([{"id": "call-2", "name": "delete_file", "arguments": {"path": "b"}}]),
                json!([{"id": "call-2", "name": "delete_file", "arguments": {"path": "b"}, "result": "Deleted b"}]),
            ),
            calls_step(json!([])),
        ],
        None,
        json!([]),
    )
    .await;

    let messages = store.latest_conversation_messages(&conversation_id, 10).await.unwrap();

    assert_eq!(messages.len(), 5);
    assert_eq!(assistant(&messages[0]).content, "Reading a first.");
    assert_eq!(assistant(&messages[0]).tool_calls.len(), 1);
    assert_eq!(assistant(&messages[0]).tool_calls[0].id, "call-1");
    assert_eq!(assistant(&messages[0]).tool_calls[0].result_id.as_deref(), Some("result-1"));
    assert_eq!(tool_results(&messages[1]).len(), 1);
    assert_eq!(tool_results(&messages[1])[0].id, "call-1");
    assert_eq!(tool_results(&messages[1])[0].result_id.as_deref(), Some("result-1"));
    assert_eq!(assistant(&messages[2]).content, "");
    assert_eq!(call_ids(&messages[2]), ["call-2"]);
    assert_eq!(tool_results(&messages[3]).iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["call-2"]);
    assert_eq!(assistant(&messages[4]).content, "Done.");
    assert!(assistant(&messages[4]).tool_calls.is_empty());
}

#[laravel::test(app = app)]
async fn it_drops_the_unexecuted_calls_of_a_step_limited_tail_but_keeps_its_text(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    insert_assistant_turn(
        &conversation_id,
        "message-1",
        "I ran out of steps.",
        vec![
            answered_step(
                json!([{"id": "call-1", "name": "lookup_order", "arguments": {"id": 1}}]),
                json!([{"id": "call-1", "name": "lookup_order", "arguments": {"id": 1}, "result": {"status": "shipped"}}]),
            ),
            assistant_step(
                json!([{"id": "call-2", "name": "lookup_carrier", "arguments": {"id": 1}}]),
                json!([]),
                json!([{"type": "text", "text": "I ran out of steps."}, {"type": "tool_use", "id": "call-2"}]),
                "",
            ),
        ],
        None,
        json!({"provider": "anthropic"}),
    )
    .await;

    let messages = store.latest_conversation_messages(&conversation_id, 10).await.unwrap();

    assert_eq!(messages.len(), 3);
    assert_eq!(call_ids(&messages[0]), ["call-1"]);
    tool_results(&messages[1]);
    assert_eq!(assistant(&messages[2]).content, "I ran out of steps.");
    assert!(assistant(&messages[2]).replay_blocks.is_empty());
    assert!(assistant(&messages[2]).tool_calls.is_empty());
}

#[laravel::test(app = app)]
async fn it_replays_every_step_of_a_paused_turn_with_its_replay_blocks_tagged_by_the_provider_that_made_them(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    insert_assistant_turn(
        &conversation_id,
        "message-1",
        "Read a, deleting b",
        vec![
            assistant_step(
                json!([{"id": "call-1", "name": "read_file", "arguments": {"path": "a"}}]),
                json!([{"id": "call-1", "name": "read_file", "arguments": {"path": "a"}, "result": "contents of a"}]),
                json!([{"type": "thinking", "signature": "sig-1"}, {"type": "tool_use", "id": "call-1"}]),
                "",
            ),
            assistant_step(
                json!([{"id": "call-2", "name": "delete_file", "arguments": {"path": "b"}}]),
                json!([]),
                json!([{"type": "thinking", "signature": "sig-2"}, {"type": "tool_use", "id": "call-2"}]),
                "",
            ),
        ],
        Some(json!({"call-2": "Destructive."})),
        json!({"provider": "anthropic"}),
    )
    .await;

    let messages = store.latest_conversation_messages(&conversation_id, 10).await.unwrap();

    assert_eq!(messages.len(), 3);
    assert_eq!(assistant(&messages[0]).replay_blocks_provider.as_deref(), Some("anthropic"));
    assert_eq!(assistant(&messages[0]).replay_blocks.len(), 2);
    assert_eq!(tool_results(&messages[1]).iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["call-1"]);
    assert_eq!(assistant(&messages[2]).content, "Read a, deleting b");
    assert_eq!(assistant(&messages[2]).replay_blocks_provider.as_deref(), Some("anthropic"));
    assert_eq!(assistant(&messages[2]).replay_blocks.len(), 2);
}

/// Every step's replay blocks across the assistant rows (PHP's `pluck('steps')->flatMap(...->pluck('replay_blocks'))`).
async fn stored_replay_blocks(conversation_id: &str) -> Value {
    let rows = assistant_rows_in(conversation_id).await;
    Value::Array(
        rows.iter()
            .flat_map(|row| decoded(&row.steps).as_array().cloned().unwrap_or_default())
            .map(|step| step["replay_blocks"].clone())
            .collect(),
    )
}

#[laravel::test(app = app)]
async fn completing_a_turn_stores_no_replay_blocks_and_drops_those_of_the_paused_rows_it_resumed(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    insert_assistant_turn(
        &conversation_id,
        "message-1",
        "",
        vec![assistant_step(
            json!([{"id": "call-1", "name": "delete_file", "arguments": {"path": "b"}, "result": "deleted"}]),
            json!([]),
            json!([{"type": "thinking", "signature": "sig-1"}, {"type": "tool_use", "id": "call-1"}]),
            "",
        )],
        Some(json!({})),
        json!({"provider": "anthropic"}),
    )
    .await;

    let response = AgentResponse::new(
        "invocation-id",
        TextResponse::new("Deleted b.", TextUsage::default(), meta("anthropic", None)).with_steps(vec![step(
            "Deleted b.",
            vec![],
            vec![],
            FinishReason::Stop,
            json!([{"type": "thinking", "signature": "sig-2"}, {"type": "text", "text": "Deleted b."}]),
        )]),
    );

    store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("", approve("call-1")), &response, None).await.unwrap();

    assert_eq!(stored_replay_blocks(&conversation_id).await, json!([[], []]));
    assert_eq!(row("message-1").await.status, "completed");
}

#[laravel::test(app = app)]
async fn a_turn_that_pauses_again_keeps_the_replay_blocks_of_the_rows_it_resumed(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    insert_assistant_turn(
        &conversation_id,
        "message-1",
        "",
        vec![assistant_step(
            json!([{"id": "call-1", "name": "delete_file", "arguments": {"path": "b"}, "result": "deleted"}]),
            json!([]),
            json!([{"type": "thinking", "signature": "sig-1"}, {"type": "tool_use", "id": "call-1"}]),
            "",
        )],
        Some(json!({})),
        json!({"provider": "anthropic"}),
    )
    .await;

    let response = AgentResponse::new(
        "invocation-id",
        TextResponse::new("", TextUsage::default(), meta("anthropic", None))
            .with_steps(vec![step(
                "",
                vec![call("call-2", "DeleteFile", json!({"path": "c"}))],
                vec![],
                FinishReason::ToolCalls,
                json!([{"type": "thinking", "signature": "sig-2"}, {"type": "tool_use", "id": "call-2"}]),
            )])
            .with_pending_approvals(vec![PendingApproval::new("call-2", "DeleteFile", args(json!({"path": "c"})), Some("Deletes a file"))]),
    );

    store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("", approve("call-1")), &response, None).await.unwrap();

    assert_canonical_eq(
        &stored_replay_blocks(&conversation_id).await,
        json!([
            [{"type": "thinking", "signature": "sig-1"}, {"type": "tool_use", "id": "call-1"}],
            [{"type": "thinking", "signature": "sig-2"}, {"type": "tool_use", "id": "call-2"}],
        ]),
    );
    assert_eq!(row("message-1").await.status, "paused");
}

#[laravel::test(app = app)]
async fn a_resume_folds_into_the_paused_row_holding_its_decided_call_rather_than_the_newest_pause(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Approval conversation").await;

    insert_assistant_turn(
        &conversation_id,
        "paused-1",
        "",
        vec![calls_step(json!([{"id": "call-1", "name": "delete_file", "arguments": {"path": "a"}, "result": "deleted"}]))],
        Some(json!({"call-1": "Deletes a file"})),
        json!({"provider": "anthropic"}),
    )
    .await;
    insert_assistant_turn(
        &conversation_id,
        "paused-2",
        "",
        vec![calls_step(json!([{"id": "call-2", "name": "delete_file", "arguments": {"path": "b"}}]))],
        Some(json!({"call-2": "Deletes b file"})),
        json!({"provider": "anthropic"}),
    )
    .await;

    let response = AgentResponse::new(
        "invocation-id",
        TextResponse::new("Deleted a.", TextUsage::default(), meta("anthropic", None))
            .with_steps(vec![step("Deleted a.", vec![], vec![], FinishReason::Stop, json!([]))]),
    );

    let message_id =
        store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("", approve("call-1")), &response, None).await.unwrap();
    assert_eq!(message_id.as_deref(), Some("paused-1"));

    let first = row("paused-1").await;
    let second = row("paused-2").await;
    assert_eq!(first.content, "Deleted a.");
    assert_eq!(first.status, "completed");
    assert_eq!(second.content, "");
    assert_eq!(second.status, "paused");
}

#[laravel::test(app = app)]
async fn it_skips_a_step_that_has_nothing_left_to_say_once_its_unexecuted_calls_are_dropped(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    insert_assistant_turn(
        &conversation_id,
        "message-1",
        "",
        vec![
            answered_step(
                json!([{"id": "call-1", "name": "lookup_order", "arguments": {"id": 1}}]),
                json!([{"id": "call-1", "name": "lookup_order", "arguments": {"id": 1}, "result": {"status": "shipped"}}]),
            ),
            calls_step(json!([{"id": "call-2", "name": "lookup_carrier", "arguments": {"id": 1}}])),
        ],
        None,
        json!({"provider": "anthropic"}),
    )
    .await;

    let messages = store.latest_conversation_messages(&conversation_id, 10).await.unwrap();

    assert_eq!(messages.len(), 2);
    assert_eq!(assistant(&messages[0]).tool_calls.len(), 1);
    tool_results(&messages[1]);
}

#[laravel::test(app = app)]
async fn it_replays_a_multi_step_pause_with_each_step_carrying_its_own_replay_blocks(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    insert_assistant_turn(
        &conversation_id,
        "message-1",
        "Let me delete b too",
        vec![
            assistant_step(
                json!([{"id": "call-1", "name": "read_file", "arguments": {"path": "a"}}]),
                json!([{"id": "call-1", "name": "read_file", "arguments": {"path": "a"}, "result": "contents of a"}]),
                json!([{"type": "thinking", "signature": "sig-1"}, {"type": "tool_use", "id": "call-1"}]),
                "",
            ),
            assistant_step(
                json!([{"id": "call-2", "name": "delete_file", "arguments": {"path": "b"}}]),
                json!([]),
                json!([{"type": "thinking", "signature": "sig-2"}, {"type": "tool_use", "id": "call-2"}]),
                "",
            ),
        ],
        Some(json!({"call-2": null})),
        json!({"provider": "anthropic"}),
    )
    .await;

    let messages = store.latest_conversation_messages(&conversation_id, 10).await.unwrap();

    assert_eq!(messages.len(), 3);
    assert_eq!(Value::Array(assistant(&messages[0]).replay_blocks.clone()), json!([{"type": "thinking", "signature": "sig-1"}, {"type": "tool_use", "id": "call-1"}]));
    assert_eq!(assistant(&messages[0]).replay_blocks_provider.as_deref(), Some("anthropic"));
    assert_eq!(tool_results(&messages[1]).iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["call-1"]);
    assert_eq!(assistant(&messages[2]).content, "Let me delete b too");
    assert_eq!(Value::Array(assistant(&messages[2]).replay_blocks.clone()), json!([{"type": "thinking", "signature": "sig-2"}, {"type": "tool_use", "id": "call-2"}]));
    assert_eq!(assistant(&messages[2]).replay_blocks_provider.as_deref(), Some("anthropic"));
    assert_eq!(call_ids(&messages[2]), ["call-2"]);
}

#[laravel::test(app = app)]
async fn it_keeps_an_executed_call_and_a_pending_call_together_on_a_mixed_pause_step(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    insert_assistant_turn(
        &conversation_id,
        "message-1",
        "Let me delete b too",
        vec![answered_step(
            json!([
                {"id": "call-1", "name": "delete_file", "arguments": {"path": "a"}},
                {"id": "call-2", "name": "delete_file", "arguments": {"path": "b"}},
            ]),
            json!([{"id": "call-1", "name": "delete_file", "arguments": {"path": "a"}, "result": "Deleted a"}]),
        )],
        Some(json!({"call-2": null})),
        json!([]),
    )
    .await;

    let messages = store.latest_conversation_messages(&conversation_id, 10).await.unwrap();

    assert_eq!(messages.len(), 2);
    assert_eq!(assistant(&messages[0]).content, "Let me delete b too");
    assert_eq!(call_ids(&messages[0]), ["call-1", "call-2"]);
    assert_eq!(tool_results(&messages[1]).iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["call-1"]);
}

#[laravel::test(app = app)]
async fn it_writes_the_steps_of_a_paused_turn_with_their_replay_blocks_and_keeps_replay_state_out_of_meta(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    let response = AgentResponse::new(
        "invocation-id",
        TextResponse::new("Let me think about that", TextUsage::default(), meta("anthropic", None))
            .with_steps(vec![
                step(
                    "",
                    vec![call("call-0", "ReadFile", json!({"path": "a"}))],
                    vec![result("call-0", "ReadFile", json!({"path": "a"}), "contents")],
                    FinishReason::ToolCalls,
                    json!([{"type": "tool_use", "id": "call-0"}]),
                ),
                step(
                    "Let me think about that",
                    vec![call("call-1", "DeleteFile", json!({"path": "config/app.php"}))],
                    vec![],
                    FinishReason::ToolCalls,
                    json!([{"type": "thinking", "signature": "sig-1"}]),
                ),
            ])
            .with_pending_approvals(vec![PendingApproval::new("call-1", "DeleteFile", args(json!({"path": "config/app.php"})), Some("Deletes a file"))]),
    );

    store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("Delete config/app.php.", None), &response, None).await.unwrap();

    let record = assistant_row().await;
    let steps = decoded(&record.steps);
    assert_eq!(steps.len(), 2);
    assert_subset(&steps[0], json!({"content": "", "replay_blocks": [{"type": "tool_use", "id": "call-0"}]}));
    assert_eq!(steps[0]["tool_calls"].len(), 1);
    assert_subset(&steps[0]["tool_calls"][0], json!({"id": "call-0", "result": "contents"}));
    assert_subset(&steps[1], json!({"content": "Let me think about that", "replay_blocks": [{"type": "thinking", "signature": "sig-1"}]}));
    assert_eq!(steps[1]["tool_calls"].len(), 1);
    assert_subset(&steps[1]["tool_calls"][0], json!({"id": "call-1"}));
    assert!(steps[1]["tool_calls"][0].get("result").is_none());
    assert_eq!(decoded(&record.meta), json!({"provider": "anthropic", "model": null, "citations": []}));
    assert_eq!(steps[1]["tool_calls"][0]["approval_reason"], "Deletes a file");
    assert_eq!(record.status, "paused");
}

#[laravel::test(app = app)]
async fn it_writes_the_steps_a_paused_stream_carried_on_its_approval_request(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    let response = streamed(
        vec![approval_request(
            "event-1",
            vec![PendingApproval::new("call-1", "DeleteFile", args(json!({"path": "config/app.php"})), Some("Deletes a file"))],
            vec![step(
                "",
                vec![call("call-1", "DeleteFile", json!({"path": "config/app.php"}))],
                vec![],
                FinishReason::ToolCalls,
                json!([{"type": "thinking", "signature": "sig-1"}]),
            )],
        )],
        Meta::default(),
    );

    store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("Delete config/app.php.", None), &response, None).await.unwrap();

    let steps = decoded(&assistant_row().await.steps);
    assert_eq!(steps.len(), 1);
    assert_subset(&steps[0], json!({"replay_blocks": [{"type": "thinking", "signature": "sig-1"}]}));
    assert_eq!(steps[0]["tool_calls"].len(), 1);
    assert_subset(&steps[0]["tool_calls"][0], json!({"id": "call-1"}));
    assert!(steps[0]["tool_calls"][0].get("result").is_none());
}

#[laravel::test(app = app)]
async fn it_writes_the_steps_a_completed_stream_carried_on_its_stream_end(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    let response = streamed(
        vec![
            text_delta("event-1", "message-1", "Done."),
            stream_end(
                "event-2",
                TextUsage::default(),
                vec![
                    step(
                        "",
                        vec![call("call-1", "ReadFile", json!({"path": "config/app.php"}))],
                        vec![result("call-1", "ReadFile", json!({"path": "config/app.php"}), "contents")],
                        FinishReason::ToolCalls,
                        json!([{"type": "tool_use", "id": "call-1"}]),
                    ),
                    step("Done.", vec![], vec![], FinishReason::Stop, json!([{"type": "text", "text": "Done."}])),
                ],
            ),
        ],
        Meta::default(),
    );

    store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("Read config/app.php.", None), &response, None).await.unwrap();

    let steps = decoded(&assistant_row().await.steps);
    assert_eq!(steps.len(), 2);
    assert_subset(&steps[0], json!({"replay_blocks": []}));
    assert_eq!(steps[0]["tool_calls"].len(), 1);
    assert_subset(&steps[0]["tool_calls"][0], json!({"id": "call-1", "result": "contents"}));
    assert_subset(&steps[1], json!({"tool_calls": [], "replay_blocks": []}));
}

#[laravel::test(app = app)]
async fn storing_approval_results_for_a_conversation_with_no_paused_row_throws(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    let error = store
        .store_approval_results(&conversation_id, &[result("call-1", "delete_file", json!({"path": "x"}), "Deleted x")])
        .await
        .unwrap_err();

    assert!(matches!(error, Error::ApprovalMismatch { .. }), "{error:?}");
    assert_eq!(error.to_string(), "The approval results do not match a paused conversation turn.");
}

#[laravel::test(app = app)]
async fn a_mismatch_against_a_paused_row_carries_the_approvals_that_are_actually_pending(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    insert_assistant_turn(
        &conversation_id,
        "message-1",
        "",
        vec![calls_step(json!([
            {"id": "call-1", "name": "delete_file", "arguments": {"path": "x"}},
            {"id": "call-2", "name": "read_file", "arguments": {"path": "y"}},
        ]))],
        Some(json!({"call-1": "Destructive operation."})),
        json!([]),
    )
    .await;

    let error = store
        .store_approval_results(&conversation_id, &[result("call-9", "delete_file", json!({"path": "x"}), "Deleted x")])
        .await
        .unwrap_err();

    let Error::ApprovalMismatch { pending, .. } = error else { panic!("expected an approval mismatch, got {error:?}") };
    assert_eq!(
        pending.iter().map(PendingApproval::to_value).collect::<Vec<_>>(),
        [json!({"id": "call-1", "tool": "delete_file", "arguments": {"path": "x"}, "reason": "Destructive operation."})]
    );
}

#[laravel::test(app = app)]
async fn resolving_approval_results_does_not_require_the_resolver_to_be_the_paused_turn_s_participant(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    insert_assistant_turn(
        &conversation_id,
        "message-1",
        "",
        vec![calls_step(json!([{"id": "call-1", "name": "delete_file", "arguments": {"path": "x"}}]))],
        Some(json!({"call-1": "Deletes x"})),
        json!([]),
    )
    .await;
    db::table(MESSAGES).filter(col("id").eq("message-1")).update(values! { participant_id: 2 }).await.unwrap();

    store.store_approval_results(&conversation_id, &[result("call-1", "delete_file", json!({"path": "x"}), "Deleted x")]).await.unwrap();

    assert!(store.pending_approvals_for(&conversation_id).await.unwrap().is_empty());
    assert_subset(&decoded(&row("message-1").await.steps)[0]["tool_calls"][0], json!({"id": "call-1", "result": "Deleted x"}));
}

#[laravel::test(app = app)]
async fn resolving_approval_results_writes_each_outcome_into_the_step_that_made_the_call(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    insert_assistant_turn(
        &conversation_id,
        "message-1",
        "",
        vec![
            answered_step(
                json!([{"id": "call-0", "name": "read_file", "arguments": {"path": "a"}}]),
                json!([{"id": "call-0", "name": "read_file", "arguments": {"path": "a"}, "result": "contents of a"}]),
            ),
            calls_step(json!([
                {"id": "call-1", "name": "delete_file", "arguments": {"path": "x"}},
                {"id": "call-2", "name": "delete_file", "arguments": {"path": "y"}},
            ])),
        ],
        Some(json!({"call-1": "Deletes x", "call-2": "Deletes y"})),
        json!([]),
    )
    .await;

    store.store_approval_results(&conversation_id, &[result("call-1", "delete_file", json!({"path": "x"}), "Deleted x")]).await.unwrap();

    let partial = store.pending_approvals_for(&conversation_id).await.unwrap();

    let mut denied = result("call-2", "delete_file", json!({"path": "y"}), "The user rejected this tool call.");
    denied.denied = true;
    store.store_approval_results(&conversation_id, &[result("call-1", "delete_file", json!({"path": "x"}), "Deleted x"), denied]).await.unwrap();

    assert_eq!(partial.len(), 1);
    assert_eq!(partial[0].id, "call-2");
    assert_eq!(partial[0].reason.as_deref(), Some("Deletes y"));
    assert!(store.pending_approvals_for(&conversation_id).await.unwrap().is_empty());
    let steps = decoded(&row("message-1").await.steps);
    assert_eq!(steps[0]["tool_calls"].len(), 1);
    assert_subset(&steps[0]["tool_calls"][0], json!({"id": "call-0"}));
    assert_eq!(steps[1]["tool_calls"].len(), 2);
    assert_subset(&steps[1]["tool_calls"][0], json!({"id": "call-1"}));
    assert!(steps[1]["tool_calls"][0].get("denied").is_none());
    assert_subset(&steps[1]["tool_calls"][1], json!({"id": "call-2", "denied": true}));
}

#[laravel::test(app = app)]
async fn resolving_an_edited_approval_records_the_arguments_the_tool_actually_ran_with(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    insert_assistant_turn(
        &conversation_id,
        "message-1",
        "",
        vec![calls_step(json!([{"id": "call-1", "name": "delete_file", "arguments": {"path": "x"}}]))],
        Some(json!({"call-1": "Deletes x"})),
        json!([]),
    )
    .await;

    store.store_approval_results(&conversation_id, &[result("call-1", "delete_file", json!({"path": "y"}), "Deleted y")]).await.unwrap();

    let steps = decoded(&row("message-1").await.steps);
    assert_eq!(steps[0]["tool_calls"].len(), 1);
    assert_subset(&steps[0]["tool_calls"][0], json!({"id": "call-1", "arguments": {"path": "y"}, "result": "Deleted y"}));
}

#[laravel::test(app = app)]
async fn it_replays_a_resumed_pause_as_the_paused_call_its_result_then_the_resume_turn(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    insert_assistant_turn(
        &conversation_id,
        "message-1",
        "",
        vec![calls_step(json!([{"id": "call-1", "name": "delete_file", "arguments": {"path": "a"}}]))],
        Some(json!({"call-1": null})),
        json!([]),
    )
    .await;

    store.store_approval_results(&conversation_id, &[result("call-1", "delete_file", json!({"path": "a"}), "Deleted a")]).await.unwrap();

    insert_assistant_turn(
        &conversation_id,
        "message-2",
        "Let me delete b too",
        vec![calls_step(json!([{"id": "call-2", "name": "delete_file", "arguments": {"path": "b"}}]))],
        Some(json!({"call-2": null})),
        json!([]),
    )
    .await;

    let messages = store.latest_conversation_messages(&conversation_id, 10).await.unwrap();

    assert_eq!(messages.len(), 3);
    assert_eq!(call_ids(&messages[0]), ["call-1"]);
    assert_eq!(tool_results(&messages[1]).len(), 1);
    assert_eq!(tool_results(&messages[1])[0].result, "Deleted a");
    assert_eq!(assistant(&messages[2]).content, "Let me delete b too");
    assert_eq!(call_ids(&messages[2]), ["call-2"]);
}

#[laravel::test(app = app)]
async fn it_still_rehydrates_reasoning_encrypted_content_stored_on_legacy_tool_calls(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Reasoning conversation").await;

    insert_assistant_turn(
        &conversation_id,
        "message-1",
        "Looking that up.",
        vec![answered_step(
            json!([{
                "id": "call-1",
                "name": "lookup_order",
                "arguments": {"id": 1},
                "reasoning_id": "rs_1",
                "reasoning_summary": [],
                "reasoning_encrypted_content": "enc-blob-1",
            }]),
            json!([{"id": "call-1", "name": "lookup_order", "arguments": {"id": 1}, "result": {"status": "shipped"}}]),
        )],
        None,
        json!([]),
    )
    .await;

    let messages = store.latest_conversation_messages(&conversation_id, 10).await.unwrap();

    let call = &assistant(&messages[0]).tool_calls[0];
    assert_eq!(call.reasoning_id.as_deref(), Some("rs_1"));
    assert_eq!(call.reasoning_encrypted_content.as_deref(), Some("enc-blob-1"));
}

async fn insert_user_message(conversation_id: &str, content: &str, attachments: Value) {
    insert(Attributes { attachments: attachments.to_string(), ..attributes("message-1", conversation_id, content) }).await;
}

fn user_message(message: &Message) -> &UserMessage {
    match message {
        Message::User(message) => message,
        other => panic!("expected a user message, got {other:?}"),
    }
}

#[laravel::test(app = app)]
async fn user_messages_with_stored_attachments_are_rehydrated_as_usermessage(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Attachment conversation").await;

    insert_user_message(
        &conversation_id,
        "Describe this image.",
        json!([{"type": "remote-image", "url": "https://example.com/photo.jpg", "mime": "image/jpeg", "name": null}]),
    )
    .await;

    let messages = store.latest_conversation_messages(&conversation_id, 10).await.unwrap();

    assert_eq!(messages.len(), 1);
    let message = user_message(&messages[0]);
    assert_eq!(message.content, "Describe this image.");
    assert_eq!(message.attachments.len(), 1);
    assert!(matches!(&message.attachments[0].source, FileSource::Remote(url) if url == "https://example.com/photo.jpg"));
    assert!(message.attachments[0].kind == FileKind::Image);
}

#[laravel::test(app = app)]
async fn user_messages_with_multiple_attachment_types_are_all_rehydrated(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Multi-attachment conversation").await;

    insert_user_message(
        &conversation_id,
        "Analyze these files.",
        json!([
            {"type": "remote-image", "url": "https://example.com/photo.jpg", "mime": "image/jpeg", "name": null},
            {"type": "stored-document", "path": "docs/report.pdf", "disk": "local", "name": "report.pdf"},
        ]),
    )
    .await;

    let messages = store.latest_conversation_messages(&conversation_id, 10).await.unwrap();

    let message = user_message(&messages[0]);
    assert_eq!(message.attachments.len(), 2);
    assert!(matches!(message.attachments[0].source, FileSource::Remote(_)));
    assert!(message.attachments[0].kind == FileKind::Image);
    assert!(matches!(&message.attachments[1].source, FileSource::Stored { path, .. } if path == "docs/report.pdf"));
    assert!(message.attachments[1].kind == FileKind::Document);
}

#[laravel::test(app = app)]
async fn user_messages_with_no_attachments_are_returned_as_plain_message(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Plain conversation").await;

    insert_user_message(&conversation_id, "Hello.", json!([])).await;

    let messages = store.latest_conversation_messages(&conversation_id, 10).await.unwrap();

    assert_eq!(user_message(&messages[0]).content, "Hello.");
    assert!(user_message(&messages[0]).attachments.is_empty());
}

#[laravel::test(app = app)]
async fn malformed_stored_attachment_json_fails_loudly(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Malformed attachment conversation").await;

    insert_user_message(&conversation_id, "Describe this image.", json!({"type": "remote-image", "url": "https://example.com/photo.jpg"})).await;

    let error = store.latest_conversation_messages(&conversation_id, 10).await.unwrap_err();

    assert!(matches!(error, Error::InvalidArgument(_)), "{error:?}");
    assert_eq!(error.to_string(), "Stored conversation attachments must be a JSON array.");
}

#[laravel::test(app = app)]
async fn malformed_known_stored_attachments_fail_loudly(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Malformed attachment conversation").await;

    insert_user_message(&conversation_id, "Describe this image.", json!([{"type": "remote-image", "mime": "image/jpeg"}])).await;

    let error = store.latest_conversation_messages(&conversation_id, 10).await.unwrap_err();

    assert!(matches!(error, Error::InvalidArgument(_)), "{error:?}");
    assert_eq!(error.to_string(), "Cannot reconstruct [remote-image] attachment because [url] is missing or invalid.");
}

#[laravel::test(app = app)]
async fn it_scopes_conversations_by_participant_type_so_shared_ids_no_longer_collide(_app: Application) {
    let store = store();

    let user_conversation = store.store_conversation(Some("user"), Some(&1.into()), "User chat", None).await.unwrap();
    let admin_conversation = store.store_conversation(Some("admin"), Some(&1.into()), "Admin chat", None).await.unwrap();

    insert(Attributes { participant_type: Some("user".into()), ..attributes("message-user", &user_conversation, "Hello") }).await;
    insert(Attributes { participant_type: Some("admin".into()), ..attributes("message-admin", &admin_conversation, "Hello") }).await;

    // Despite sharing id 1, each participant only resolves its own conversation...
    assert_eq!(store.latest_conversation_id("user", &1.into(), &tool_using_agent()).await.unwrap(), Some(user_conversation.clone()));
    assert_eq!(store.latest_conversation_id("admin", &1.into(), &tool_using_agent()).await.unwrap(), Some(admin_conversation.clone()));
    assert_ne!(user_conversation, admin_conversation);
}

#[laravel::test(app = app_without_titles)]
async fn it_records_the_reasoning_a_streamed_turn_produced_onto_the_turn_steps(_app: Application) {
    let _http = client::fake().with(
        GEMINI,
        gemini::sse_response(&[
            gemini::step_start(0, json!({"type": "thought"})),
            gemini::step_delta(0, "thought_summary", "They want "),
            gemini::step_delta(0, "thought_summary", "the temperature."),
            gemini::step_stop(0),
            gemini::step_start(1, json!({"type": "model_output"})),
            gemini::step_delta(1, "text", "It is 12°C."),
            gemini::step_stop(1),
            gemini::interaction_completed(json!({}), "completed"),
        ]),
    );

    let mut response =
        RememberingAssistantAgent::default().for_user(Participant::new("stdClass", 1)).stream("How cold is it?").provider("gemini").await.unwrap();
    response.collect_events().await.unwrap();

    let conversation_id = response.conversation_id.clone().expect("a remembered stream");
    let record = sole_assistant_row(&conversation_id).await;
    let steps = decoded(&record.steps);
    assert_eq!(steps.len(), 1);
    assert_subset(&steps[0], json!({"content": "It is 12°C.", "reasoning": "They want the temperature."}));
    assert!(decoded(&record.meta).get("reasoning").is_none());
}

#[laravel::test(app = app_without_titles)]
async fn it_records_the_reasoning_a_prompted_turn_produced_onto_the_turn_steps(_app: Application) {
    let _http = client::fake().with(
        GEMINI,
        gemini::thinking_response(json!([gemini::thought_step("They want the temperature."), gemini::model_output("It is 12°C.")])),
    );

    let response =
        RememberingAssistantAgent::default().for_user(Participant::new("stdClass", 1)).prompt("How cold is it?").provider("gemini").await.unwrap();

    let record = sole_assistant_row(&response.conversation_id.clone().unwrap()).await;
    let steps = decoded(&record.steps);
    assert_eq!(steps.len(), 1);
    assert_eq!(steps[0]["reasoning"], "They want the temperature.");
    assert!(decoded(&record.meta).get("reasoning").is_none());
}

#[laravel::test(app = app)]
async fn it_records_no_reasoning_on_the_turn_steps_when_the_model_did_not_reason(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Quiet conversation").await;

    let response = streamed(vec![text_delta(&stream::event_id(), "message-1", "It is 12°C.")], Meta::default());

    store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("How cold is it?", None), &response, None).await.unwrap();

    assert_eq!(decoded(&assistant_row().await.steps)[0]["reasoning"], "");
}

#[laravel::test(app = app)]
async fn it_records_the_sources_a_streamed_turn_cited_into_the_message_meta(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Researched conversation").await;

    let response = streamed(
        vec![
            text_delta(&stream::event_id(), "message-1", "Laravel MCP ships an MCP server."),
            citation("https://laravel.com/docs/mcp", "Laravel MCP"),
            citation("https://laravel.com/docs/mcp", "Laravel MCP"),
        ],
        Meta::default(),
    );

    store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("What does Laravel MCP do?", None), &response, None).await.unwrap();

    // Every mention is stored, matching what a generated turn records for the same answer...
    assert_eq!(
        decoded(&assistant_row().await.meta)["citations"],
        json!([
            {"url": "https://laravel.com/docs/mcp", "title": "Laravel MCP", "start_index": null, "end_index": null},
            {"url": "https://laravel.com/docs/mcp", "title": "Laravel MCP", "start_index": null, "end_index": null},
        ])
    );
}

#[laravel::test(app = app)]
async fn it_stores_no_sources_when_a_streamed_turn_cited_nothing(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Unresearched conversation").await;

    let response = streamed(vec![text_delta(&stream::event_id(), "message-1", "It is 12°C.")], Meta::default());

    store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("How cold is it?", None), &response, None).await.unwrap();

    assert_eq!(decoded(&assistant_row().await.meta)["citations"], json!([]));
}

#[laravel::test(app = app)]
async fn it_stores_a_user_message_from_an_agent_class_and_a_user_message(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Prompt conversation").await;

    let message_id = store
        .store_user_message(&conversation_id, Some("user"), Some(&user()), &tool_using_agent(), &UserMessage { content: "Check my order status.".into(), attachments: vec![] })
        .await
        .unwrap();

    let record = row(&message_id).await;
    assert_eq!(record.conversation_id, conversation_id);
    assert_eq!(record.agent, tool_using_agent());
    assert_eq!(record.role, "user");
    assert_eq!(record.content, "Check my order status.");
    assert_eq!(record.attachments, "[]");
}

#[laravel::test(app = app)]
async fn it_stores_the_attachments_a_user_message_carries(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Prompt conversation").await;

    let message = UserMessage { content: "What is in this?".into(), attachments: vec![Image::from_url("https://example.com/order.png")] };
    let message_id = store.store_user_message(&conversation_id, Some("user"), Some(&user()), &tool_using_agent(), &message).await.unwrap();

    let attachments = decoded(&row(&message_id).await.attachments);
    assert_eq!(attachments.len(), 1);
    assert_eq!(attachments[0]["url"], "https://example.com/order.png");
}

#[laravel::test(app = app)]
async fn it_touches_the_conversation_when_a_user_message_is_stored(app: Application) {
    app.freeze_second();

    let store = store();
    let conversation_id = conversation(&store, "Prompt conversation").await;

    db::table(CONVERSATIONS)
        .filter(col("id").eq(conversation_id.clone()))
        .update(values! { updated_at: laravel::now().minus(1.day()).timestamp() })
        .await
        .unwrap();

    store
        .store_user_message(&conversation_id, Some("user"), Some(&user()), &tool_using_agent(), &UserMessage { content: "Check my order status.".into(), attachments: vec![] })
        .await
        .unwrap();

    let updated_at: Option<laravel::time::Timestamp> = db::table(CONVERSATIONS).filter(col("id").eq(conversation_id)).value("updated_at").await.unwrap();
    assert_eq!(updated_at, Some(laravel::now().timestamp()));
}

#[laravel::test(app = app)]
async fn provider_reasoning_state_is_kept_on_the_step_replay_blocks_rather_than_copied_onto_each_tool_call(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Reasoning conversation").await;

    let reasoning_item = json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc-blob-1"});
    let mut read_file = call("fc_1", "ReadFile", json!({"path": "a"})).with_result_id("call_1").with_reasoning("rs_1", json!([]));
    read_file.reasoning_encrypted_content = Some("enc-blob-1".into());
    let response = AgentResponse::new(
        "invocation-1",
        TextResponse::new("Found it.", TextUsage::default(), Meta::new("openai", "gpt-5")).with_steps(vec![Step {
            meta: Meta::new("openai", "gpt-5"),
            ..step(
                "Found it.",
                vec![read_file],
                vec![result("fc_1", "ReadFile", json!({"path": "a"}), "contents").with_result_id("call_1")],
                FinishReason::Stop,
                json!([reasoning_item, {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "ReadFile", "arguments": "{\"path\":\"a\"}"}]),
            )
        }]),
    );

    store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("Look it up", None), &response, None).await.unwrap();

    let step = decoded(&assistant_row().await.steps)[0].clone();
    assert_eq!(step["tool_calls"][0], json!({"id": "fc_1", "name": "ReadFile", "arguments": {"path": "a"}, "result_id": "call_1", "result": "contents"}));
    assert_eq!(step["replay_blocks"], json!([]));
}

#[laravel::test(app = app)]
async fn a_step_that_dropped_an_unanswered_call_replays_generically_so_no_raw_block_names_a_call_without_a_result(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Tool conversation").await;

    insert_assistant_turn(
        &conversation_id,
        "message-1",
        "Read a",
        vec![assistant_step(
            json!([{"id": "call-1", "name": "read_file", "arguments": {"path": "a"}}, {"id": "call-2", "name": "read_file", "arguments": {"path": "b"}}]),
            json!([{"id": "call-1", "name": "read_file", "arguments": {"path": "a"}, "result": "contents of a"}]),
            json!([{"type": "thinking", "signature": "sig-1"}, {"type": "tool_use", "id": "call-1"}, {"type": "tool_use", "id": "call-2"}]),
            "",
        )],
        None,
        json!({"provider": "anthropic"}),
    )
    .await;

    let messages = store.latest_conversation_messages(&conversation_id, 10).await.unwrap();

    assert!(assistant(&messages[0]).replay_blocks.is_empty());
    assert_eq!(call_ids(&messages[0]), ["call-1"]);
}

#[laravel::test(app = app)]
async fn provider_tool_calls_are_stored_per_step_and_exposed_on_the_stored_message_and_model(_app: Application) {
    let store = store();
    let conversation_id = conversation(&store, "Search conversation").await;

    let search = ProviderToolCall { id: "ws-1".into(), kind: "web_search_call".into(), data: args(json!({"action": {"query": "laravel ai"}})) };
    let execution = ProviderToolCall { id: "ce-1".into(), kind: "code_interpreter_call".into(), data: args(json!({"code": "print(1)"})) };

    let response = AgentResponse::new(
        "invocation-1",
        TextResponse::new("Found it.", TextUsage::default(), Meta::new("openai", "gpt-5")).with_steps(vec![
            Step { meta: Meta::new("openai", "gpt-5"), provider_tool_calls: vec![search.clone()], ..step("", vec![], vec![], FinishReason::Stop, json!([])) },
            Step {
                meta: Meta::new("openai", "gpt-5"),
                provider_tool_calls: vec![execution.clone()],
                ..step("Found it.", vec![], vec![], FinishReason::Stop, json!([]))
            },
        ]),
    );

    store.store_assistant_message(&conversation_id, Some("user"), Some(&user()), &prompt("Search", None), &response, None).await.unwrap();

    let search = serde_json::to_value(&search).unwrap();
    let execution = serde_json::to_value(&execution).unwrap();
    let steps = decoded(&assistant_row().await.steps);
    assert_eq!(steps[0]["provider_tool_calls"], json!([search]));
    assert_eq!(steps[1]["provider_tool_calls"], json!([execution]));
    let message = store.paginate_conversation_messages(&conversation_id, 1, None).await.unwrap().items.remove(0);
    assert_eq!(message.provider_tool_calls().into_iter().map(Value::Object).collect::<Vec<_>>(), [search, execution]);
}

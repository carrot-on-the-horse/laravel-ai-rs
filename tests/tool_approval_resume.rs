//! Ported from tests/Feature/ToolApprovalResumeTest.php.
//!
//! PHP's `(object) ['id' => 1]` participants are `Participant::new("stdClass", 1)`. The Pest
//! dataset of "a resume settles the paused turn and runs the tool once whoever resumes it" runs
//! both of its cases in the one Rust test, each in its own conversation.

mod common;

use common::agents::{
    RememberingApprovableAgent, RememberingMultiStepApprovableAgent, RememberingStructuredApprovableAgent, RememberingToolUsingAgent,
};
use common::anthropic::{content_block_delta, content_block_start, content_block_stop, message_delta, sse_response};
use common::tools::ApprovableNumberGenerator;
use laravel::db::{self, col, values};
use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::approvals::Decisions;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::conversations::{ConversationStore, DatabaseConversationStore, Participant, RemembersConversations};
use laravel_ai_rs::messages::Message;
use laravel_ai_rs::{Error, Promptable};
use serde_json::{Map, Value, json};

const MESSAGES: &str = "agent_conversation_messages";

fn app() -> Application {
    common::configure_with_database()
        .with_config(|config, _| config.section_mut::<AiConfig>().conversations.generate_title = false)
        .create()
}

fn failover_app() -> Application {
    common::configure_with_database()
        .with_config(|config, _| {
            let ai = config.section_mut::<AiConfig>();
            ai.conversations.generate_title = false;
            for name in ["primary", "backup"] {
                let settings = ai.provider_mut(name);
                settings.insert("driver".into(), "anthropic".into());
                settings.insert("key".into(), "test-key".into());
            }
        })
        .create()
}

fn user() -> Participant {
    Participant::new("stdClass", 1)
}

fn store() -> DatabaseConversationStore {
    DatabaseConversationStore::new(None)
}

fn message(id: &str, content: Value, stop_reason: &str) -> FakeResponse {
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

fn tool_use_block(id: &str, name: &str) -> Value {
    json!({"type": "tool_use", "id": id, "name": name, "input": {}})
}

fn thinking_block(thinking: &str, signature: &str) -> Value {
    json!({"type": "thinking", "thinking": thinking, "signature": signature})
}

/// One gated `ApprovableNumberGenerator` call.
fn gated_call(response_id: &str, id: &str) -> FakeResponse {
    message(response_id, json!([tool_use_block(id, "ApprovableNumberGenerator")]), "tool_use")
}

fn text(response_id: &str, text: &str) -> FakeResponse {
    message(response_id, json!([{"type": "text", "text": text}]), "end_turn")
}

fn failed(status: u16) -> FakeResponse {
    client::response().status(status)
}

/// The `messages` of the `index`th request sent to Anthropic.
fn sent_messages(http: &client::HttpFake, index: usize) -> Vec<Value> {
    http.sent()[index].data()["messages"].as_array().cloned().unwrap_or_default()
}

/// `collect(Http::recorded())->last()[0]->data()['messages']`.
fn last_messages(http: &client::HttpFake) -> Vec<Value> {
    let sent = http.sent();
    sent.last().expect("a request was sent").data()["messages"].as_array().cloned().unwrap_or_default()
}

fn blocks(message: &Value) -> Vec<Value> {
    message["content"].as_array().cloned().unwrap_or_default()
}

/// Each message as its role and its blocks' `tool_use_id ?? id ?? type`.
fn turns(messages: &[Value]) -> Vec<(String, Vec<String>)> {
    messages
        .iter()
        .map(|message| {
            let labels = blocks(message)
                .iter()
                .map(|block| {
                    block["tool_use_id"].as_str().or_else(|| block["id"].as_str()).or_else(|| block["type"].as_str()).unwrap_or_default().to_string()
                })
                .collect();
            (message["role"].as_str().unwrap().to_string(), labels)
        })
        .collect()
}

fn turn(role: &str, labels: &[&str]) -> (String, Vec<String>) {
    (role.to_string(), labels.iter().map(ToString::to_string).collect())
}

/// Every `tool_use_id` sent, in order.
fn result_ids(messages: &[Value]) -> Vec<String> {
    messages.iter().flat_map(blocks).filter_map(|block| block["tool_use_id"].as_str().map(str::to_string)).collect()
}

fn signatures(messages: &[Value]) -> Vec<String> {
    messages.iter().flat_map(blocks).filter_map(|block| block["signature"].as_str().map(str::to_string)).collect()
}

#[derive(Debug, db::FromRow)]
struct Row {
    id: String,
    participant_type: Option<String>,
    participant_id: Option<i64>,
    content: String,
    steps: String,
    meta: String,
    status: String,
}

const ROW_COLUMNS: [&str; 7] = ["id", "participant_type", "participant_id", "content", "steps", "meta", "status"];

impl Row {
    fn steps(&self) -> Vec<Value> {
        serde_json::from_str::<Value>(&self.steps).unwrap().as_array().cloned().unwrap()
    }

    /// The tool calls of step `index`.
    fn calls(&self, index: usize) -> Vec<Map<String, Value>> {
        self.steps()[index]["tool_calls"].as_array().unwrap().iter().map(|c| c.as_object().cloned().unwrap()).collect()
    }

    /// The tool calls of step `index`, by id.
    fn call(&self, index: usize, id: &str) -> Map<String, Value> {
        self.calls(index).into_iter().find(|c| c["id"] == id).unwrap_or_else(|| panic!("no tool call {id}"))
    }

    fn meta(&self) -> Value {
        serde_json::from_str(&self.meta).unwrap()
    }
}

/// The conversation's assistant rows, newest first.
async fn assistant_rows(conversation_id: &str) -> Vec<Row> {
    db::table(MESSAGES)
        .select(ROW_COLUMNS)
        .filter(col("conversation_id").eq(conversation_id.to_string()) & col("role").eq("assistant"))
        .order_by(col("id").desc())
        .get()
        .await
        .unwrap()
}

async fn latest_assistant_row(conversation_id: &str) -> Row {
    assistant_rows(conversation_id).await.into_iter().next().expect("an assistant row")
}

async fn all_rows(conversation_id: &str) -> Vec<Row> {
    db::table(MESSAGES).select(ROW_COLUMNS).filter(col("conversation_id").eq(conversation_id.to_string())).get().await.unwrap()
}

fn pending_ids(pending: &[laravel_ai_rs::approvals::PendingApproval]) -> Vec<&str> {
    pending.iter().map(|p| p.id.as_str()).collect()
}

fn approve(id: &str) -> Decisions {
    Decisions::new([(id, true)]).unwrap()
}

#[laravel::test(app = app)]
async fn a_remembered_agent_pauses_for_approval_persists_the_tool_use_and_resumes_from_history_when_approved(_app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence().push(gated_call("msg_tool_1", "toolu_1")).push(text("msg_2", "The number is 72019.")),
    );

    let paused = RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").provider("anthropic").await.unwrap();

    assert!(paused.has_pending_approvals());
    assert_eq!(pending_ids(&paused.pending_approvals), ["toolu_1"]);
    let conversation_id = paused.conversation_id.clone().expect("a conversation");

    let row = latest_assistant_row(&conversation_id).await;
    assert_eq!(row.steps().len(), 1);
    let calls = row.calls(0);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["id"], "toolu_1");
    assert!(!calls[0].contains_key("result"));

    let resumed = RememberingApprovableAgent::default()
        .continue_conversation(conversation_id, Some(user()))
        .prompt(approve("toolu_1"))
        .provider("anthropic")
        .await
        .unwrap();

    assert!(!resumed.has_pending_approvals());
    assert_eq!(resumed.text, "The number is 72019.");
    assert_eq!(resumed.tool_results.len(), 1);
    assert_eq!(resumed.tool_results[0].result, json!("72019"));
}

#[laravel::test(app = app)]
async fn an_ownerless_remembered_agent_pauses_for_approval_and_resumes_without_a_participant(_app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence().push(gated_call("msg_tool_1", "toolu_1")).push(text("msg_2", "The number is 72019.")),
    );

    let paused = RememberingApprovableAgent::default().prompt("Generate a number").provider("anthropic").await.unwrap();

    assert!(paused.has_pending_approvals());
    assert_eq!(pending_ids(&paused.pending_approvals), ["toolu_1"]);
    assert!(paused.conversation_participant.is_none());
    let conversation_id = paused.conversation_id.clone().expect("a conversation");

    let row = latest_assistant_row(&conversation_id).await;
    assert_eq!(row.participant_type, None);
    assert_eq!(row.participant_id, None);
    assert_eq!(row.steps().len(), 1);
    let calls = row.calls(0);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["id"], "toolu_1");
    assert!(!calls[0].contains_key("result"));

    let resumed = RememberingApprovableAgent::default()
        .continue_conversation(conversation_id, None)
        .prompt(approve("toolu_1"))
        .provider("anthropic")
        .await
        .unwrap();

    assert!(!resumed.has_pending_approvals());
    assert_eq!(resumed.text, "The number is 72019.");
    assert_eq!(resumed.tool_results.len(), 1);
    assert_eq!(resumed.tool_results[0].result, json!("72019"));
}

#[laravel::test(app = app)]
async fn a_resume_settles_the_paused_turn_and_runs_the_tool_once_whoever_resumes_it(_app: Application) {
    for (case, resumer) in [("another participant", Some(Participant::new("stdClass", 2))), ("no participant", None)] {
        ApprovableNumberGenerator::reset();
        let _http = client::fake().with(
            "api.anthropic.com/*",
            client::sequence().push(gated_call("msg_tool_1", "toolu_1")).push(text("msg_2", "The number is 72019.")),
        );

        let paused = RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").provider("anthropic").await.unwrap();
        let conversation_id = paused.conversation_id.clone().unwrap();

        let resumed = RememberingApprovableAgent::default()
            .continue_conversation(conversation_id.clone(), resumer)
            .prompt(approve("toolu_1"))
            .provider("anthropic")
            .await
            .unwrap();

        assert_eq!(resumed.text, "The number is 72019.", "{case}");
        assert_eq!(ApprovableNumberGenerator::invocations(), 1, "{case}");
        assert!(store().pending_approvals_for(&conversation_id).await.unwrap().is_empty(), "{case}");
    }
}

#[laravel::test(app = app)]
async fn a_resumed_approval_replays_the_paused_turn_replay_blocks(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(message(
                "msg_tool_1",
                json!([thinking_block("Deciding whether to call the tool.", "signature-1"), tool_use_block("toolu_1", "ApprovableNumberGenerator")]),
                "tool_use",
            ))
            .push(text("msg_2", "The number is 72019.")),
    );

    let paused = RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").provider("anthropic").await.unwrap();
    assert!(paused.has_pending_approvals());

    RememberingApprovableAgent::default()
        .continue_conversation(paused.conversation_id.clone().unwrap(), Some(user()))
        .prompt(approve("toolu_1"))
        .provider("anthropic")
        .await
        .unwrap();

    let messages = last_messages(&http);
    let assistant = messages.iter().find(|m| m["role"] == "assistant").expect("an assistant turn");
    let content = blocks(assistant);

    assert_eq!(content[0]["type"], "thinking");
    assert_eq!(content[0]["signature"], "signature-1");
    assert_eq!(content.iter().find(|b| b["type"] == "tool_use").unwrap()["id"], "toolu_1");
}

#[laravel::test(app = app)]
async fn a_resume_after_a_multi_step_pause_replays_each_step_with_its_own_signed_thinking_and_answers_its_tool_use(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(message(
                "msg",
                json!([thinking_block("First the fixed number.", "signature-1"), tool_use_block("toolu_1", "FixedNumberGenerator")]),
                "tool_use",
            ))
            .push(message(
                "msg",
                json!([thinking_block("Now the gated number.", "signature-2"), tool_use_block("toolu_2", "ApprovableNumberGenerator")]),
                "tool_use",
            ))
            .push(text("msg", "Both numbers are 72019.")),
    );

    let paused =
        RememberingMultiStepApprovableAgent::default().for_user(user()).prompt("Generate both numbers").provider("anthropic").await.unwrap();

    assert_eq!(pending_ids(&paused.pending_approvals), ["toolu_2"]);

    let resumed = RememberingMultiStepApprovableAgent::default()
        .continue_conversation(paused.conversation_id.clone().unwrap(), Some(user()))
        .prompt(approve("toolu_2"))
        .provider("anthropic")
        .await
        .unwrap();

    let messages = last_messages(&http);

    assert_eq!(resumed.text, "Both numbers are 72019.");
    assert_eq!(
        turns(&messages),
        vec![
            turn("user", &["text"]),
            turn("assistant", &["thinking", "toolu_1"]),
            turn("user", &["toolu_1"]),
            turn("assistant", &["thinking", "toolu_2"]),
            turn("user", &["toolu_2"]),
        ]
    );
    assert_eq!(signatures(&messages), ["signature-1", "signature-2"]);
}

#[laravel::test(app = app)]
async fn a_second_resume_replays_a_mixed_batch_in_the_order_the_first_resume_sent_it(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(message(
                "msg",
                json!([
                    thinking_block("Both numbers at once.", "signature-1"),
                    tool_use_block("toolu_gated", "ApprovableNumberGenerator"),
                    tool_use_block("toolu_fixed", "FixedNumberGenerator"),
                ]),
                "tool_use",
            ))
            .push(message(
                "msg",
                json!([thinking_block("One more gated number.", "signature-2"), tool_use_block("toolu_gated_again", "ApprovableNumberGenerator")]),
                "tool_use",
            ))
            .push(text("msg", "All three are 72019.")),
    );

    let paused =
        RememberingMultiStepApprovableAgent::default().for_user(user()).prompt("Generate the numbers").provider("anthropic").await.unwrap();
    let conversation_id = paused.conversation_id.clone().unwrap();

    let paused_again = RememberingMultiStepApprovableAgent::default()
        .continue_conversation(conversation_id.clone(), Some(user()))
        .prompt(approve("toolu_gated"))
        .provider("anthropic")
        .await
        .unwrap();

    RememberingMultiStepApprovableAgent::default()
        .continue_conversation(conversation_id, Some(user()))
        .prompt(approve("toolu_gated_again"))
        .provider("anthropic")
        .await
        .unwrap();

    assert_eq!(pending_ids(&paused_again.pending_approvals), ["toolu_gated_again"]);
    assert_eq!(result_ids(&sent_messages(&http, 1)), ["toolu_gated", "toolu_fixed"]);
    assert_eq!(result_ids(&sent_messages(&http, 2)), ["toolu_gated", "toolu_fixed", "toolu_gated_again"]);
}

#[laravel::test(app = app)]
async fn a_streamed_multi_step_pause_stores_every_step_so_the_resume_replays_each_one_with_its_own_blocks(_app: Application) {
    let message_start = |id: &str| {
        json!({"type": "message_start", "message": {"id": id, "model": "claude-sonnet-4-6", "role": "assistant", "content": [], "usage": {"input_tokens": 10, "output_tokens": 0}}})
    };
    let step = |signature: &str, tool_id: &str, tool_name: &str| {
        sse_response(&[
            message_start("msg_1"),
            content_block_start(0, json!({"type": "thinking", "thinking": ""})),
            content_block_delta(0, json!({"type": "thinking_delta", "thinking": "Deciding."})),
            content_block_delta(0, json!({"type": "signature_delta", "signature": signature})),
            content_block_stop(0),
            content_block_start(1, json!({"type": "tool_use", "id": tool_id, "name": tool_name, "input": {}})),
            content_block_delta(1, json!({"type": "input_json_delta", "partial_json": "{}"})),
            content_block_stop(1),
            message_delta("tool_use", 5, None),
        ])
    };
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(step("signature-1", "toolu_1", "FixedNumberGenerator"))
            .push(step("signature-2", "toolu_2", "ApprovableNumberGenerator"))
            .push(sse_response(&[
                message_start("msg_2"),
                content_block_start(0, json!({"type": "text", "text": ""})),
                content_block_delta(0, json!({"type": "text_delta", "text": "Both numbers are 72019."})),
                content_block_stop(0),
                message_delta("end_turn", 5, None),
            ])),
    );

    let mut paused =
        RememberingMultiStepApprovableAgent::default().for_user(user()).stream("Generate both numbers").provider("anthropic").await.unwrap();
    paused.collect_events().await.unwrap();
    let conversation_id = paused.conversation_id.clone().unwrap();

    let row = latest_assistant_row(&conversation_id).await;
    let steps = row.steps();
    assert_eq!(steps.len(), 2);
    assert_eq!(row.calls(0).len(), 1);
    assert_eq!(row.calls(0)[0]["id"], "toolu_1");
    assert_eq!(row.calls(1).len(), 1);
    assert_eq!(row.calls(1)[0]["id"], "toolu_2");
    assert_eq!(steps[0]["replay_blocks"][0]["signature"], "signature-1");
    assert_eq!(steps[1]["replay_blocks"][0]["signature"], "signature-2");

    let mut resumed = RememberingMultiStepApprovableAgent::default()
        .continue_conversation(conversation_id, Some(user()))
        .stream(approve("toolu_2"))
        .provider("anthropic")
        .await
        .unwrap();
    resumed.collect_events().await.unwrap();

    assert_eq!(
        turns(&last_messages(&http)),
        vec![
            turn("user", &["text"]),
            turn("assistant", &["thinking", "toolu_1"]),
            turn("user", &["toolu_1"]),
            turn("assistant", &["thinking", "toolu_2"]),
            turn("user", &["toolu_2"]),
        ]
    );
}

#[laravel::test(app = app)]
async fn a_resume_on_a_different_provider_falls_back_to_the_generic_mapping_instead_of_replaying_foreign_blocks(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(message(
                "msg_tool_1",
                json!([thinking_block("Deciding whether to call the tool.", "signature-1"), tool_use_block("toolu_1", "ApprovableNumberGenerator")]),
                "tool_use",
            ))
            .push(text("msg_2", "The number is 72019.")),
    );

    let paused = RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").provider("anthropic").await.unwrap();
    assert!(paused.has_pending_approvals());
    let conversation_id = paused.conversation_id.clone().unwrap();

    // Rewrite the paused row as if the pause had happened on a failover provider...
    for row in assistant_rows(&conversation_id).await {
        let mut meta = row.meta();
        meta["provider"] = json!("openai");
        db::table(MESSAGES).filter(col("id").eq(row.id.clone())).update(values! { meta: meta.to_string() }).await.unwrap();
    }

    RememberingApprovableAgent::default()
        .continue_conversation(conversation_id, Some(user()))
        .prompt(approve("toolu_1"))
        .provider("anthropic")
        .await
        .unwrap();

    let messages = last_messages(&http);
    let assistant = messages.iter().find(|m| m["role"] == "assistant").expect("an assistant turn");
    let content = blocks(assistant);

    assert!(!content.iter().any(|b| b["type"] == "thinking"));
    assert_eq!(content.iter().find(|b| b["type"] == "tool_use").unwrap()["id"], "toolu_1");
}

#[laravel::test(app = app)]
async fn a_resume_that_pauses_again_can_itself_be_resumed(_app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(gated_call("msg_tool_1", "toolu_1"))
            .push(gated_call("msg_tool_2", "toolu_2"))
            .push(text("msg_3", "Both numbers generated.")),
    );

    let paused = RememberingApprovableAgent::default().for_user(user()).prompt("Generate two numbers").provider("anthropic").await.unwrap();
    let conversation_id = paused.conversation_id.clone().unwrap();

    let paused_again = RememberingApprovableAgent::default()
        .continue_conversation(conversation_id.clone(), Some(user()))
        .prompt(approve("toolu_1"))
        .provider("anthropic")
        .await
        .unwrap();

    assert!(paused_again.has_pending_approvals());
    assert_eq!(paused_again.pending_approvals[0].id, "toolu_2");

    let resumed = RememberingApprovableAgent::default()
        .continue_conversation(conversation_id, Some(user()))
        .prompt(approve("toolu_2"))
        .provider("anthropic")
        .await
        .unwrap();

    assert!(!resumed.has_pending_approvals());
    assert_eq!(resumed.text, "Both numbers generated.");
}

#[laravel::test(app = app)]
async fn a_plain_prompt_after_an_abandoned_pause_settles_the_dangling_tool_call(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(gated_call("msg_tool_1", "toolu_1"))
            .push(text("msg_2", "Hi there."))
            .push(text("msg_3", "Hi again.")),
    );

    let paused = RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").provider("anthropic").await.unwrap();
    assert!(paused.has_pending_approvals());
    let conversation_id = paused.conversation_id.clone().unwrap();

    let reply = RememberingApprovableAgent::default()
        .continue_conversation(conversation_id.clone(), Some(user()))
        .prompt("Never mind, just say hi")
        .provider("anthropic")
        .await
        .unwrap();

    assert_eq!(reply.text, "Hi there.");

    let tool_results: Vec<Value> = last_messages(&http).iter().flat_map(blocks).filter(|b| b["type"] == "tool_result").collect();
    assert_eq!(tool_results.len(), 1);
    assert_eq!(tool_results[0]["tool_use_id"], "toolu_1");

    RememberingApprovableAgent::default()
        .continue_conversation(conversation_id, Some(user()))
        .prompt("Say hi once more")
        .provider("anthropic")
        .await
        .unwrap();

    let messages = last_messages(&http);
    let tool_use_index = messages
        .iter()
        .position(|m| blocks(m).iter().any(|b| b["type"] == "tool_use" && b["id"] == "toolu_1"))
        .expect("the tool_use is replayed");
    let answering: Vec<String> = messages
        .get(tool_use_index + 1)
        .map(blocks)
        .unwrap_or_default()
        .iter()
        .filter(|b| b["type"] == "tool_result")
        .map(|b| b["tool_use_id"].as_str().unwrap().to_string())
        .collect();

    assert_eq!(answering, ["toolu_1"]);
}

#[laravel::test(app = app)]
async fn a_streamed_resume_with_mismatched_decisions_throws_before_the_stream_begins_and_releases_the_claim(_app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence().push(gated_call("msg_tool_1", "toolu_1")).push(text("msg_2", "The number is 72019.")),
    );

    let paused = RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").provider("anthropic").await.unwrap();
    let conversation_id = paused.conversation_id.clone().unwrap();

    let mismatch = RememberingApprovableAgent::default()
        .continue_conversation(conversation_id.clone(), Some(user()))
        .stream(approve("bogus-id"))
        .provider("anthropic")
        .await;
    assert!(matches!(mismatch, Err(Error::ApprovalMismatch { .. })));

    let resumed = RememberingApprovableAgent::default()
        .continue_conversation(conversation_id, Some(user()))
        .prompt(approve("toolu_1"))
        .provider("anthropic")
        .await
        .unwrap();

    assert_eq!(resumed.text, "The number is 72019.");
}

#[laravel::test(app = app)]
async fn a_valid_streamed_resume_checks_a_gated_tool_call_for_approval_exactly_once(_app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence().push(gated_call("msg_tool_1", "toolu_1")).push(text("msg_2", "The number is 72019.")),
    );

    let paused = RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").provider("anthropic").await.unwrap();

    ApprovableNumberGenerator::reset();

    let mut response = RememberingApprovableAgent::default()
        .continue_conversation(paused.conversation_id.clone().unwrap(), Some(user()))
        .stream(approve("toolu_1"))
        .provider("anthropic")
        .await
        .unwrap();
    response.collect_events().await.unwrap();

    assert_eq!(ApprovableNumberGenerator::approval_checks(), 1);
}

#[laravel::test(app = failover_app)]
async fn a_resume_does_not_fail_over_to_another_provider_and_re_run_the_approved_tool(_app: Application) {
    ApprovableNumberGenerator::reset();
    let _http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence().push(gated_call("msg_tool_1", "toolu_1")).push(failed(429)).push(failed(429)),
    );

    let paused =
        RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").provider(["primary", "backup"]).await.unwrap();

    let result = RememberingApprovableAgent::default()
        .continue_conversation(paused.conversation_id.clone().unwrap(), Some(user()))
        .prompt(approve("toolu_1"))
        .provider(["primary", "backup"])
        .await;

    assert!(matches!(result, Err(Error::RateLimited(_))), "{result:?}");
    assert_eq!(ApprovableNumberGenerator::invocations(), 1);
}

#[laravel::test(app = app)]
async fn a_successful_resume_records_the_approved_result_exactly_once_across_history(_app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence().push(gated_call("msg_tool_1", "toolu_1")).push(text("msg_2", "The number is 72019.")),
    );

    let paused = RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").provider("anthropic").await.unwrap();
    let conversation_id = paused.conversation_id.clone().unwrap();

    RememberingApprovableAgent::default()
        .continue_conversation(conversation_id.clone(), Some(user()))
        .prompt(approve("toolu_1"))
        .provider("anthropic")
        .await
        .unwrap();

    let recorded = all_rows(&conversation_id)
        .await
        .iter()
        .flat_map(|row| serde_json::from_str::<Vec<Value>>(&row.steps).unwrap())
        .flat_map(|step| step["tool_calls"].as_array().cloned().unwrap_or_default())
        .filter(|call| call.get("result").is_some() && call["id"] == "toolu_1")
        .count();

    assert_eq!(recorded, 1);
}

#[laravel::test(app = app)]
async fn a_rejected_resume_stores_and_rehydrates_the_tool_result_as_denied(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", gated_call("msg_tool_1", "toolu_1"));

    let paused = RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").provider("anthropic").await.unwrap();
    let conversation_id = paused.conversation_id.clone().unwrap();

    let rejected = RememberingApprovableAgent::default()
        .continue_conversation(conversation_id.clone(), Some(user()))
        .prompt(Decisions::new([("toolu_1", false)]).unwrap())
        .provider("anthropic")
        .await
        .unwrap();

    assert!(!rejected.has_pending_approvals());

    let row = latest_assistant_row(&conversation_id).await;
    let calls = row.calls(0);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["denied"], true);

    let messages = store().latest_conversation_messages(&conversation_id, 10).await.unwrap();
    let tool_results = messages
        .iter()
        .find_map(|m| match m {
            Message::ToolResult(r) => Some(r),
            _ => None,
        })
        .expect("a tool result message");

    assert!(tool_results.tool_results[0].denied);
}

#[laravel::test(app = app)]
async fn a_rejected_resume_of_a_structured_agent_returns_a_structured_response(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", gated_call("msg_tool_1", "toolu_1"));

    let paused =
        RememberingStructuredApprovableAgent::default().for_user(user()).prompt("Generate a number").provider("anthropic").await.unwrap();

    let rejected = RememberingStructuredApprovableAgent::default()
        .continue_conversation(paused.conversation_id.clone().unwrap(), Some(user()))
        .prompt(Decisions::new([("toolu_1", false)]).unwrap())
        .provider("anthropic")
        .await
        .unwrap();

    // PHP's StructuredAgentResponse with `structured === []`...
    assert_eq!(rejected.structured, Some(json!({})));
}

#[laravel::test(app = app)]
async fn a_wildcard_rejection_resume_records_the_denial_once_on_the_paused_row(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", gated_call("msg_tool_1", "toolu_1"));

    let paused = RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").provider("anthropic").await.unwrap();
    let conversation_id = paused.conversation_id.clone().unwrap();

    RememberingApprovableAgent::default()
        .continue_conversation(conversation_id.clone(), Some(user()))
        .prompt(Decisions::new([("*", false)]).unwrap())
        .provider("anthropic")
        .await
        .unwrap();

    let rows = assistant_rows(&conversation_id).await;
    assert_eq!(rows.len(), 1);
    let calls = rows[0].calls(0);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["id"], "toolu_1");
    assert_eq!(calls[0]["denied"], true);

    let messages = store().latest_conversation_messages(&conversation_id, 10).await.unwrap();
    assert_eq!(messages.iter().filter(|m| matches!(m, Message::ToolResult(_))).count(), 1);
}

#[laravel::test(app = app)]
async fn a_resume_that_fails_after_the_tool_runs_does_not_re_execute_the_tool_on_retry(_app: Application) {
    ApprovableNumberGenerator::reset();
    let _http = client::fake().with("api.anthropic.com/*", client::sequence().push(gated_call("msg_tool_1", "toolu_1")).push(failed(500)));

    let paused = RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").provider("anthropic").await.unwrap();
    let conversation_id = paused.conversation_id.clone().unwrap();

    let failed = RememberingApprovableAgent::default()
        .continue_conversation(conversation_id.clone(), Some(user()))
        .prompt(approve("toolu_1"))
        .provider("anthropic")
        .await;
    assert!(failed.is_err());
    assert_eq!(ApprovableNumberGenerator::invocations(), 1);

    let retried = RememberingApprovableAgent::default()
        .continue_conversation(conversation_id, Some(user()))
        .prompt(approve("toolu_1"))
        .provider("anthropic")
        .await;
    assert!(matches!(retried, Err(Error::ApprovalMismatch { .. })), "{retried:?}");
    assert_eq!(ApprovableNumberGenerator::invocations(), 1);
}

#[laravel::test(app = app)]
async fn a_resume_folds_its_result_and_reply_into_the_paused_row_instead_of_writing_a_newer_one(_app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(message(
                "msg_tool_1",
                json!([tool_use_block("toolu_1", "ApprovableNumberGenerator"), tool_use_block("toolu_2", "ApprovableNumberGenerator")]),
                "tool_use",
            ))
            .push(text("msg_2", "The number is 72019.")),
    );

    let paused = RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").provider("anthropic").await.unwrap();
    let conversation_id = paused.conversation_id.clone().unwrap();

    assert_eq!(pending_ids(&store().pending_approvals_for(&conversation_id).await.unwrap()), ["toolu_1", "toolu_2"]);

    let paused_row_id = latest_assistant_row(&conversation_id).await.id;

    RememberingApprovableAgent::default()
        .continue_conversation(conversation_id.clone(), Some(user()))
        .prompt(Decisions::new([("toolu_1", true), ("toolu_2", true)]).unwrap())
        .provider("anthropic")
        .await
        .unwrap();

    let rows = all_rows(&conversation_id).await;
    let paused_row = rows.iter().find(|r| r.id == paused_row_id).unwrap();
    let newer_rows = rows.iter().filter(|r| r.id > paused_row_id).count();

    assert_eq!(newer_rows, 0);
    assert_eq!(paused_row.content, "The number is 72019.");
    assert_eq!(paused_row.steps().len(), 2);
    assert!(store().pending_approvals_for(&conversation_id).await.unwrap().is_empty());
}

#[laravel::test(app = app)]
async fn a_completed_two_step_turn_replays_step_by_step_on_the_next_prompt(_app: Application) {
    let tool_use = |id: &str, text: &str| {
        message(&format!("msg_{id}"), json!([{"type": "text", "text": text}, tool_use_block(id, "FixedNumberGenerator")]), "tool_use")
    };
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(tool_use("toolu_1", "First number"))
            .push(tool_use("toolu_2", "Second number"))
            .push(text("msg_text", "The numbers are 72019 and 72019."))
            .push(text("msg_text", "Yes, both.")),
    );

    let first = RememberingToolUsingAgent::default().for_user(user()).prompt("Generate two numbers").provider("anthropic").await.unwrap();

    RememberingToolUsingAgent::default()
        .continue_conversation(first.conversation_id.clone().unwrap(), Some(user()))
        .prompt("Are you sure?")
        .provider("anthropic")
        .await
        .unwrap();

    let history = last_messages(&http);
    assert_eq!(history.len(), 7);

    let roles: Vec<&str> = history.iter().map(|m| m["role"].as_str().unwrap()).collect();
    assert_eq!(roles, ["user", "assistant", "user", "assistant", "user", "assistant", "user"]);

    let assistant_step = |message: &Value, text: &str, id: &str| {
        let content = blocks(message);
        assert_eq!(content.len(), 2);
        assert_eq!((content[0]["type"].as_str(), content[0]["text"].as_str()), (Some("text"), Some(text)));
        assert_eq!((content[1]["type"].as_str(), content[1]["id"].as_str()), (Some("tool_use"), Some(id)));
    };
    let answer = |message: &Value, id: &str| {
        let content = blocks(message);
        assert_eq!(content.len(), 1);
        assert_eq!((content[0]["type"].as_str(), content[0]["tool_use_id"].as_str()), (Some("tool_result"), Some(id)));
    };
    let texts = |message: &Value, text: &str| {
        for block in blocks(message) {
            assert_eq!((block["type"].as_str(), block["text"].as_str()), (Some("text"), Some(text)));
        }
    };

    assistant_step(&history[1], "First number", "toolu_1");
    answer(&history[2], "toolu_1");
    assistant_step(&history[3], "Second number", "toolu_2");
    answer(&history[4], "toolu_2");
    texts(&history[5], "The numbers are 72019 and 72019.");
    texts(&history[6], "Are you sure?");
}

#[laravel::test(app = app)]
async fn a_turn_that_pauses_twice_replays_every_step_of_the_turn_with_its_replay_blocks_on_the_second_resume(_app: Application) {
    let gated = |signature: &str, id: &str| {
        message(&format!("msg_{id}"), json!([thinking_block("Deciding.", signature), tool_use_block(id, "ApprovableNumberGenerator")]), "tool_use")
    };
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(gated("signature-1", "toolu_1"))
            .push(gated("signature-2", "toolu_2"))
            .push(text("msg_text", "Both numbers are 72019.")),
    );

    let first =
        RememberingMultiStepApprovableAgent::default().for_user(user()).prompt("Generate two gated numbers").provider("anthropic").await.unwrap();
    let conversation_id = first.conversation_id.clone().unwrap();

    let second = RememberingMultiStepApprovableAgent::default()
        .continue_conversation(conversation_id.clone(), Some(user()))
        .prompt(approve("toolu_1"))
        .provider("anthropic")
        .await
        .unwrap();

    assert_eq!(pending_ids(&first.pending_approvals), ["toolu_1"]);
    assert_eq!(pending_ids(&second.pending_approvals), ["toolu_2"]);

    RememberingMultiStepApprovableAgent::default()
        .continue_conversation(conversation_id, Some(user()))
        .prompt(approve("toolu_2"))
        .provider("anthropic")
        .await
        .unwrap();

    let history = last_messages(&http);
    assert_eq!(history.len(), 5);

    let roles: Vec<&str> = history.iter().map(|m| m["role"].as_str().unwrap()).collect();
    assert_eq!(roles, ["user", "assistant", "user", "assistant", "user"]);
    for (index, signature, id) in [(1, "signature-1", "toolu_1"), (3, "signature-2", "toolu_2")] {
        let first_block = &blocks(&history[index])[0];
        assert_eq!((first_block["type"].as_str(), first_block["signature"].as_str()), (Some("thinking"), Some(signature)));
        for block in blocks(&history[index + 1]) {
            assert_eq!((block["type"].as_str(), block["tool_use_id"].as_str()), (Some("tool_result"), Some(id)));
        }
    }
}

#[laravel::test(app = app)]
async fn a_plain_call_sharing_a_step_with_a_gated_call_runs_at_the_pause_and_both_results_land_on_the_paused_row(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(message(
                "msg_1",
                json!([tool_use_block("toolu_plain", "FixedNumberGenerator"), tool_use_block("toolu_gated", "ApprovableNumberGenerator")]),
                "tool_use",
            ))
            .push(text("msg_2", "Both done.")),
    );

    let paused = RememberingMultiStepApprovableAgent::default().for_user(user()).prompt("Go").provider("anthropic").await.unwrap();
    let conversation_id = paused.conversation_id.clone().unwrap();

    let row = latest_assistant_row(&conversation_id).await;
    let plain = row.call(0, "toolu_plain");
    let gated = row.call(0, "toolu_gated");
    assert!(plain.contains_key("result") && !plain.contains_key("approval_reason"));
    assert!(gated.contains_key("approval_reason") && !gated.contains_key("result"));
    assert_eq!(pending_ids(&store().pending_approvals_for(&conversation_id).await.unwrap()), ["toolu_gated"]);

    RememberingMultiStepApprovableAgent::default()
        .continue_conversation(conversation_id.clone(), Some(user()))
        .prompt(approve("toolu_gated"))
        .provider("anthropic")
        .await
        .unwrap();

    let sent_result_ids: Vec<String> = last_messages(&http)
        .iter()
        .flat_map(blocks)
        .filter(|b| b["type"] == "tool_result")
        .map(|b| b["tool_use_id"].as_str().unwrap().to_string())
        .collect();

    let rows = assistant_rows(&conversation_id).await;
    assert_eq!(rows.len(), 1);

    assert_eq!(sent_result_ids, ["toolu_plain", "toolu_gated"]);
    assert!(rows[0].call(0, "toolu_gated").contains_key("result"));
    assert!(store().pending_approvals_for(&conversation_id).await.unwrap().is_empty());
}

#[laravel::test(app = app)]
async fn a_resume_that_dies_after_a_step_fails_the_row_it_paused_on_instead_of_writing_a_newer_one(_app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(gated_call("msg_tool_1", "toolu_1"))
            .push(message("msg_tool_2", json!([tool_use_block("toolu_2", "FixedNumberGenerator")]), "tool_use"))
            .push(failed(500))
            .push(failed(500))
            .push(failed(500)),
    );

    let paused = RememberingMultiStepApprovableAgent::default().for_user(user()).prompt("Generate a number").provider("anthropic").await.unwrap();
    let conversation_id = paused.conversation_id.clone().unwrap();
    let paused_row_id = latest_assistant_row(&conversation_id).await.id;

    let result = RememberingMultiStepApprovableAgent::default()
        .continue_conversation(conversation_id.clone(), Some(user()))
        .prompt(approve("toolu_1"))
        .provider("anthropic")
        .await;
    assert!(result.is_err());

    let rows = assistant_rows(&conversation_id).await;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].id, paused_row_id);
    assert_eq!(rows[0].status, "failed");
    assert_eq!(rows[0].steps().len(), 2);
    let first = &rows[0].calls(0)[0];
    assert_eq!((first["id"].as_str(), first["result"].as_str()), (Some("toolu_1"), Some("72019")));
    let second = &rows[0].calls(1)[0];
    assert_eq!((second["id"].as_str(), second["result"].as_str()), (Some("toolu_2"), Some("72019")));
}

#[laravel::test(app = app)]
async fn a_resume_that_dies_before_its_first_step_still_fails_the_row_its_approval_was_written_to(_app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(gated_call("msg_tool_1", "toolu_1"))
            .push(failed(500))
            .push(failed(500))
            .push(failed(500))
            .push(failed(500)),
    );

    let paused = RememberingMultiStepApprovableAgent::default().for_user(user()).prompt("Generate a number").provider("anthropic").await.unwrap();
    let conversation_id = paused.conversation_id.clone().unwrap();

    let result = RememberingMultiStepApprovableAgent::default()
        .continue_conversation(conversation_id.clone(), Some(user()))
        .prompt(approve("toolu_1"))
        .provider("anthropic")
        .await;
    assert!(result.is_err());

    let rows = assistant_rows(&conversation_id).await;
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].status, "failed");
    assert!(rows[0].meta()["error"].as_str().is_some_and(|e| !e.is_empty()));
    assert_eq!(rows[0].steps().len(), 1);
    let first = &rows[0].calls(0)[0];
    assert_eq!((first["id"].as_str(), first["result"].as_str()), (Some("toolu_1"), Some("72019")));
}

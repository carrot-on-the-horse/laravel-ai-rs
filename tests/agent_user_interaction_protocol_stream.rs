//! Port of tests/Feature/AgentUserInteractionProtocolStreamTest.php.
//!
//! PHP's `Exceptions::fake()` is an application that records what it reports; each test looks
//! for its own error's message. PHP's closure streams are lists of events ending in an error.
//!
//! Skipped:
//! - "an unknown citation type is skipped instead of ending the run": Rust citations are only
//!   `UrlCitation`, so there is no unknown citation type to stream.
//! - "the thread id adopts a conversation id surfaced after streaming begins": a Rust stream
//!   can't reach the response that owns it, so nothing can place the response in a conversation
//!   from inside its own stream.

mod common;

use std::sync::Arc;

use common::agents::{MultiStepToolAgent, RememberingApprovableAgent, RememberingAssistantAgent};
use common::conversation_store::FakeConversationStore;
use common::protocol::*;
use laravel::foundation::Application;
use laravel::http::IntoResponse;
use laravel::http::client::{self, FakeResponse};
use laravel_ai_rs::approvals::{Decisions, PendingApproval};
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::conversations::{ConversationStore, DatabaseConversationStore, Participant, ParticipantKey, RemembersConversations, use_store};
use laravel_ai_rs::gateway::fake::FakeResponse as FakeAgentResponse;
use laravel_ai_rs::messages::{Message, UserMessage};
use laravel_ai_rs::prompt::AgentPrompt;
use laravel_ai_rs::responses::AgentResponse;
use laravel_ai_rs::responses::data::{self, TextUsage};
use laravel_ai_rs::streaming::events::StreamEvent;
use laravel_ai_rs::streaming::AgentUserInteractionProtocol;
use laravel_ai_rs::{Error, Promptable};
use serde_json::{Map, Value, json};

fn plain_app() -> Application {
    common::create()
}

fn database_app() -> Application {
    common::configure_with_database()
        .with_config(|config, _| config.section_mut::<AiConfig>().conversations.generate_title = false)
        .create()
}

/// A database application that records the errors it reports.
fn reporting_database_app() -> Application {
    common::configure_with_database()
        .with_config(|config, _| config.section_mut::<AiConfig>().conversations.generate_title = false)
        .with_errors(|errors, _| {
            errors.report_all(|error| REPORTED.lock().unwrap().push(error.to_string()));
        })
        .create()
}

fn user() -> Participant {
    Participant::new("stdClass", 1)
}

fn protocol() -> AgentUserInteractionProtocol {
    AgentUserInteractionProtocol::new(Some("thread-1".into()), Some("run-1".into()))
}

/// `agUiProtocolEvents($events)` with the default thread and run ids.
async fn events(events: Vec<StreamEvent>) -> Vec<Value> {
    protocol_parts(ok(events), protocol()).await
}

async fn events_of(items: Vec<Result<StreamEvent, Error>>) -> Vec<Value> {
    protocol_parts(items, protocol()).await
}

fn run_finished(reason: &str) -> Value {
    json!({
        "type": "RUN_FINISHED",
        "threadId": "thread-1",
        "runId": "run-1",
        "usage": [{"provider": "anthropic", "model": "claude-sonnet-4-6", "inputTokens": 0, "outputTokens": 0, "totalTokens": 0}],
        "metadata": {"finishReason": reason},
    })
}

fn none() -> TextUsage {
    TextUsage::default()
}

fn start() -> StreamEvent {
    stream_start("msg-1", "anthropic", "claude-sonnet-4-6")
}

fn approval_schema() -> Value {
    json!({"type": "object", "properties": {"approved": {"type": "boolean"}}, "required": ["approved"]})
}

#[tokio::test]
async fn a_text_stream_emits_run_step_and_text_message_events() {
    let events = events(vec![
        start(),
        text_start("event-1", "msg-1"),
        text_delta("event-2", "msg-1", "Hello."),
        text_end("event-3", "msg-1"),
        stream_end("event-4", "stop", none()),
    ])
    .await;

    assert_eq!(
        events,
        vec![
            json!({"type": "RUN_STARTED", "threadId": "thread-1", "runId": "run-1"}),
            json!({"type": "STEP_STARTED", "stepName": "1"}),
            json!({"type": "TEXT_MESSAGE_START", "messageId": "msg-1", "role": "assistant"}),
            json!({"type": "TEXT_MESSAGE_CONTENT", "messageId": "msg-1", "delta": "Hello."}),
            json!({"type": "TEXT_MESSAGE_END", "messageId": "msg-1"}),
            json!({"type": "STEP_FINISHED", "stepName": "1"}),
            run_finished("stop"),
        ]
    );
}

#[tokio::test]
async fn the_run_finished_event_carries_the_combined_usage_and_finish_reason() {
    let mut usage = usage(10, 5);
    usage.reasoning_tokens = Some(2);
    let events = events(vec![start(), stream_end("event-1", "length", usage)]).await;

    assert_eq!(
        events.last().unwrap(),
        &json!({
            "type": "RUN_FINISHED",
            "threadId": "thread-1",
            "runId": "run-1",
            "usage": [{
                "provider": "anthropic",
                "model": "claude-sonnet-4-6",
                "inputTokens": 10,
                "outputTokens": 5,
                "totalTokens": 15,
                "reasoningTokens": 2,
            }],
            "metadata": {"finishReason": "length"},
        })
    );
}

#[tokio::test]
async fn a_multi_step_run_combines_the_usage_of_every_step() {
    let events = events(vec![
        start(),
        stream_end("event-1", "tool_calls", usage(10, 5)),
        stream_start("msg-2", "anthropic", "claude-sonnet-4-6"),
        stream_end("event-2", "stop", usage(20, 7)),
    ])
    .await;

    let last = events.last().unwrap();
    assert_eq!(
        last["usage"][0],
        json!({"provider": "anthropic", "model": "claude-sonnet-4-6", "inputTokens": 30, "outputTokens": 12, "totalTokens": 42})
    );
    assert_eq!(last["metadata"], json!({"finishReason": "stop"}));
}

#[tokio::test]
async fn the_response_is_served_as_an_unbuffered_event_stream() {
    let response = response(Vec::new()).using_protocol(AgentUserInteractionProtocol::default()).into_response();

    assert_eq!(response.headers().get("content-type").unwrap(), "text/event-stream");
    assert!(response.headers().get("cache-control").unwrap().to_str().unwrap().contains("no-cache, no-transform"));
}

#[laravel::test(app = plain_app)]
async fn a_first_turn_stream_emits_the_thread_id_the_conversation_is_stored_under(_app: Application) {
    use_store(Arc::new(FakeConversationStore));
    RememberingAssistantAgent::fake(["Fake response"]);

    let agent = RememberingAssistantAgent::default().for_user(user());
    let conversation = agent.conversation.clone();

    let mut response = agent.stream("Hello").await.unwrap().using_protocol(AgentUserInteractionProtocol::default());
    let events = parts_of(&mut response).await;

    let current = conversation.current();
    assert!(current.is_some());
    assert_eq!(events[0]["threadId"], json!(current));
    assert_eq!(events.last().unwrap()["threadId"], json!(current));
}

#[laravel::test(app = plain_app)]
async fn a_remembered_stream_reports_the_assistant_row_it_wrote(_app: Application) {
    use_store(Arc::new(FakeConversationStore));
    RememberingAssistantAgent::fake(["Fake response"]);

    let mut response =
        RememberingAssistantAgent::default().for_user(user()).stream("Hello").await.unwrap().using_protocol(AgentUserInteractionProtocol::default());
    let events = parts_of(&mut response).await;
    let finished = events.last().unwrap();

    assert!(response.assistant_message_id.is_some());
    assert_eq!(
        finished.as_object().unwrap().keys().collect::<Vec<_>>(),
        ["type", "threadId", "runId", "messageId", "userMessageId", "usage", "metadata"]
    );
    assert_eq!(finished["threadId"], json!(response.conversation_id));
    assert_eq!(finished["runId"], json!(response.invocation_id));
    assert_eq!(finished["messageId"], json!(response.assistant_message_id));
}

#[laravel::test(app = database_app)]
async fn a_stored_run_reports_the_row_it_wrote_for_the_prompt(_app: Application) {
    RememberingAssistantAgent::fake(["Fake response"]);

    let mut response =
        RememberingAssistantAgent::default().for_user(user()).stream("Hello").await.unwrap().using_protocol(AgentUserInteractionProtocol::default());
    let events = parts_of(&mut response).await;

    assert!(response.user_message_id.is_some());
    assert_eq!(events.last().unwrap()["userMessageId"], json!(response.user_message_id));
    assert_ne!(response.user_message_id, response.assistant_message_id);
}

#[laravel::test(app = database_app)]
async fn a_stored_run_also_reports_its_message_ids_in_the_run_finished_metadata(_app: Application) {
    RememberingAssistantAgent::fake(["Fake response"]);

    let mut response =
        RememberingAssistantAgent::default().for_user(user()).stream("Hello").await.unwrap().using_protocol(AgentUserInteractionProtocol::default());
    let events = parts_of(&mut response).await;
    let finished = events.last().unwrap();

    assert_eq!(
        finished["metadata"],
        json!({"finishReason": "stop", "messageId": response.assistant_message_id, "userMessageId": response.user_message_id})
    );
    assert_eq!(finished["messageId"], json!(response.assistant_message_id));
    assert_eq!(finished["userMessageId"], json!(response.user_message_id));
}

#[tokio::test]
async fn a_stream_that_persists_nothing_omits_the_message_id() {
    let events = events(vec![
        text_start("event-1", "msg-1"),
        text_delta("event-2", "msg-1", "Hello"),
        text_end("event-3", "msg-1"),
        stream_end("event-4", "stop", none()),
    ])
    .await;

    let last = events.last().unwrap().as_object().unwrap();
    assert!(!last.contains_key("messageId"));
    assert!(!last.contains_key("userMessageId"));
}

#[laravel::test(app = plain_app)]
async fn an_ownerless_approval_stream_persists_the_thread_id_it_emits(_app: Application) {
    use_store(Arc::new(FakeConversationStore));
    RememberingApprovableAgent::fake([AgentResponse::fake_with_pending_approvals(vec![PendingApproval::new(
        "call-1",
        "ApprovableNumberGenerator",
        Map::new(),
        Some("Requires approval."),
    )])]);

    let agent = RememberingApprovableAgent::default();
    let conversation = agent.conversation.clone();
    let mut response = agent.stream("Generate a number").await.unwrap().using_protocol(AgentUserInteractionProtocol::default());
    let events = parts_of(&mut response).await;

    let current = json!(conversation.current());
    assert_eq!(events[0]["threadId"], current);
    assert_eq!(events.last().unwrap()["threadId"], current);
    assert_eq!(events.last().unwrap()["outcome"]["type"], "interrupt");
}

#[tokio::test]
async fn a_run_without_an_explicit_identity_falls_back_to_the_conversation_and_invocation_ids() {
    let mut response = response(ok(vec![start(), stream_end("event-1", "stop", none())]))
        .within_conversation("conversation-1", None)
        .using_protocol(AgentUserInteractionProtocol::default());

    assert_eq!(parts_of(&mut response).await[0], json!({"type": "RUN_STARTED", "threadId": "conversation-1", "runId": "invocation-1"}));
}

#[tokio::test]
async fn rendering_the_same_response_twice_emits_the_same_run() {
    let mut response = response(ok(vec![
        tool_result("event-1", result("call-1", "DeleteFile", json!({"path": "a.txt"}), "deleted"), true, None),
        stream_end("event-2", "stop", none()),
    ]))
    .using_protocol(AgentUserInteractionProtocol::default());

    let first = parts_of(&mut response).await;
    let second = parts_of(&mut response).await;

    assert_eq!(first, second);
}

#[tokio::test]
async fn a_run_without_a_conversation_generates_a_thread_id() {
    let events = protocol_parts(ok(vec![start(), stream_end("event-1", "stop", none())]), AgentUserInteractionProtocol::new(None, None)).await;

    assert!(!events[0]["threadId"].as_str().unwrap().is_empty());
    assert_eq!(events[0]["runId"], "invocation-1");
}

#[tokio::test]
async fn a_reasoning_stream_wraps_the_reasoning_message_in_reasoning_events() {
    let events = events(vec![
        start(),
        reasoning_start("event-1", "reasoning-1"),
        reasoning_delta("event-2", "reasoning-1", "Considering the options."),
        reasoning_end("event-3", "reasoning-1"),
        stream_end("event-4", "stop", none()),
    ])
    .await;

    assert_eq!(
        types(&events),
        [
            "RUN_STARTED",
            "STEP_STARTED",
            "REASONING_START",
            "REASONING_MESSAGE_START",
            "REASONING_MESSAGE_CONTENT",
            "REASONING_MESSAGE_END",
            "REASONING_END",
            "STEP_FINISHED",
            "RUN_FINISHED",
        ]
    );
    assert_eq!(events[2], json!({"type": "REASONING_START", "messageId": "reasoning-1"}));
    assert_eq!(events[3], json!({"type": "REASONING_MESSAGE_START", "messageId": "reasoning-1", "role": "reasoning"}));
    assert_eq!(events[4], json!({"type": "REASONING_MESSAGE_CONTENT", "messageId": "reasoning-1", "delta": "Considering the options."}));
}

#[tokio::test]
async fn a_tool_executed_within_the_run_emits_its_call_and_result_events() {
    let events = events(vec![
        start(),
        tool_call("event-1", "call-1", "GetWeather", json!({"city": "Lisbon"})),
        tool_result("event-2", result("call-1", "GetWeather", json!({"city": "Lisbon"}), "sunny"), true, None),
        stream_end("event-3", "stop", none()),
    ])
    .await;

    assert_eq!(
        events,
        vec![
            json!({"type": "RUN_STARTED", "threadId": "thread-1", "runId": "run-1"}),
            json!({"type": "STEP_STARTED", "stepName": "1"}),
            json!({"type": "TOOL_CALL_START", "toolCallId": "call-1", "toolCallName": "GetWeather"}),
            json!({"type": "TOOL_CALL_ARGS", "toolCallId": "call-1", "delta": "{\"city\":\"Lisbon\"}"}),
            json!({"type": "TOOL_CALL_END", "toolCallId": "call-1"}),
            json!({"type": "TOOL_CALL_RESULT", "messageId": "event-2", "toolCallId": "call-1", "content": "sunny", "role": "tool"}),
            json!({"type": "STEP_FINISHED", "stepName": "1"}),
            run_finished("stop"),
        ]
    );
}

#[tokio::test]
async fn preliminary_tool_output_streams_as_an_activity_snapshot_beside_the_terminal_tool_result() {
    let task = json!({"task": "Report"});
    let events = events(vec![
        start(),
        tool_call("event-1", "call-1", "document_specialist", task.clone()),
        preliminary(tool_result("event-2", result("call-1", "document_specialist", task.clone(), "internal monologue"), true, None)),
        tool_result("event-3", result("call-1", "document_specialist", task.clone(), "done"), true, None),
        stream_end("event-4", "stop", none()),
    ])
    .await;

    assert_eq!(
        events,
        vec![
            json!({"type": "RUN_STARTED", "threadId": "thread-1", "runId": "run-1"}),
            json!({"type": "STEP_STARTED", "stepName": "1"}),
            json!({"type": "TOOL_CALL_START", "toolCallId": "call-1", "toolCallName": "document_specialist"}),
            json!({"type": "TOOL_CALL_ARGS", "toolCallId": "call-1", "delta": "{\"task\":\"Report\"}"}),
            json!({"type": "TOOL_CALL_END", "toolCallId": "call-1"}),
            json!({
                "type": "ACTIVITY_SNAPSHOT",
                "messageId": "call-1",
                "activityType": "TOOL_OUTPUT",
                "content": {"toolName": "document_specialist", "output": "internal monologue"},
            }),
            json!({"type": "TOOL_CALL_RESULT", "messageId": "event-3", "toolCallId": "call-1", "content": "done", "role": "tool"}),
            json!({"type": "STEP_FINISHED", "stepName": "1"}),
            run_finished("stop"),
        ]
    );
}

#[tokio::test]
async fn a_tool_input_streamed_by_the_provider_emits_its_arguments_as_they_arrive_and_closes_the_call_once() {
    let events = events(vec![
        start(),
        tool_input_start("event-1", "call-1", "GetWeather"),
        tool_input_delta("event-2", "call-1", "{\"city\":"),
        tool_input_delta("event-3", "call-1", "\"Lisbon\"}"),
        tool_call("event-4", "call-1", "GetWeather", json!({"city": "Lisbon"})),
        tool_result("event-5", result("call-1", "GetWeather", json!({"city": "Lisbon"}), "sunny"), true, None),
        stream_end("event-6", "stop", none()),
    ])
    .await;

    assert_eq!(
        events,
        vec![
            json!({"type": "RUN_STARTED", "threadId": "thread-1", "runId": "run-1"}),
            json!({"type": "STEP_STARTED", "stepName": "1"}),
            json!({"type": "TOOL_CALL_START", "toolCallId": "call-1", "toolCallName": "GetWeather"}),
            json!({"type": "TOOL_CALL_ARGS", "toolCallId": "call-1", "delta": "{\"city\":"}),
            json!({"type": "TOOL_CALL_ARGS", "toolCallId": "call-1", "delta": "\"Lisbon\"}"}),
            json!({"type": "TOOL_CALL_END", "toolCallId": "call-1"}),
            json!({"type": "TOOL_CALL_RESULT", "messageId": "event-5", "toolCallId": "call-1", "content": "sunny", "role": "tool"}),
            json!({"type": "STEP_FINISHED", "stepName": "1"}),
            run_finished("stop"),
        ]
    );
}

#[tokio::test]
async fn a_tool_input_that_streamed_no_arguments_sends_an_empty_json_object_with_its_tool_call() {
    let events = events(vec![
        start(),
        tool_input_start("event-1", "call-1", "GetTime"),
        tool_call("event-2", "call-1", "GetTime", json!({})),
        stream_end("event-3", "stop", none()),
    ])
    .await;

    assert_eq!(
        events[2..5],
        [
            json!({"type": "TOOL_CALL_START", "toolCallId": "call-1", "toolCallName": "GetTime"}),
            json!({"type": "TOOL_CALL_ARGS", "toolCallId": "call-1", "delta": "{}"}),
            json!({"type": "TOOL_CALL_END", "toolCallId": "call-1"}),
        ]
    );
}

#[tokio::test]
async fn a_tool_input_that_never_completed_ends_the_call_and_reports_it_as_failed() {
    let message = "This tool call was not executed because its input did not complete.";
    let events = events(vec![
        start(),
        tool_input_start("event-1", "call-1", "GetWeather"),
        tool_input_delta("event-2", "call-1", "{\"city\":"),
        tool_input_error("event-3", "call-1", "GetWeather", "{\"city\":", message),
        stream_end("event-4", "length", none()),
    ])
    .await;

    assert_eq!(
        events[2..7],
        [
            json!({"type": "TOOL_CALL_START", "toolCallId": "call-1", "toolCallName": "GetWeather"}),
            json!({"type": "TOOL_CALL_ARGS", "toolCallId": "call-1", "delta": "{\"city\":"}),
            json!({"type": "TOOL_CALL_END", "toolCallId": "call-1"}),
            json!({
                "type": "TOOL_CALL_RESULT",
                "messageId": "event-3",
                "toolCallId": "call-1",
                "content": message,
                "role": "tool",
                "metadata": {"error": message},
            }),
            json!({"type": "STEP_FINISHED", "stepName": "1"}),
        ]
    );
}

#[tokio::test]
async fn a_tool_input_error_for_a_call_that_never_started_emits_nothing() {
    let message = "This tool call was not executed because its input did not complete.";
    let events = events(vec![start(), tool_input_error("event-1", "call-1", "GetWeather", "", message), stream_end("event-2", "stop", none())]).await;

    assert_eq!(
        events,
        vec![
            json!({"type": "RUN_STARTED", "threadId": "thread-1", "runId": "run-1"}),
            json!({"type": "STEP_STARTED", "stepName": "1"}),
            json!({"type": "STEP_FINISHED", "stepName": "1"}),
            run_finished("stop"),
        ]
    );
}

#[tokio::test]
async fn a_tool_call_without_arguments_streams_an_empty_json_object() {
    let events = events(vec![start(), tool_call("event-1", "call-1", "GetTime", json!({})), stream_end("event-2", "stop", none())]).await;

    assert_eq!(events[3], json!({"type": "TOOL_CALL_ARGS", "toolCallId": "call-1", "delta": "{}"}));
}

#[tokio::test]
async fn a_non_string_tool_result_is_encoded_as_json_content() {
    let mut tool_result_data = result("call-1", "GetWeather", json!({"city": "Lisbon"}), json!({"temperature": 21}));
    tool_result_data.result_id = Some("result-1".into());
    let events = events(vec![
        start(),
        tool_call("event-1", "call-1", "GetWeather", json!({"city": "Lisbon"})),
        tool_result("event-2", tool_result_data, true, None),
        stream_end("event-3", "stop", none()),
    ])
    .await;

    assert_eq!(
        events[5],
        json!({"type": "TOOL_CALL_RESULT", "messageId": "result-1", "toolCallId": "call-1", "content": "{\"temperature\":21}", "role": "tool"})
    );
}

#[tokio::test]
async fn a_failed_tool_call_streams_its_error_as_the_result_content() {
    let events = events(vec![
        start(),
        tool_call("event-1", "call-1", "GetWeather", json!({"city": "Lisbon"})),
        tool_result("event-2", result("call-1", "GetWeather", json!({"city": "Lisbon"}), Value::Null), false, Some("The city is unknown.")),
        stream_end("event-3", "stop", none()),
    ])
    .await;

    assert_eq!(events[5]["content"], "The city is unknown.");
}

#[tokio::test]
async fn a_failed_tool_call_without_an_error_message_streams_a_default_result_content() {
    let events = events(vec![
        start(),
        tool_call("event-1", "call-1", "GetWeather", json!({"city": "Lisbon"})),
        tool_result("event-2", result("call-1", "GetWeather", json!({"city": "Lisbon"}), Value::Null), false, None),
        stream_end("event-3", "stop", none()),
    ])
    .await;

    assert_eq!(events[5]["content"], "The tool call failed.");
}

#[tokio::test]
async fn a_multi_step_run_wraps_each_provider_step_in_step_events() {
    let events = events(vec![
        start(),
        tool_call("event-1", "call-1", "GetWeather", json!({"city": "Lisbon"})),
        stream_end("event-2", "tool_calls", none()),
        tool_result("event-3", result("call-1", "GetWeather", json!({"city": "Lisbon"}), "sunny"), true, None),
        stream_start("msg-2", "anthropic", "claude-sonnet-4-6"),
        text_delta("event-4", "msg-2", "Sunny."),
        stream_end("event-5", "stop", none()),
    ])
    .await;

    assert_eq!(
        types(&events),
        [
            "RUN_STARTED",
            "STEP_STARTED",
            "TOOL_CALL_START",
            "TOOL_CALL_ARGS",
            "TOOL_CALL_END",
            "TOOL_CALL_RESULT",
            "STEP_FINISHED",
            "STEP_STARTED",
            "TEXT_MESSAGE_CONTENT",
            "STEP_FINISHED",
            "RUN_FINISHED",
        ]
    );
    let steps: Vec<&Value> =
        events.iter().filter(|e| e["type"] == "STEP_STARTED" || e["type"] == "STEP_FINISHED").map(|e| &e["stepName"]).collect();
    assert_eq!(steps, [&json!("1"), &json!("1"), &json!("2"), &json!("2")]);
}

#[tokio::test]
async fn a_paused_run_finishes_with_an_interrupt_outcome_for_each_pending_approval() {
    let events = events(vec![
        start(),
        tool_call("event-1", "call-1", "DeleteFile", json!({"path": "a.txt"})),
        approval_request(
            "event-2",
            vec![PendingApproval::new("call-1", "DeleteFile", args(json!({"path": "a.txt"})), Some("Destructive operation."))],
        ),
        stream_end("event-3", "tool_calls", none()),
    ])
    .await;

    assert_eq!(
        events.last().unwrap(),
        &json!({
            "type": "RUN_FINISHED",
            "threadId": "thread-1",
            "runId": "run-1",
            "outcome": {
                "type": "interrupt",
                "interrupts": [{
                    "id": "call-1",
                    "reason": "approval_required",
                    "message": "Destructive operation.",
                    "toolCallId": "call-1",
                    "metadata": {"kind": "approval", "toolName": "DeleteFile", "input": {"path": "a.txt"}},
                    "responseSchema": approval_schema(),
                }],
            },
        })
    );
}

#[laravel::test(app = app)]
async fn a_paused_run_reports_its_interrupt_outcome_even_when_the_stream_later_throws(_app: Application) {
    let message = "The conversation could not be persisted. (ag-ui paused run)";
    let events = events_of(vec![
        Ok(start()),
        Ok(approval_request(
            "event-1",
            vec![PendingApproval::new("call-1", "DeleteFile", args(json!({"path": "a.txt"})), Some("Destructive operation."))],
        )),
        Err(runtime(message)),
    ])
    .await;

    assert_eq!(types(&events), ["RUN_STARTED", "STEP_STARTED", "STEP_FINISHED", "RUN_FINISHED"]);
    assert_eq!(events[3]["outcome"]["interrupts"][0]["id"], "call-1");
    assert!(reported(message));
}

/// A database store whose approval results never match a paused turn.
struct MismatchedStore(DatabaseConversationStore);

#[async_trait::async_trait]
impl ConversationStore for MismatchedStore {
    async fn latest_conversation_id(&self, participant_type: &str, participant_id: &ParticipantKey, agent: &str) -> Result<Option<String>, Error> {
        self.0.latest_conversation_id(participant_type, participant_id, agent).await
    }

    async fn store_conversation(
        &self,
        participant_type: Option<&str>,
        participant_id: Option<&ParticipantKey>,
        title: &str,
        id: Option<String>,
    ) -> Result<String, Error> {
        self.0.store_conversation(participant_type, participant_id, title, id).await
    }

    async fn store_user_message(
        &self,
        conversation_id: &str,
        participant_type: Option<&str>,
        participant_id: Option<&ParticipantKey>,
        agent: &str,
        message: &UserMessage,
    ) -> Result<String, Error> {
        self.0.store_user_message(conversation_id, participant_type, participant_id, agent, message).await
    }

    async fn store_assistant_message(
        &self,
        conversation_id: &str,
        participant_type: Option<&str>,
        participant_id: Option<&ParticipantKey>,
        prompt: &AgentPrompt,
        response: &AgentResponse,
        failure: Option<&Error>,
    ) -> Result<Option<String>, Error> {
        self.0.store_assistant_message(conversation_id, participant_type, participant_id, prompt, response, failure).await
    }

    async fn latest_conversation_messages(&self, conversation_id: &str, limit: usize) -> Result<Vec<Message>, Error> {
        self.0.latest_conversation_messages(conversation_id, limit).await
    }

    async fn store_approval_results(&self, _: &str, _: &[data::ToolResult]) -> Result<(), Error> {
        Err(Error::ApprovalMismatch { message: "The approval results do not match a paused conversation turn.".into(), pending: Vec::new() })
    }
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

#[laravel::test(app = reporting_database_app)]
async fn a_resume_the_store_rejects_mid_stream_ends_the_real_stream_with_the_mismatch_code(_app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(anthropic_message(
                "msg_tool_1",
                json!([{"type": "tool_use", "id": "toolu_1", "name": "ApprovableNumberGenerator", "input": {}}]),
                "tool_use",
            ))
            .push(anthropic_message("msg_2", json!([{"type": "text", "text": "The number is 72019."}]), "end_turn")),
    );

    let paused = RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").provider("anthropic").await.unwrap();

    use_store(Arc::new(MismatchedStore(DatabaseConversationStore::new(None))));

    let mut response = RememberingApprovableAgent::default()
        .continue_conversation(paused.conversation_id.clone().unwrap(), Some(user()))
        .stream(Decisions::new([("toolu_1", true)]).unwrap())
        .provider("anthropic")
        .await
        .unwrap()
        .using_agent_user_interaction_protocol(Some("thread-1".into()), Some("run-1".into()));
    let events = parts_of(&mut response).await;

    assert_eq!(types(&events), ["RUN_STARTED", "STEP_STARTED", "RUN_ERROR"]);
    assert_eq!(
        events[2],
        json!({"type": "RUN_ERROR", "message": "The approval results do not match a paused conversation turn.", "code": "approval_mismatch"})
    );
    assert!(reported("The approval results do not match a paused conversation turn."));
}

#[tokio::test]
async fn a_pending_approval_without_a_reason_omits_the_interrupt_message() {
    let events = events(vec![
        start(),
        approval_request("event-1", vec![PendingApproval::new("call-1", "DeleteFile", args(json!({"path": "a.txt"})), None)]),
        stream_end("event-2", "tool_calls", none()),
    ])
    .await;

    assert!(events.last().unwrap()["outcome"]["interrupts"][0].get("message").is_none());
}

#[tokio::test]
async fn a_resumed_run_emits_the_approved_tool_result_for_the_prior_turn_tool_call() {
    let events = events(vec![
        tool_result("event-1", result("call-1", "DeleteFile", json!({"path": "a.txt"}), "deleted"), true, None),
        stream_start("msg-2", "anthropic", "claude-sonnet-4-6"),
        text_delta("event-2", "msg-2", "Done."),
        stream_end("event-3", "stop", none()),
    ])
    .await;

    assert_eq!(
        events,
        vec![
            json!({"type": "RUN_STARTED", "threadId": "thread-1", "runId": "run-1"}),
            json!({"type": "STEP_STARTED", "stepName": "1"}),
            json!({"type": "TOOL_CALL_RESULT", "messageId": "event-1", "toolCallId": "call-1", "content": "deleted", "role": "tool"}),
            json!({"type": "STEP_FINISHED", "stepName": "1"}),
            json!({"type": "STEP_STARTED", "stepName": "2"}),
            json!({"type": "TEXT_MESSAGE_CONTENT", "messageId": "msg-2", "delta": "Done."}),
            json!({"type": "STEP_FINISHED", "stepName": "2"}),
            run_finished("stop"),
        ]
    );
}

#[tokio::test]
async fn a_resumed_run_streams_the_replayed_tool_result_without_restating_its_call() {
    let events = protocol_parts(
        ok(vec![
            tool_result("event-1", result("call-1", "DeleteFile", json!({"path": "a.txt"}), "deleted"), true, None),
            stream_end("event-2", "stop", none()),
        ]),
        AgentUserInteractionProtocol::new(None, None),
    )
    .await;

    assert_eq!(types(&events), ["RUN_STARTED", "STEP_STARTED", "TOOL_CALL_RESULT", "STEP_FINISHED", "RUN_FINISHED"]);
}

#[tokio::test]
async fn a_rejected_approval_streams_the_rejection_as_the_tool_result_content() {
    let rejected = "The user rejected this tool call.";
    let events = events(vec![
        denied(tool_result("event-1", result("call-1", "DeleteFile", json!({"path": "a.txt"}), rejected), false, Some(rejected))),
        stream_end("event-2", "stop", none()),
    ])
    .await;

    assert_eq!(
        events[2],
        json!({
            "type": "TOOL_CALL_RESULT",
            "messageId": "event-1",
            "toolCallId": "call-1",
            "content": rejected,
            "role": "tool",
            "metadata": {"error": rejected, "denied": true},
        })
    );
}

#[tokio::test]
async fn a_failed_tool_call_reports_an_error_without_marking_it_denied() {
    let failed = "The tool call failed: disk unavailable.";
    let events = events(vec![
        tool_result("event-1", result("call-1", "DeleteFile", json!({"path": "a.txt"}), failed), false, Some(failed)),
        stream_end("event-2", "stop", none()),
    ])
    .await;

    assert_eq!(
        events[2],
        json!({
            "type": "TOOL_CALL_RESULT",
            "messageId": "event-1",
            "toolCallId": "call-1",
            "content": failed,
            "role": "tool",
            "metadata": {"error": failed},
        })
    );
}

#[tokio::test]
async fn a_cited_text_stream_emits_a_custom_citation_event() {
    let events = events(vec![
        start(),
        citation("event-1", "msg-1", "https://laravel.com/docs", Some("Laravel Documentation")),
        stream_end("event-2", "stop", none()),
    ])
    .await;

    assert_eq!(
        events[2],
        json!({"type": "CUSTOM", "name": "citation", "value": {"url": "https://laravel.com/docs", "title": "Laravel Documentation"}})
    );
}

#[tokio::test]
async fn a_url_citation_without_a_title_omits_only_the_title_from_the_custom_event() {
    let events = events(vec![start(), citation("event-1", "msg-1", "https://laravel.com/docs", None), stream_end("event-2", "stop", none())]).await;

    assert_eq!(events[2]["value"], json!({"url": "https://laravel.com/docs"}));
}

#[tokio::test]
async fn a_provider_hosted_tool_emits_a_custom_provider_tool_event() {
    let events = events(vec![
        start(),
        provider_tool_event("event-1", "item-1", "web_search_call", json!({"query": "laravel"}), "completed", "anthropic"),
        stream_end("event-2", "stop", none()),
    ])
    .await;

    assert_eq!(
        events[2],
        json!({
            "type": "CUSTOM",
            "name": "provider-tool",
            "value": {"provider": "anthropic", "itemId": "item-1", "type": "web_search_call", "data": {"query": "laravel"}, "status": "completed"},
        })
    );
}

#[tokio::test]
async fn events_streamed_after_an_error_are_dropped_because_the_run_has_ended() {
    let events = events(vec![
        start(),
        error("event-1", "overloaded_error", "Overloaded"),
        text_delta("event-2", "msg-1", "Ghost."),
        stream_end("event-3", "stop", none()),
    ])
    .await;

    assert_eq!(types(&events), ["RUN_STARTED", "STEP_STARTED", "RUN_ERROR"]);
}

#[tokio::test]
async fn a_failed_run_emits_a_run_error_instead_of_a_run_finished_event() {
    let events = events(vec![start(), text_start("event-1", "msg-1"), error("event-2", "overloaded_error", "Overloaded")]).await;

    assert_eq!(
        events,
        vec![
            json!({"type": "RUN_STARTED", "threadId": "thread-1", "runId": "run-1"}),
            json!({"type": "STEP_STARTED", "stepName": "1"}),
            json!({"type": "TEXT_MESSAGE_START", "messageId": "msg-1", "role": "assistant"}),
            json!({"type": "RUN_ERROR", "message": "Overloaded", "code": "overloaded_error"}),
        ]
    );
}

#[tokio::test]
async fn a_stream_end_after_an_error_does_not_finish_the_run() {
    let events = events(vec![start(), error("event-1", "overloaded_error", "Overloaded"), stream_end("event-2", "error", none())]).await;

    assert_eq!(types(&events), ["RUN_STARTED", "STEP_STARTED", "RUN_ERROR"]);
}

#[laravel::test(app = app)]
async fn an_exception_mid_run_is_reported_and_emitted_as_a_masked_run_error(_app: Application) {
    let message = "SQLSTATE[HY000] [2002] Connection refused (ag-ui)";
    let events = events_of(vec![Ok(start()), Ok(text_delta("event-1", "msg-1", "Hel")), Err(runtime(message))]).await;

    assert_eq!(
        events,
        vec![
            json!({"type": "RUN_STARTED", "threadId": "thread-1", "runId": "run-1"}),
            json!({"type": "STEP_STARTED", "stepName": "1"}),
            json!({"type": "TEXT_MESSAGE_CONTENT", "messageId": "msg-1", "delta": "Hel"}),
            json!({"type": "RUN_ERROR", "message": "An error occurred."}),
        ]
    );
    assert!(reported(message));
}

#[laravel::test(app = app)]
async fn a_provider_stream_error_followed_by_the_loop_exception_emits_a_single_run_error(_app: Application) {
    let message = "Overloaded (ag-ui provider stream error)";
    let event = error("event-1", "overloaded_error", message);
    let StreamEvent::Error(inner) = event.clone() else { unreachable!() };

    let events = events_of(vec![Ok(start()), Ok(event), Err(Error::Stream(Some(Box::new(inner))))]).await;

    assert_eq!(
        events,
        vec![
            json!({"type": "RUN_STARTED", "threadId": "thread-1", "runId": "run-1"}),
            json!({"type": "STEP_STARTED", "stepName": "1"}),
            json!({"type": "RUN_ERROR", "message": message, "code": "overloaded_error"}),
        ]
    );
    assert!(!reported(message));
}

#[laravel::test(app = app)]
async fn an_unexpected_exception_after_a_run_error_is_still_reported(_app: Application) {
    let message = "Broken pipe (ag-ui after run error)";
    let events = events_of(vec![Ok(start()), Ok(error("event-1", "overloaded_error", "Overloaded")), Err(runtime(message))]).await;

    assert_eq!(types(&events).iter().filter(|t| **t == "RUN_ERROR").count(), 1);
    assert!(reported(message));
}

#[laravel::test(app = plain_app)]
async fn a_faked_multi_step_agent_stream_emits_a_well_formed_run(_app: Application) {
    MultiStepToolAgent::fake([
        FakeAgentResponse::from(data::ToolCall::new("call-1", "FixedNumberGenerator", Map::new())),
        "The number is 72019.".into(),
    ]);

    let mut response = MultiStepToolAgent.stream("Generate a number").await.unwrap().using_protocol(protocol());
    let events = parts_of(&mut response).await;

    let mut collapsed = types(&events);
    collapsed.dedup();
    assert_eq!(
        collapsed,
        [
            "RUN_STARTED",
            "STEP_STARTED",
            "TOOL_CALL_START",
            "TOOL_CALL_ARGS",
            "TOOL_CALL_END",
            "TOOL_CALL_RESULT",
            "STEP_FINISHED",
            "STEP_STARTED",
            "TEXT_MESSAGE_START",
            "TEXT_MESSAGE_CONTENT",
            "TEXT_MESSAGE_END",
            "STEP_FINISHED",
            "RUN_FINISHED",
        ]
    );
}

#[laravel::test(app = app)]
async fn an_exception_before_the_run_starts_emits_a_masked_run_error_within_a_started_run(_app: Application) {
    let message = "Broken pipe (ag-ui before run)";
    let events = events_of(vec![Err(runtime(message))]).await;

    assert_eq!(
        events,
        vec![
            json!({"type": "RUN_STARTED", "threadId": "thread-1", "runId": "run-1"}),
            json!({"type": "STEP_STARTED", "stepName": "1"}),
            json!({"type": "RUN_ERROR", "message": "An error occurred."}),
        ]
    );
    assert!(reported(message));
}

//! Ported from tests/Unit/Responses/StreamableAgentResponseTest.php.
//!
//! PHP's generator is a boxed stream of events here, and `iterator_to_array()` is
//! `collect_events()`. A PHP generator rethrows when iterated again; a Rust stream that failed
//! is spent, so reading it again yields no new events and no new error. Either way the catch
//! callbacks hear of the failure once.

use std::sync::{Arc, Mutex};

use laravel::stream::{self, StreamExt};
use laravel_ai_rs::Error;
use laravel_ai_rs::responses::data::{self, Meta, TextUsage};
use laravel_ai_rs::streaming::events::{StreamEnd, TextDelta, ToolCall, ToolResult};
use laravel_ai_rs::streaming::{StreamEvent, StreamableAgentResponse, StreamedAgentResponse};
use serde_json::{Map, Value, json};

fn text_delta(id: &str, delta: &str) -> StreamEvent {
    TextDelta { id: id.into(), invocation_id: None, message_id: "message-1".into(), delta: delta.into(), timestamp: 1 }.into()
}

fn tool_result(id: &str, arguments: Map<String, Value>, result: &str, preliminary: bool) -> StreamEvent {
    ToolResult {
        id: id.into(),
        invocation_id: None,
        tool_result: data::ToolResult::new("call-1", "document_specialist", arguments, json!(result)),
        successful: true,
        error: None,
        denied: false,
        preliminary,
        timestamp: 1,
    }
    .into()
}

fn stream_end(id: &str) -> StreamEvent {
    StreamEnd { id: id.into(), invocation_id: None, reason: "stop".into(), usage: TextUsage::new(1, 2), steps: Vec::new(), timestamp: 1 }.into()
}

fn task() -> Map<String, Value> {
    json!({"task": "Report"}).as_object().cloned().unwrap()
}

#[tokio::test]
async fn top_level_text_and_usage_ignore_the_output_a_still_running_tool_reported() {
    let events = vec![
        text_delta("event-1", "Hello"),
        tool_result("event-2", Map::new(), "internal", true),
        tool_result("event-3", Map::new(), "internal monologue", true),
        text_delta("event-4", " world"),
        stream_end("event-5"),
    ];
    let mut response = StreamableAgentResponse::new("invocation-1", stream::iter(events.into_iter().map(Ok)).boxed(), Meta::new("fake", "model"));

    response.collect_events().await.unwrap();

    assert_eq!(response.text.as_deref(), Some("Hello world"));
    assert_eq!(response.usage, Some(TextUsage::new(1, 2)));
}

#[test]
fn streamed_response_tool_aggregates_count_a_tool_call_once_not_its_preliminary_output() {
    let events = vec![
        text_delta("event-1", "Answer"),
        ToolCall { id: "event-2".into(), invocation_id: None, tool_call: data::ToolCall::new("call-1", "document_specialist", task()), timestamp: 1 }.into(),
        tool_result("event-3", Map::new(), "partial", true),
        tool_result("event-4", task(), "done", false),
        stream_end("event-5"),
    ];

    let response = StreamedAgentResponse::new("invocation-1", events, Meta::new("fake", "model"));

    assert_eq!(response.response.response.text, "Answer");
    assert_eq!(response.response.response.tool_calls.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(), ["call-1"]);
    assert_eq!(response.response.response.tool_results.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["call-1"]);
    assert!(response.response.response.pending_approvals.is_empty());
}

#[tokio::test]
async fn a_failure_is_reported_to_the_catch_callbacks_once_however_often_the_stream_is_re_iterated() {
    let events = vec![Ok(text_delta("event-1", "Hello")), Err(Error::Runtime("Boom.".into()))];
    let failures = Arc::new(Mutex::new(Vec::new()));
    let recorded = failures.clone();

    let mut response = StreamableAgentResponse::new("invocation-1", stream::iter(events).boxed(), Meta::new("fake", "model"))
        .catch(move |error| recorded.lock().unwrap().push(error.to_string()));

    assert!(matches!(response.collect_events().await, Err(Error::Runtime(_))));
    let again = response.collect_events().await.unwrap();

    assert_eq!(again.len(), 1);
    assert_eq!(*failures.lock().unwrap(), ["Boom."]);
}

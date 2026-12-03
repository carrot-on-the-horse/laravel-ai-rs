//! Ported from tests/Unit/Streaming/TextDeltaTest.php.
//!
//! PHP's `TextDelta::combine()` is `events::combine_text()`.

use laravel_ai_rs::responses::data;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::{self, StreamStart, TextDelta, TextEnd, TextStart, ToolCall, ToolResult, combine_text};
use serde_json::{Map, Value, json};

fn text_delta(message_id: &str, delta: &str) -> StreamEvent {
    TextDelta { id: events::event_id(), invocation_id: None, message_id: message_id.into(), delta: delta.into(), timestamp: events::now() }.into()
}

/// The stream start that every gateway yields exactly once at the top of a step.
fn step_start() -> StreamEvent {
    StreamStart { id: events::event_id(), invocation_id: None, provider: "fake".into(), model: "fake-model".into(), metadata: None, timestamp: events::now() }
        .into()
}

fn tool_result_with(call_id: &str, arguments: Map<String, Value>) -> StreamEvent {
    ToolResult {
        id: events::event_id(),
        invocation_id: None,
        tool_result: data::ToolResult::new(call_id, "get_weather", arguments, json!("12°C")),
        successful: true,
        error: None,
        denied: false,
        preliminary: false,
        timestamp: events::now(),
    }
    .into()
}

fn tool_result(call_id: &str) -> StreamEvent {
    tool_result_with(call_id, Map::new())
}

fn copenhagen() -> Map<String, Value> {
    json!({"city": "Copenhagen"}).as_object().cloned().unwrap()
}

#[test]
fn combine_joins_the_deltas_of_a_single_step_without_separators() {
    let events = [step_start(), text_delta("message-1", "Hello"), text_delta("message-1", " there"), text_delta("message-1", "!")];

    assert_eq!(combine_text(&events), "Hello there!");
}

#[test]
fn combine_separates_the_text_of_different_steps_with_a_blank_line() {
    let events = [
        step_start(),
        text_delta("message-1", "Let me look that up."),
        ToolCall { id: events::event_id(), invocation_id: None, tool_call: data::ToolCall::new("call-1", "get_weather", copenhagen()), timestamp: events::now() }
            .into(),
        tool_result_with("call-1", copenhagen()),
        step_start(),
        text_delta("message-2", "It is "),
        text_delta("message-2", "12°C in Copenhagen."),
    ];

    assert_eq!(combine_text(&events), "Let me look that up.\n\nIt is 12°C in Copenhagen.");
}

#[test]
fn combine_keeps_a_step_whole_when_a_provider_splits_it_around_a_citation() {
    let events = [
        step_start(),
        text_delta("message-1", "Laravel 13 is current, which"),
        text_delta("message-2", " shipped in March"),
        text_delta("message-3", "."),
    ];

    assert_eq!(combine_text(&events), "Laravel 13 is current, which shipped in March.");
}

#[test]
fn combine_drops_a_step_that_produced_only_whitespace() {
    let events = [
        step_start(),
        text_delta("message-1", "First."),
        tool_result("call-1"),
        step_start(),
        text_delta("message-2", "\n"),
        tool_result("call-2"),
        step_start(),
        text_delta("message-3", "Second."),
    ];

    assert_eq!(combine_text(&events), "First.\n\nSecond.");
}

#[test]
fn combine_continues_a_step_that_ran_no_tools_without_a_separator() {
    let events = [step_start(), text_delta("message-1", "The latest figures show that"), step_start(), text_delta("message-2", " revenue grew.")];

    assert_eq!(combine_text(&events), "The latest figures show that revenue grew.");
}

#[test]
fn combine_ignores_events_that_are_not_text_deltas() {
    let events = [
        step_start(),
        TextStart { id: events::event_id(), invocation_id: None, message_id: "message-1".into(), timestamp: events::now() }.into(),
        text_delta("message-1", "Only text."),
        TextEnd { id: events::event_id(), invocation_id: None, message_id: "message-1".into(), timestamp: events::now() }.into(),
    ];

    assert_eq!(combine_text(&events), "Only text.");
}

#[test]
fn combine_joins_deltas_that_arrive_before_any_step_start() {
    let events = [text_delta("message-1", "Hello"), text_delta("message-2", " there!")];

    assert_eq!(combine_text(&events), "Hello there!");
}

#[test]
fn combine_returns_an_empty_string_when_there_are_no_text_deltas() {
    assert_eq!(combine_text(&[]), "");
}

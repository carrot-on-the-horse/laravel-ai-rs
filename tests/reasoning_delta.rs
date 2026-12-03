//! Ported from tests/Unit/Streaming/ReasoningDeltaTest.php.
//!
//! PHP's `ReasoningDelta::combine()` is `events::combine_reasoning()`.

use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::{self, ReasoningDelta, StreamStart, TextDelta, combine_reasoning};

fn reasoning_delta(reasoning_id: &str, delta: &str) -> StreamEvent {
    ReasoningDelta {
        id: events::event_id(),
        invocation_id: None,
        reasoning_id: reasoning_id.into(),
        delta: delta.into(),
        summary: None,
        timestamp: events::now(),
    }
    .into()
}

#[test]
fn combine_joins_deltas_of_a_single_reasoning_block_without_separators() {
    let events = [reasoning_delta("reasoning-1", "The user"), reasoning_delta("reasoning-1", " wants"), reasoning_delta("reasoning-1", " the weather.")];

    assert_eq!(combine_reasoning(&events), "The user wants the weather.");
}

#[test]
fn combine_separates_reasoning_from_different_steps_with_a_blank_line() {
    let events = [reasoning_delta("reasoning-1", "I should look this up."), reasoning_delta("reasoning-2", "The tool answered, so I can reply.")];

    assert_eq!(combine_reasoning(&events), "I should look this up.\n\nThe tool answered, so I can reply.");
}

#[test]
fn combine_drops_whitespace_only_reasoning_blocks() {
    let events = [reasoning_delta("reasoning-1", "First."), reasoning_delta("reasoning-2", "\n"), reasoning_delta("reasoning-3", "Second.")];

    assert_eq!(combine_reasoning(&events), "First.\n\nSecond.");
}

#[test]
fn combine_ignores_events_that_are_not_reasoning_deltas() {
    let events = [
        StreamStart { id: events::event_id(), invocation_id: None, provider: "fake".into(), model: "fake-model".into(), metadata: None, timestamp: events::now() }
            .into(),
        TextDelta { id: events::event_id(), invocation_id: None, message_id: "message-1".into(), delta: "The answer.".into(), timestamp: events::now() }.into(),
        reasoning_delta("reasoning-1", "Only reasoning."),
    ];

    assert_eq!(combine_reasoning(&events), "Only reasoning.");
}

#[test]
fn combine_returns_an_empty_string_when_there_are_no_reasoning_deltas() {
    assert_eq!(combine_reasoning(&[]), "");
}

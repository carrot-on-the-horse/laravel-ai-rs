//! Ported from tests/Unit/Concerns/JoinsReasoningTest.php.
//!
//! PHP's `JoinsReasoning::joinReasoning()` is `gateway::concerns::join_reasoning()`, which takes
//! any iterator of blocks, so a collection joins like an array.

use laravel_ai_rs::gateway::concerns::join_reasoning;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::{ReasoningDelta, combine_reasoning};

#[test]
fn it_separates_each_block_with_a_blank_line() {
    assert_eq!(join_reasoning(["First.", "Second."]), "First.\n\nSecond.");
}

#[test]
fn it_drops_blocks_that_hold_no_text() {
    assert_eq!(join_reasoning(["First.", "", "   ", "\n", "Second."]), "First.\n\nSecond.");
}

#[test]
fn it_joins_a_collection_the_same_way_it_joins_an_array() {
    let collection: Vec<String> = ["First.", "Second."].map(String::from).into();

    assert_eq!(join_reasoning(collection.iter().map(String::as_str)), "First.\n\nSecond.");
}

#[test]
fn combining_reasoning_deltas_applies_the_same_rule() {
    let delta = |id: &str, reasoning_id: &str, delta: &str| -> StreamEvent {
        ReasoningDelta { id: id.into(), invocation_id: None, reasoning_id: reasoning_id.into(), delta: delta.into(), summary: None, timestamp: 0 }.into()
    };
    let events = [delta("e1", "rs_1", "Let me "), delta("e2", "rs_1", "think..."), delta("e3", "rs_2", "   "), delta("e4", "rs_3", "Now I am sure.")];

    assert_eq!(combine_reasoning(&events), "Let me think...\n\nNow I am sure.");
}

//! Ported from tests/Feature/Providers/Mistral/ReasoningTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::combine_reasoning;
use serde_json::{Value, json};

use crate::common::agents::AssistantAgent;
use crate::{app, collect_stream_events, sse_response, text_response};

fn chunk(delta: Value, finish_reason: Value) -> Value {
    json!({"id": "c1", "model": "magistral-medium-latest", "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]})
}

fn thinking(text: &str) -> Value {
    json!({"type": "thinking", "thinking": [{"type": "text", "text": text}]})
}

fn finished() -> Value {
    let mut chunk = chunk(json!({}), "stop".into());
    chunk["usage"] = json!({"prompt_tokens": 10, "completion_tokens": 5});
    chunk
}

fn delta(event: &StreamEvent) -> &str {
    match event {
        StreamEvent::ReasoningDelta(e) => &e.delta,
        StreamEvent::TextDelta(e) => &e.delta,
        other => panic!("expected a delta, got {other:?}"),
    }
}

#[laravel::test(app = app)]
async fn prompt_reads_the_thinking_chunks_off_the_response(_app: Application) {
    let _http = client::fake().with(
        "*",
        text_response(json!([
            {"type": "thinking", "thinking": [{"type": "text", "text": "Let me "}, {"type": "text", "text": "think..."}]},
            {"type": "text", "text": "Hello"},
        ])),
    );

    let response = AssistantAgent.prompt("Hi").provider("mistral").await.unwrap();

    assert_eq!(response.reasoning, "Let me think...");
    assert_eq!(response.text, "Hello");
}

#[laravel::test(app = app)]
async fn prompt_separates_each_thinking_chunk_with_a_blank_line(_app: Application) {
    let _http =
        client::fake().with("*", text_response(json!([thinking("First."), thinking("   "), thinking("Second."), {"type": "text", "text": "Hello"}])));

    let response = AssistantAgent.prompt("Hi").provider("mistral").await.unwrap();

    assert_eq!(response.reasoning, "First.\n\nSecond.");
}

#[laravel::test(app = app)]
async fn streaming_emits_reasoning_events_before_the_text(_app: Application) {
    let _http = client::fake().with(
        "*",
        sse_response(&[
            chunk(json!({"role": "assistant", "content": [thinking("Let me ")]}), Value::Null),
            chunk(json!({"content": [thinking("think...")]}), Value::Null),
            chunk(json!({"content": "Hello"}), Value::Null),
            finished(),
        ]),
    );

    let events = collect_stream_events(AssistantAgent).await.unwrap();

    assert!(matches!(events[1], StreamEvent::ReasoningStart(_)), "{:?}", events[1]);
    assert_eq!(delta(&events[2]), "Let me ");
    assert_eq!(delta(&events[3]), "think...");
    assert!(matches!(events[4], StreamEvent::ReasoningEnd(_)), "{:?}", events[4]);
    assert!(matches!(events[5], StreamEvent::TextStart(_)), "{:?}", events[5]);
    assert!(matches!(events[6], StreamEvent::TextDelta(_)));
    assert_eq!(delta(&events[6]), "Hello");
    assert_eq!(combine_reasoning(&events), "Let me think...");
}

#[laravel::test(app = app)]
async fn a_delta_carrying_both_the_last_thinking_and_the_first_text_closes_one_reasoning_block(_app: Application) {
    let _http = client::fake().with(
        "*",
        sse_response(&[
            chunk(json!({"role": "assistant", "content": [thinking("Let me ")]}), Value::Null),
            chunk(json!({"content": [thinking("think..."), {"type": "text", "text": "Hello"}]}), Value::Null),
            finished(),
        ]),
    );

    let events = collect_stream_events(AssistantAgent).await.unwrap();

    assert_eq!(events.iter().filter(|e| matches!(e, StreamEvent::ReasoningStart(_))).count(), 1);
    assert!(matches!(events[1], StreamEvent::ReasoningStart(_)));
    assert_eq!(delta(&events[2]), "Let me ");
    assert!(matches!(events[3], StreamEvent::ReasoningDelta(_)));
    assert_eq!(delta(&events[3]), "think...");
    assert!(matches!(events[4], StreamEvent::ReasoningEnd(_)));
    assert!(matches!(events[5], StreamEvent::TextStart(_)));
    assert_eq!(combine_reasoning(&events), "Let me think...");
}

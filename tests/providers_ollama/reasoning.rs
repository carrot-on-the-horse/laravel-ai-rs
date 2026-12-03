//! Ported from tests/Feature/Providers/Ollama/ReasoningTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::combine_reasoning;
use serde_json::json;

use crate::common::agents::AssistantAgent;
use crate::{app, chat_chunk, collect_stream_events, ndjson_response, text_chunk};

fn delta(event: &StreamEvent) -> &str {
    match event {
        StreamEvent::ReasoningDelta(e) => &e.delta,
        StreamEvent::TextDelta(e) => &e.delta,
        other => panic!("expected a delta, got {other:?}"),
    }
}

#[laravel::test(app = app)]
async fn prompt_reads_the_thinking_off_the_response(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "model": "deepseek-r1:8b",
            "message": {"role": "assistant", "thinking": "Let me think...", "content": "Hello"},
            "done_reason": "stop",
            "done": true,
            "prompt_eval_count": 1,
            "eval_count": 1,
        })),
    );

    let response = AssistantAgent.prompt("Hi").provider("ollama").await.unwrap();

    assert_eq!(response.reasoning, "Let me think...");
    assert_eq!(response.text, "Hello");
}

#[laravel::test(app = app)]
async fn streaming_emits_reasoning_events_before_the_text(_app: Application) {
    let _http = client::fake().with(
        "*",
        ndjson_response(&[
            json!({"model": "deepseek-r1:8b", "message": {"role": "assistant", "thinking": "Let me "}, "done": false}),
            json!({"model": "deepseek-r1:8b", "message": {"role": "assistant", "thinking": "think..."}, "done": false}),
            text_chunk("Hello"),
            chat_chunk("", true, Some("stop"), Some((1, 1))),
        ]),
    );

    let events = collect_stream_events(AssistantAgent).await.unwrap();

    assert!(matches!(events[1], StreamEvent::ReasoningStart(_)), "{:?}", events[1]);
    assert_eq!(delta(&events[2]), "Let me ");
    assert_eq!(delta(&events[3]), "think...");
    assert!(matches!(events[4], StreamEvent::ReasoningEnd(_)), "{:?}", events[4]);
    assert!(matches!(events[5], StreamEvent::TextStart(_)), "{:?}", events[5]);
    assert!(matches!(events[6], StreamEvent::TextDelta(_)), "{:?}", events[6]);
    assert_eq!(delta(&events[6]), "Hello");
    assert_eq!(combine_reasoning(&events), "Let me think...");
}

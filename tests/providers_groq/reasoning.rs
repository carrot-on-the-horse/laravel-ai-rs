//! Ported from tests/Feature/Providers/Groq/ReasoningTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::combine_reasoning;
use laravel_ai_rs::{Agent, Promptable};
use serde_json::{Map, Value, json};

use crate::common::agents::AssistantAgent;
use crate::common::streaming::collect_stream_events;
use crate::helpers::{self, body, chunk, chunk_finish, fake_response, sse_response, usage};

/// An agent that asks Groq for hidden reasoning.
struct HiddenReasoningAgent;

impl Agent for HiddenReasoningAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn provider_options(&self, _provider: &str) -> Option<Map<String, Value>> {
        json!({"reasoning_format": "hidden"}).as_object().cloned()
    }
}

#[laravel::test(app = helpers::app)]
async fn prompt_reads_the_parsed_reasoning_off_the_response(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "model": "openai/gpt-oss-20b",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello", "reasoning": "Let me think..."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        })),
    );

    let response = AssistantAgent.prompt("Hi").provider("groq").await.unwrap();

    assert_eq!(response.reasoning, "Let me think...");
    assert_eq!(response.text, "Hello");
}

// Groq rejects reasoning_format on non-reasoning and GPT-OSS models, so the caller opts in per model.
#[laravel::test(app = helpers::app)]
async fn no_reasoning_format_is_sent_unless_the_caller_asks_for_one(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    AssistantAgent.prompt("Hi").provider("groq").await.unwrap();

    http.assert_sent(|request| body(request).get("reasoning_format").is_none());
}

#[laravel::test(app = helpers::app)]
async fn the_reasoning_format_can_be_set_with_provider_options(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    HiddenReasoningAgent.prompt("Hi").provider("groq").await.unwrap();

    http.assert_sent(|request| body(request)["reasoning_format"] == "hidden");
}

#[laravel::test(app = helpers::app)]
async fn streaming_emits_reasoning_events_before_the_text(_app: Application) {
    let _http = client::fake().with(
        "*",
        sse_response(&[
            chunk(json!({"role": "assistant", "reasoning": "Let me "})),
            chunk(json!({"reasoning": "think..."})),
            chunk(json!({"content": "Hello"})),
            chunk_finish("stop", usage(1, 1)),
        ]),
    );

    let events = collect_stream_events(AssistantAgent, "groq").await.unwrap();

    assert!(matches!(events[1], StreamEvent::ReasoningStart(_)));
    assert!(matches!(&events[2], StreamEvent::ReasoningDelta(d) if d.delta == "Let me "));
    assert!(matches!(&events[3], StreamEvent::ReasoningDelta(d) if d.delta == "think..."));
    assert!(matches!(events[4], StreamEvent::ReasoningEnd(_)));
    assert!(matches!(events[5], StreamEvent::TextStart(_)));
    assert!(matches!(&events[6], StreamEvent::TextDelta(d) if d.delta == "Hello"));
    assert_eq!(combine_reasoning(&events), "Let me think...");
}

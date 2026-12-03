//! Ported from tests/Feature/Providers/OpenRouter/ReasoningTest.php.

use std::sync::Arc;

use laravel::http::client::{self, FakeResponse, HttpFake};
use laravel::testing::prelude::*;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::combine_reasoning;
use laravel_ai_rs::{Promptable, Tool, agent};
use serde_json::{Value, json};

use crate::common::agents::{AssistantAgent, ProviderOptionsWithToolsAgent};
use crate::common::streaming::collect_stream_events;
use crate::common::tools::FixedNumberGenerator;
use crate::helpers::{
    self, body, chunk, chunk_finish, chunk_tool_call_delta, chunk_tool_call_start, fake_response, fake_tool_call_response, sse_response, usage,
};

/// `fakeOpenRouterReasonedResponse()`: a reply whose message carries the given fields.
fn reasoned_response(message: Value) -> FakeResponse {
    let mut full = json!({"role": "assistant", "content": "Hello"});
    for (key, value) in message.as_object().cloned().unwrap_or_default() {
        full[key] = value;
    }
    client::response().json(json!({
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "model": "anthropic/claude-sonnet-4.6",
        "choices": [{"index": 0, "message": full, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    }))
}

fn kinds(events: &[StreamEvent]) -> Vec<&str> {
    events.iter().map(StreamEvent::kind).collect()
}

fn delta(event: &StreamEvent) -> &str {
    match event {
        StreamEvent::ReasoningDelta(delta) => &delta.delta,
        StreamEvent::TextDelta(delta) => &delta.delta,
        other => panic!("not a delta: {other:?}"),
    }
}

#[laravel::test(app = helpers::app)]
async fn prompt_reads_the_plaintext_reasoning_off_the_response(_app: Application) {
    let _http = client::fake().with("*", reasoned_response(json!({"reasoning": "Let me think..."})));

    let response = AssistantAgent.prompt("Hi").provider("openrouter").await.unwrap();

    assert_eq!(response.reasoning, "Let me think...");
    assert_eq!(response.text, "Hello");
}

#[laravel::test(app = helpers::app)]
async fn prompt_falls_back_to_the_reasoning_details_when_no_plaintext_reasoning_is_sent(_app: Application) {
    let _http = client::fake().with(
        "*",
        reasoned_response(json!({"reasoning_details": [
            {"type": "reasoning.text", "text": "First.", "index": 0},
            {"type": "reasoning.summary", "summary": "Second.", "index": 1},
            {"type": "reasoning.encrypted", "data": "ciphertext", "index": 2},
        ]})),
    );

    assert_eq!(AssistantAgent.prompt("Hi").provider("openrouter").await.unwrap().reasoning, "First.\n\nSecond.");
}

#[laravel::test(app = helpers::app)]
async fn streaming_emits_reasoning_events(_app: Application) {
    let _http = client::fake().with(
        "*",
        sse_response(&[
            chunk(json!({"role": "assistant", "reasoning": "Let me ", "reasoning_details": [{"type": "reasoning.text", "index": 0, "text": "Let me "}]})),
            chunk(json!({"reasoning": "think...", "reasoning_details": [{"type": "reasoning.text", "index": 0, "text": "think...", "signature": "sig"}]})),
            chunk(json!({"content": "Hello"})),
            chunk_finish("stop", usage(1, 1)),
        ]),
    );

    let events = collect_stream_events(AssistantAgent, "openrouter").await.unwrap();

    assert_eq!(kinds(&events)[1..7], ["reasoning_start", "reasoning_delta", "reasoning_delta", "reasoning_end", "text_start", "text_delta"]);
    assert_eq!(delta(&events[2]), "Let me ");
    assert_eq!(delta(&events[3]), "think...");
    assert_eq!(delta(&events[6]), "Hello");
    assert_eq!(combine_reasoning(&events), "Let me think...");
}

#[laravel::test(app = helpers::app)]
async fn streamed_reasoning_details_drive_the_reasoning_events_when_no_plaintext_reasoning_is_sent(_app: Application) {
    let _http = client::fake().with(
        "*",
        sse_response(&[
            chunk(json!({"role": "assistant", "reasoning_details": [{"type": "reasoning.text", "index": 0, "text": "Let me "}]})),
            chunk(json!({"reasoning_details": [{"type": "reasoning.text", "index": 0, "text": "think..."}]})),
            chunk(json!({"reasoning_details": [{"type": "reasoning.summary", "index": 1, "summary": "I decided."}]})),
            chunk(json!({"content": "Hello"})),
            chunk_finish("stop", usage(1, 1)),
        ]),
    );

    let events = collect_stream_events(AssistantAgent, "openrouter").await.unwrap();

    assert_eq!(kinds(&events)[1..7], ["reasoning_start", "reasoning_delta", "reasoning_delta", "reasoning_delta", "reasoning_end", "text_start"]);
    assert_eq!(delta(&events[2]), "Let me ");
    assert_eq!(delta(&events[3]), "think...");
    assert_eq!(delta(&events[4]), "I decided.");
    assert_eq!(combine_reasoning(&events), "Let me think...I decided.");
}

#[laravel::test(app = helpers::app)]
async fn an_encrypted_reasoning_detail_drives_no_reasoning_events(_app: Application) {
    let _http = client::fake().with(
        "*",
        sse_response(&[
            chunk(json!({"role": "assistant", "reasoning_details": [{"type": "reasoning.encrypted", "index": 0, "data": "ciphertext"}]})),
            chunk(json!({"content": "Hello"})),
            chunk_finish("stop", usage(1, 1)),
        ]),
    );

    let events = collect_stream_events(AssistantAgent, "openrouter").await.unwrap();

    assert!(!events.iter().any(|e| matches!(e, StreamEvent::ReasoningStart(_))));
    assert_eq!(combine_reasoning(&events), "");
}

/// `openRouterFollowUpAssistantMessage()`: the assistant message with tool calls in the second request.
fn follow_up_assistant_message(http: &HttpFake) -> Value {
    let messages = body(&http.sent()[1])["messages"].as_array().cloned().unwrap_or_default();
    messages.into_iter().find(|m| m["role"] == "assistant" && m.get("tool_calls").is_some()).expect("an assistant message with tool calls")
}

fn tools() -> [Arc<dyn Tool>; 1] {
    [Arc::new(FixedNumberGenerator::default())]
}

#[laravel::test(app = helpers::app)]
async fn prompt_replays_the_reasoning_details_with_the_tool_calls_they_produced(_app: Application) {
    let details = json!([
        {"type": "reasoning.summary", "summary": "I need a number.", "format": "openai-responses-v1", "index": 0},
        {"type": "reasoning.encrypted", "data": "ciphertext", "id": "rs_123", "format": "openai-responses-v1", "index": 1},
    ]);
    let http = client::fake().with(
        "*",
        client::sequence()
            .push(client::response().json(json!({
                "id": "chatcmpl-tool-123",
                "object": "chat.completion",
                "model": "openai/gpt-5.6",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "reasoning_details": details,
                        "tool_calls": [{"id": "call_123", "type": "function", "function": {"name": "FixedNumberGenerator", "arguments": "{}"}}],
                    },
                    "finish_reason": "tool_calls",
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            })))
            .push(fake_response("The number is 72019")),
    );

    agent().with_tools(tools()).prompt("Give me a number").provider("openrouter").await.unwrap();

    assert_eq!(follow_up_assistant_message(&http)["reasoning_details"], details);
}

fn tool_turns(first: &[Value]) -> client::Sequence {
    client::sequence()
        .push(sse_response(first))
        .push(sse_response(&[chunk(json!({"role": "assistant", "content": "The number is 72019"})), chunk_finish("stop", usage(20, 10))]))
}

#[laravel::test(app = helpers::app)]
async fn streaming_replays_the_merged_reasoning_details_with_the_tool_calls_they_produced(_app: Application) {
    let http = client::fake().with(
        "*",
        tool_turns(&[
            chunk(json!({"role": "assistant", "reasoning_details": [{"type": "reasoning.summary", "summary": "I need ", "format": "openai-responses-v1", "index": 0}]})),
            chunk(json!({"reasoning_details": [{"type": "reasoning.summary", "summary": "a number.", "format": "openai-responses-v1", "index": 0}]})),
            chunk(json!({"reasoning_details": [{"type": "reasoning.encrypted", "data": "ciphertext", "id": "rs_123", "format": "openai-responses-v1", "index": 1}]})),
            chunk_tool_call_start(0, "call_1", "FixedNumberGenerator"),
            chunk_tool_call_delta(0, "{}"),
            chunk_finish("tool_calls", usage(10, 5)),
        ]),
    );

    collect_stream_events(ProviderOptionsWithToolsAgent, "openrouter").await.unwrap();

    assert_eq!(
        follow_up_assistant_message(&http)["reasoning_details"],
        json!([
            {"type": "reasoning.summary", "summary": "I need a number.", "format": "openai-responses-v1", "index": 0},
            {"type": "reasoning.encrypted", "data": "ciphertext", "id": "rs_123", "format": "openai-responses-v1", "index": 1},
        ])
    );
}

#[laravel::test(app = helpers::app)]
async fn streaming_keeps_a_signature_that_arrives_after_the_reasoning_text(_app: Application) {
    let http = client::fake().with(
        "*",
        tool_turns(&[
            chunk(json!({"role": "assistant", "reasoning_details": [{"type": "reasoning.text", "text": "Let me ", "format": "anthropic-claude-v1", "index": 0}]})),
            chunk(json!({"reasoning_details": [{"type": "reasoning.text", "text": "think.", "signature": null, "format": "anthropic-claude-v1", "index": 0}]})),
            chunk(json!({"reasoning_details": [{"type": "reasoning.text", "text": "", "signature": "sig", "format": "anthropic-claude-v1", "index": 0}]})),
            chunk_tool_call_start(0, "call_1", "FixedNumberGenerator"),
            chunk_tool_call_delta(0, "{}"),
            chunk_finish("tool_calls", usage(10, 5)),
        ]),
    );

    collect_stream_events(ProviderOptionsWithToolsAgent, "openrouter").await.unwrap();

    assert_eq!(
        follow_up_assistant_message(&http)["reasoning_details"],
        json!([{"type": "reasoning.text", "text": "Let me think.", "format": "anthropic-claude-v1", "index": 0, "signature": "sig"}])
    );
}

#[laravel::test(app = helpers::app)]
async fn a_tool_call_without_reasoning_details_is_replayed_without_them(_app: Application) {
    let http = client::fake().with("*", client::sequence().push(fake_tool_call_response()).push(fake_response("The number is 72019")));

    agent().with_tools(tools()).prompt("Give me a number").provider("openrouter").await.unwrap();

    assert!(follow_up_assistant_message(&http).get("reasoning_details").is_none());
}

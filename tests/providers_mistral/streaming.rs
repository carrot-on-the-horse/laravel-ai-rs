//! Ported from tests/Feature/Providers/Mistral/StreamingTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Error;
use laravel_ai_rs::responses::data::FinishReason;
use laravel_ai_rs::streaming::StreamEvent;
use serde_json::{Value, json};

use crate::common::agents::{AssistantAgent, ProviderOptionsWithToolsAgent};
use crate::common::streaming::{of_kind, tool_input_events};
use crate::{app, collect_stream_events, sse_response};

fn chunk(id: &str, delta: Value, finish_reason: Value) -> Value {
    json!({
        "id": id,
        "object": "chat.completion.chunk",
        "model": "mistral-medium-latest",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    })
}

fn last(id: &str, finish_reason: &str, input: u64, output: u64) -> Value {
    let mut chunk = chunk(id, json!({}), finish_reason.into());
    chunk["usage"] = json!({"prompt_tokens": input, "completion_tokens": output});
    chunk
}

fn delta(event: &StreamEvent) -> &str {
    match event {
        StreamEvent::TextDelta(e) => &e.delta,
        other => panic!("expected a text delta, got {other:?}"),
    }
}

fn stream_end(events: &[StreamEvent]) -> &laravel_ai_rs::streaming::events::StreamEnd {
    events
        .iter()
        .find_map(|e| match e {
            StreamEvent::StreamEnd(end) => Some(end),
            _ => None,
        })
        .expect("a stream end event")
}

/// The two-step tool call stream, then the follow-up text.
fn tool_call_streams(first: Vec<Value>) -> client::Sequence {
    client::sequence().push(sse_response(&first)).push(sse_response(&[
        chunk("chatcmpl-456", json!({"role": "assistant", "content": "The number is 72019"}), Value::Null),
        last("chatcmpl-456", "stop", 20, 10),
    ]))
}

#[laravel::test(app = app)]
async fn streaming_emits_text_events(_app: Application) {
    let _http = client::fake().with(
        "*",
        sse_response(&[
            chunk("chatcmpl-123", json!({"role": "assistant", "content": "Hello"}), Value::Null),
            chunk("chatcmpl-123", json!({"content": " world"}), Value::Null),
            last("chatcmpl-123", "stop", 10, 5),
        ]),
    );

    let events = collect_stream_events(AssistantAgent).await.unwrap();

    assert!(matches!(events[0], StreamEvent::StreamStart(_)));
    assert!(matches!(events[1], StreamEvent::TextStart(_)));
    assert_eq!(delta(&events[2]), "Hello");
    assert_eq!(delta(&events[3]), " world");
    assert!(matches!(events[4], StreamEvent::TextEnd(_)));
    assert!(matches!(events[5], StreamEvent::StreamEnd(_)));
}

#[laravel::test(app = app)]
async fn streaming_flattens_block_content_deltas(_app: Application) {
    let _http = client::fake().with(
        "*",
        sse_response(&[
            chunk("chatcmpl-123", json!({"role": "assistant", "content": [{"type": "text", "text": "Hello"}]}), Value::Null),
            chunk("chatcmpl-123", json!({"content": [{"type": "reference", "reference_ids": ["search_documents"]}]}), Value::Null),
            last("chatcmpl-123", "stop", 10, 5),
        ]),
    );

    let events = collect_stream_events(AssistantAgent).await.unwrap();

    assert!(matches!(events[0], StreamEvent::StreamStart(_)));
    assert!(matches!(events[1], StreamEvent::TextStart(_)));
    assert_eq!(delta(&events[2]), "Hello");
    assert!(matches!(events[3], StreamEvent::TextEnd(_)));
    assert!(matches!(events[4], StreamEvent::StreamEnd(_)));
}

#[laravel::test(app = app)]
async fn streaming_handles_tool_calls(_app: Application) {
    let _http = client::fake().with(
        "*",
        tool_call_streams(vec![
            chunk(
                "chatcmpl-123",
                json!({"role": "assistant", "tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "FixedNumberGenerator", "arguments": ""}}]}),
                Value::Null,
            ),
            chunk("chatcmpl-123", json!({"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}), Value::Null),
            last("chatcmpl-123", "tool_calls", 10, 5),
        ]),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    let tool_calls = of_kind(&events, "tool_call");
    assert!(!tool_calls.is_empty());
    let StreamEvent::ToolCall(call) = tool_calls[0] else { unreachable!() };
    assert_eq!(call.tool_call.name, "FixedNumberGenerator");
    assert!(!of_kind(&events, "tool_result").is_empty());
    assert_eq!(of_kind(&events, "stream_end").len(), 1);
    let end = stream_end(&events);
    assert_eq!(end.reason, FinishReason::Stop.as_str());
    assert_eq!(end.usage.input_tokens, 30);
    assert_eq!(end.usage.output_tokens, 15);
}

#[laravel::test(app = app)]
async fn streaming_emits_the_tool_input_as_it_arrives_before_the_tool_call(_app: Application) {
    let _http = client::fake().with(
        "*",
        tool_call_streams(vec![
            // The opening chunk carries an empty arguments fragment, which carries no delta...
            chunk(
                "chatcmpl-123",
                json!({"role": "assistant", "tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "FixedNumberGenerator", "arguments": ""}}]}),
                Value::Null,
            ),
            chunk("chatcmpl-123", json!({"tool_calls": [{"index": 0, "function": {"arguments": "{\"sta"}}]}), Value::Null),
            chunk("chatcmpl-123", json!({"tool_calls": [{"index": 0, "function": {"arguments": "rt\":1}"}}]}), Value::Null),
            last("chatcmpl-123", "tool_calls", 10, 5),
        ]),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    assert_eq!(
        tool_input_events(&events),
        vec![
            json!(["start", "call_1", "FixedNumberGenerator"]),
            json!(["delta", "call_1", "{\"sta"]),
            json!(["delta", "call_1", "rt\":1}"]),
            json!(["call", "call_1", {"start": 1}]),
        ]
    );
}

#[laravel::test(app = app)]
async fn streaming_captures_usage(_app: Application) {
    let _http = client::fake().with(
        "*",
        sse_response(&[chunk("chatcmpl-123", json!({"role": "assistant", "content": "Hi"}), Value::Null), last("chatcmpl-123", "stop", 10, 5)]),
    );

    let events = collect_stream_events(AssistantAgent).await.unwrap();

    let end = stream_end(&events);
    assert_eq!(end.usage.input_tokens, 10);
    assert_eq!(end.usage.output_tokens, 5);
}

#[laravel::test(app = app)]
async fn streaming_error_event_stops_stream(_app: Application) {
    let _http =
        client::fake().with("*", sse_response(&[json!({"error": {"code": "server_error", "message": "Internal server error"}})]));

    let error = collect_stream_events(AssistantAgent).await.expect_err("the stream should fail");

    let Error::Stream(Some(event)) = &error else { panic!("expected a stream error event, got {error:?}") };
    assert_eq!(event.kind, "server_error");
    assert_eq!(event.message, "Internal server error");
}

#[laravel::test]
async fn streaming_finish_reason_maps_correctly() {
    let cases = [
        ("stop", FinishReason::Stop),
        ("tool_calls", FinishReason::ToolCalls),
        ("length", FinishReason::Length),
        ("model_length", FinishReason::Length),
        ("content_filter", FinishReason::ContentFilter),
        ("error", FinishReason::Error),
        ("unknown_reason", FinishReason::Unknown),
    ];

    for (api_reason, expected) in cases {
        app()
            .scope(async || {
                let _http = client::fake().with(
                    "*",
                    sse_response(&[
                        chunk("chatcmpl-123", json!({"role": "assistant", "content": "Hello"}), Value::Null),
                        last("chatcmpl-123", api_reason, 10, 5),
                    ]),
                );

                let events = collect_stream_events(AssistantAgent).await.unwrap();

                assert_eq!(stream_end(&events).reason, expected.as_str(), "{api_reason}");
            })
            .await;
    }
}

//! Ported from tests/Feature/Providers/Ollama/StreamingTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Error;
use laravel_ai_rs::responses::data::FinishReason;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::{StreamEnd, ToolCall};
use serde_json::{Value, json};

use crate::common::agents::{AssistantAgent, ProviderOptionsWithToolsAgent};
use crate::{app, chat_chunk, chat_chunk_with_tool_calls, collect_stream_events, ndjson_response, text_chunk, tool_call_chunk};

fn delta(event: &StreamEvent) -> &str {
    match event {
        StreamEvent::TextDelta(e) => &e.delta,
        other => panic!("expected a text delta, got {other:?}"),
    }
}

fn stream_ends(events: &[StreamEvent]) -> Vec<&StreamEnd> {
    events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::StreamEnd(end) => Some(end),
            _ => None,
        })
        .collect()
}

fn tool_calls(events: &[StreamEvent]) -> Vec<&ToolCall> {
    events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::ToolCall(call) => Some(call),
            _ => None,
        })
        .collect()
}

fn done(usage: Option<(u64, u64)>) -> Value {
    chat_chunk("", true, Some("stop"), usage)
}

/// The tool call stream, then the follow-up text.
fn tool_call_streams(first: Vec<Value>, follow_up: &str, usage: Option<(u64, u64)>) -> client::Sequence {
    client::sequence().push(ndjson_response(&first)).push(ndjson_response(&[text_chunk(follow_up), done(usage)]))
}

async fn stream_error(payload: Value) -> laravel_ai_rs::streaming::events::Error {
    let _http = client::fake().with("*", client::response().body(format!("{payload}\n")));

    let error = collect_stream_events(AssistantAgent).await.expect_err("the stream should fail");

    let Error::Stream(Some(event)) = error else { panic!("expected a stream error event, got {error:?}") };
    *event
}

#[laravel::test(app = app)]
async fn streaming_emits_text_events(_app: Application) {
    let _http = client::fake().with(
        "*",
        ndjson_response(&[text_chunk("Hello"), text_chunk(" world"), done(Some((10, 5)))]).header("Content-Type", "application/x-ndjson"),
    );

    let events = collect_stream_events(AssistantAgent).await.unwrap();

    assert!(matches!(events[0], StreamEvent::StreamStart(_)), "{:?}", events[0]);
    assert!(matches!(events[1], StreamEvent::TextStart(_)), "{:?}", events[1]);
    assert_eq!(delta(&events[2]), "Hello");
    assert_eq!(delta(&events[3]), " world");
    assert!(matches!(events[events.len() - 2], StreamEvent::TextEnd(_)), "{:?}", events[events.len() - 2]);
    assert!(matches!(events[events.len() - 1], StreamEvent::StreamEnd(_)), "{:?}", events[events.len() - 1]);
}

#[laravel::test(app = app)]
async fn streaming_request_sets_stream_to_true(_app: Application) {
    let http = client::fake().with("*", ndjson_response(&[text_chunk("Hello"), done(None)]));

    collect_stream_events(AssistantAgent).await.unwrap();

    assert_eq!(crate::body(&http.sent()[0])["stream"], true);
}

#[laravel::test(app = app)]
async fn streaming_handles_tool_calls(_app: Application) {
    let _http = client::fake().with(
        "*",
        tool_call_streams(
            vec![chat_chunk_with_tool_calls(vec![tool_call_chunk("call_1", "FixedNumberGenerator", json!({}), None)], true)],
            "The number is 72019",
            Some((20, 10)),
        ),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    let calls = tool_calls(&events);
    assert!(!calls.is_empty());
    assert_eq!(calls[0].tool_call.name, "FixedNumberGenerator");
    assert_eq!(calls[0].tool_call.id, "call_1");
}

#[laravel::test(app = app)]
async fn streaming_error_event_stops_stream_with_string_payload(_app: Application) {
    let error = stream_error(json!({"error": "model not found"})).await;

    assert_eq!(error.kind, "unknown_error");
    assert_eq!(error.message, "model not found");
}

#[laravel::test(app = app)]
async fn streaming_error_event_also_handles_structured_payload(_app: Application) {
    let error = stream_error(json!({"error": {"code": "model_error", "message": "Model not found"}})).await;

    assert_eq!(error.kind, "model_error");
    assert_eq!(error.message, "Model not found");
}

#[laravel::test(app = app)]
async fn streaming_ignores_a_tool_call_without_a_function(_app: Application) {
    let _http = client::fake().with("*", ndjson_response(&[chat_chunk_with_tool_calls(vec![json!({"id": "call_1"})], true)]));

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    assert!(tool_calls(&events).is_empty());
}

#[laravel::test(app = app)]
async fn streaming_generates_fallback_id_when_tool_call_has_no_id(_app: Application) {
    let _http = client::fake().with(
        "*",
        tool_call_streams(
            vec![json!({
                "model": "llama3.1:8b",
                "message": {
                    "role": "assistant",
                    "content": "",
                    // No "id": Ollama sometimes omits it.
                    "tool_calls": [{"function": {"name": "FixedNumberGenerator", "arguments": {}}}],
                },
                "done_reason": "tool_calls",
                "done": true,
                "prompt_eval_count": 1,
                "eval_count": 1,
            })],
            "done",
            None,
        ),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    let calls = tool_calls(&events);
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].tool_call.name, "FixedNumberGenerator");
    assert!(!calls[0].tool_call.id.is_empty());
}

#[laravel::test(app = app)]
async fn streaming_keeps_every_tool_call_when_each_arrives_in_its_own_chunk(_app: Application) {
    let _http = client::fake().with(
        "*",
        tool_call_streams(
            vec![
                chat_chunk_with_tool_calls(vec![tool_call_chunk("call_1", "FixedNumberGenerator", json!({"foo": "bar"}), Some(0))], false),
                chat_chunk_with_tool_calls(vec![tool_call_chunk("call_2", "FixedNumberGenerator", json!({"baz": "qux"}), Some(1))], false),
                done(None),
            ],
            "done",
            None,
        ),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    let calls = tool_calls(&events);
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].tool_call.id, "call_1");
    assert_eq!(Value::Object(calls[0].tool_call.arguments.clone()), json!({"foo": "bar"}));
    assert_eq!(calls[1].tool_call.id, "call_2");
    assert_eq!(Value::Object(calls[1].tool_call.arguments.clone()), json!({"baz": "qux"}));
}

#[laravel::test(app = app)]
async fn streaming_keeps_tool_calls_sent_together_in_one_chunk(_app: Application) {
    let _http = client::fake().with(
        "*",
        tool_call_streams(
            vec![chat_chunk_with_tool_calls(
                vec![
                    tool_call_chunk("call_1", "FixedNumberGenerator", json!({"foo": "bar"}), None),
                    tool_call_chunk("call_2", "FixedNumberGenerator", json!({"baz": "qux"}), None),
                ],
                true,
            )],
            "done",
            None,
        ),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    let calls = tool_calls(&events);
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].tool_call.id, "call_1");
    assert_eq!(calls[1].tool_call.id, "call_2");
}

#[laravel::test(app = app)]
async fn streaming_captures_usage_from_final_chunk(_app: Application) {
    let _http = client::fake().with("*", ndjson_response(&[text_chunk("Hello"), done(Some((42, 10)))]));

    let events = collect_stream_events(AssistantAgent).await.unwrap();

    let end = stream_ends(&events)[0];
    assert_eq!(end.usage.input_tokens, 42);
    assert_eq!(end.usage.output_tokens, 10);
}

#[laravel::test(app = app)]
async fn streaming_emits_exactly_one_stream_end_across_a_tool_loop(_app: Application) {
    let _http = client::fake().with(
        "*",
        tool_call_streams(
            vec![chat_chunk_with_tool_calls(vec![tool_call_chunk("call_1", "FixedNumberGenerator", json!({}), None)], true)],
            "The number is 72019",
            Some((20, 10)),
        ),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    let ends = stream_ends(&events);
    assert_eq!(ends.len(), 1);
    assert!(matches!(events.last(), Some(StreamEvent::StreamEnd(_))));
    assert_eq!(ends[0].reason, FinishReason::Stop.as_str());
    assert_eq!(ends[0].usage.input_tokens, 30);
    assert_eq!(ends[0].usage.output_tokens, 15);
}

#[laravel::test]
async fn streaming_finish_reason_maps_correctly() {
    let cases = [
        ("stop", FinishReason::Stop),
        ("tool_calls", FinishReason::ToolCalls),
        ("length", FinishReason::Length),
        ("unknown_reason", FinishReason::Unknown),
    ];

    for (done_reason, expected) in cases {
        app()
            .scope(async || {
                let _http = client::fake().with(
                    "*",
                    ndjson_response(&[text_chunk("Hello"), chat_chunk("", true, Some(done_reason), Some((10, 5)))])
                        .header("Content-Type", "application/x-ndjson"),
                );

                let events = collect_stream_events(AssistantAgent).await.unwrap();

                assert_eq!(stream_ends(&events)[0].reason, expected.as_str(), "{done_reason}");
            })
            .await;
    }
}

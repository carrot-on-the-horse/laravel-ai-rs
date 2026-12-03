//! Ported from tests/Feature/Providers/DeepSeek/StreamingTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Error;
use laravel_ai_rs::responses::data::FinishReason;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::StreamEnd;
use serde_json::json;

use crate::common::agents::{AssistantAgent, ProviderOptionsWithToolsAgent};
use crate::common::streaming::{collect_stream_events, first, of_kind, tool_input_events};
use crate::helpers::{self, HOST, chunk, chunk_finish, chunk_tool_call_delta, chunk_tool_call_start, done, sse_response, usage};

fn stream_end(events: &[StreamEvent]) -> &StreamEnd {
    match first(events, "stream_end") {
        StreamEvent::StreamEnd(end) => end,
        _ => unreachable!(),
    }
}

fn second_turn() -> client::FakeResponse {
    sse_response(&[chunk(json!({"role": "assistant", "content": "The number is 72019"})), chunk_finish("stop", usage(20, 10)), done()])
}

#[laravel::test(app = helpers::app)]
async fn streaming_emits_text_events(_app: Application) {
    let _http = client::fake().with(
        HOST,
        sse_response(&[
            chunk(json!({"role": "assistant", "content": "Hello"})),
            chunk(json!({"content": " world"})),
            chunk_finish("stop", usage(10, 5)),
            done(),
        ]),
    );

    let events = collect_stream_events(AssistantAgent, "deepseek").await.unwrap();

    assert!(matches!(events[0], StreamEvent::StreamStart(_)));
    assert!(matches!(events[1], StreamEvent::TextStart(_)));
    assert!(matches!(&events[2], StreamEvent::TextDelta(d) if d.delta == "Hello"));
    assert!(matches!(&events[3], StreamEvent::TextDelta(d) if d.delta == " world"));
    assert!(matches!(events[events.len() - 2], StreamEvent::TextEnd(_)));
    assert!(matches!(events[events.len() - 1], StreamEvent::StreamEnd(_)));
}

#[laravel::test(app = helpers::app)]
async fn streaming_handles_tool_calls(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::sequence()
            .push(sse_response(&[
                chunk_tool_call_start(0, "call_1", "FixedNumberGenerator"),
                chunk_tool_call_delta(0, "{}"),
                chunk_finish("tool_calls", usage(10, 5)),
                done(),
            ]))
            .push(second_turn()),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent, "deepseek").await.unwrap();

    let calls: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::ToolCall(c) => Some(&c.tool_call),
            _ => None,
        })
        .collect();
    assert!(!calls.is_empty());
    assert_eq!(calls[0].name, "FixedNumberGenerator");
    assert_eq!(calls[0].id, "call_1");
}

#[laravel::test(app = helpers::app)]
async fn streaming_tool_loop_emits_a_single_stream_end_with_accumulated_usage(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::sequence()
            .push(sse_response(&[
                chunk_tool_call_start(0, "call_1", "FixedNumberGenerator"),
                chunk_tool_call_delta(0, "{}"),
                chunk_finish("tool_calls", usage(10, 5)),
                done(),
            ]))
            .push(second_turn()),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent, "deepseek").await.unwrap();

    assert_eq!(of_kind(&events, "stream_end").len(), 1);
    let end = stream_end(&events);
    assert_eq!(end.reason, FinishReason::Stop.as_str());
    assert_eq!(end.usage.input_tokens, 30);
    assert_eq!(end.usage.output_tokens, 15);
}

#[laravel::test(app = helpers::app)]
async fn streaming_emits_the_tool_input_as_it_arrives_before_the_tool_call(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::sequence()
            .push(sse_response(&[
                chunk_tool_call_start(0, "call_1", "FixedNumberGenerator"),
                chunk_tool_call_delta(0, ""),
                chunk_tool_call_delta(0, "{\"sta"),
                chunk_tool_call_delta(0, "rt\":1}"),
                chunk_finish("tool_calls", usage(10, 5)),
                done(),
            ]))
            .push(second_turn()),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent, "deepseek").await.unwrap();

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

#[laravel::test(app = helpers::app)]
async fn streaming_error_event_stops_stream(_app: Application) {
    let _http = client::fake().with(HOST, sse_response(&[json!({"error": {"code": "rate_limit_exceeded", "message": "Rate limit exceeded"}})]));

    let error = collect_stream_events(AssistantAgent, "deepseek").await.expect_err("the stream should fail");

    let Error::Stream(Some(event)) = &error else { panic!("expected a stream error event, got {error:?}") };
    assert_eq!(event.kind, "rate_limit_exceeded");
    assert_eq!(event.message, "Rate limit exceeded");
}

#[laravel::test(app = helpers::app)]
async fn streaming_captures_usage_from_final_chunk(_app: Application) {
    let _http =
        client::fake().with(HOST, sse_response(&[chunk(json!({"role": "assistant", "content": "Hello"})), chunk_finish("stop", usage(42, 10)), done()]));

    let events = collect_stream_events(AssistantAgent, "deepseek").await.unwrap();

    let end = stream_end(&events);
    assert_eq!(end.usage.input_tokens, 42);
    assert_eq!(end.usage.output_tokens, 10);
}

#[laravel::test(app = helpers::app)]
async fn streaming_captures_cache_hit_and_reasoning_tokens(_app: Application) {
    let _http = client::fake().with(
        HOST,
        sse_response(&[
            chunk(json!({"role": "assistant", "content": "Hello"})),
            chunk_finish(
                "stop",
                Some(json!({
                    "prompt_tokens": 100,
                    "completion_tokens": 50,
                    "prompt_cache_hit_tokens": 30,
                    "prompt_cache_miss_tokens": 70,
                    "total_tokens": 150,
                    "completion_tokens_details": {"reasoning_tokens": 12},
                })),
            ),
            done(),
        ]),
    );

    let events = collect_stream_events(AssistantAgent, "deepseek").await.unwrap();

    let end = stream_end(&events);
    assert_eq!(end.usage.input_tokens, 100);
    assert_eq!(end.usage.output_tokens, 50);
    assert_eq!(end.usage.cache_read_input_tokens, Some(30));
    assert_eq!(end.usage.cache_write_input_tokens, None);
    assert_eq!(end.usage.reasoning_tokens, Some(12));
}

#[laravel::test(app = helpers::app)]
async fn streaming_finish_reason_maps_correctly(app: Application) {
    for (api_reason, expected) in [
        ("stop", FinishReason::Stop),
        ("tool_calls", FinishReason::ToolCalls),
        ("length", FinishReason::Length),
        ("content_filter", FinishReason::ContentFilter),
        ("unknown_reason", FinishReason::Unknown),
    ] {
        app.scope(async || {
            let _http = client::fake().with(
                HOST,
                sse_response(&[chunk(json!({"role": "assistant", "content": "Hello"})), chunk_finish(api_reason, usage(10, 5)), done()]),
            );

            let events = collect_stream_events(AssistantAgent, "deepseek").await.unwrap();

            assert_eq!(stream_end(&events).reason, expected.as_str(), "{api_reason}");
        })
        .await;
    }
}

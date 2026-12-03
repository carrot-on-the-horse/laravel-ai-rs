//! Ported from tests/Feature/Providers/Groq/StreamingTest.php.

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

    let events = collect_stream_events(AssistantAgent, "groq").await.unwrap();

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

    let events = collect_stream_events(ProviderOptionsWithToolsAgent, "groq").await.unwrap();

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
async fn streaming_tool_call_loop_emits_a_single_accumulated_stream_end(_app: Application) {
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

    let events = collect_stream_events(ProviderOptionsWithToolsAgent, "groq").await.unwrap();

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

    let events = collect_stream_events(ProviderOptionsWithToolsAgent, "groq").await.unwrap();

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

    let error = collect_stream_events(AssistantAgent, "groq").await.expect_err("the stream should fail");

    let Error::Stream(Some(event)) = &error else { panic!("expected a stream error event, got {error:?}") };
    assert_eq!(event.kind, "rate_limit_exceeded");
    assert_eq!(event.message, "Rate limit exceeded");
}

#[laravel::test(app = helpers::app)]
async fn streaming_captures_usage_from_final_chunk(_app: Application) {
    let _http =
        client::fake().with(HOST, sse_response(&[chunk(json!({"role": "assistant", "content": "Hello"})), chunk_finish("stop", usage(42, 10)), done()]));

    let events = collect_stream_events(AssistantAgent, "groq").await.unwrap();

    let end = stream_end(&events);
    assert_eq!(end.usage.input_tokens, 42);
    assert_eq!(end.usage.output_tokens, 10);
}

#[laravel::test(app = helpers::app)]
async fn streaming_captures_reasoning_tokens(_app: Application) {
    let _http = client::fake().with(
        HOST,
        sse_response(&[
            chunk(json!({"role": "assistant", "content": "The answer is 4."})),
            chunk_finish(
                "stop",
                Some(json!({"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150, "completion_tokens_details": {"reasoning_tokens": 20}})),
            ),
            done(),
        ]),
    );

    let events = collect_stream_events(AssistantAgent, "groq").await.unwrap();

    let end = stream_end(&events);
    assert_eq!(end.usage.input_tokens, 100);
    assert_eq!(end.usage.output_tokens, 50);
    assert_eq!(end.usage.reasoning_tokens, Some(20));
}

#[laravel::test(app = helpers::app)]
async fn streaming_emits_provider_tool_events_for_executed_built_in_tools(_app: Application) {
    let running = json!({"name": "python", "index": 0, "type": "function", "arguments": "print(1 + 1)"});
    let mut finished = running.clone();
    finished["output"] = "2\n".into();
    finished["code_results"] = json!([{"text": "2"}]);
    let _http = client::fake().with(
        HOST,
        sse_response(&[
            chunk(json!({"executed_tools": [running]})),
            chunk(json!({"executed_tools": [finished]})),
            chunk(json!({"content": "2"})),
            chunk_finish("stop", usage(10, 5)),
            done(),
        ]),
    );

    let events = collect_stream_events(AssistantAgent, "groq").await.unwrap();

    let tools: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::ProviderToolEvent(event) => Some(event),
            _ => None,
        })
        .collect();
    assert_eq!(tools.len(), 2);
    assert_eq!(tools[0].kind, "python");
    assert_eq!(tools[0].status, "in_progress");
    assert_eq!(tools[1].status, "completed");
    assert_eq!(tools[1].data, finished);
    assert_eq!(tools[1].provider, "groq");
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

            let events = collect_stream_events(AssistantAgent, "groq").await.unwrap();

            assert_eq!(stream_end(&events).reason, expected.as_str(), "{api_reason}");
        })
        .await;
    }
}

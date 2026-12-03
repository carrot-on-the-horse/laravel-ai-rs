//! Ported from tests/Feature/Providers/Xai/StreamingTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::Error;
use laravel_ai_rs::responses::data::FinishReason;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::StreamEnd;
use serde_json::{Value, json};

use crate::common::agents::{AssistantAgent, ProviderOptionsWithToolsAgent};
use crate::common::streaming::{collect_stream_events, first, tool_input_events};
use crate::helpers::{self, MODEL, sse_response};

fn created(id: &str) -> Value {
    json!({"type": "response.created", "response": {"id": id, "model": MODEL}})
}

fn delta(text: &str) -> Value {
    json!({"type": "response.output_text.delta", "delta": text})
}

fn text_done() -> Value {
    json!({"type": "response.output_text.done"})
}

fn usage(input: u64, output: u64, cached: u64, reasoning: u64) -> Value {
    json!({
        "input_tokens": input,
        "output_tokens": output,
        "input_tokens_details": {"cached_tokens": cached},
        "output_tokens_details": {"reasoning_tokens": reasoning},
    })
}

fn message(text: &str) -> Value {
    json!({"type": "message", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": text}]})
}

fn completed(id: &str, output: Value, usage: Value) -> Value {
    json!({"type": "response.completed", "response": {"id": id, "status": "completed", "output": output, "usage": usage}})
}

fn stream_end(events: &[StreamEvent]) -> &StreamEnd {
    match first(events, "stream_end") {
        StreamEvent::StreamEnd(end) => end,
        _ => unreachable!(),
    }
}

fn function_call_turn(arguments: &[&str], done: &str, cached: u64) -> FakeResponse {
    let call = json!({"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "FixedNumberGenerator"});
    let mut events = vec![created("resp_123"), json!({"type": "response.output_item.added", "output_index": 0, "item": call})];
    events.extend(arguments.iter().map(|delta| json!({"type": "response.function_call_arguments.delta", "item_id": "fc_1", "delta": delta})));
    events.push(json!({"type": "response.function_call_arguments.done", "item_id": "fc_1", "arguments": done}));
    let mut item = call.clone();
    item["status"] = "completed".into();
    item["arguments"] = done.into();
    events.push(completed("resp_123", json!([item]), usage(10, 5, cached, 0)));
    sse_response(&events)
}

fn text_turn(cached: u64) -> FakeResponse {
    sse_response(&[
        created("resp_456"),
        delta("The number is 72019"),
        text_done(),
        completed("resp_456", json!([message("")]), usage(20, 10, cached, 0)),
    ])
}

#[laravel::test(app = helpers::app)]
async fn streaming_emits_text_events(_app: Application) {
    let _http = client::fake().with(
        "*",
        sse_response(&[
            created("resp_123"),
            delta("Hello"),
            delta(" world"),
            text_done(),
            completed("resp_123", json!([message("")]), usage(10, 5, 0, 0)),
        ]),
    );

    let events = collect_stream_events(AssistantAgent, "xai").await.unwrap();

    assert!(matches!(events[0], StreamEvent::StreamStart(_)));
    assert!(matches!(events[1], StreamEvent::TextStart(_)));
    assert!(matches!(&events[2], StreamEvent::TextDelta(d) if d.delta == "Hello"));
    assert!(matches!(&events[3], StreamEvent::TextDelta(d) if d.delta == " world"));
    assert!(matches!(events[4], StreamEvent::TextEnd(_)));
    assert!(matches!(events[5], StreamEvent::StreamEnd(_)));
}

#[laravel::test(app = helpers::app)]
async fn streaming_emits_reasoning_events(app: Application) {
    for event_type in ["response.reasoning_summary_text.delta", "response.reasoning_text.delta"] {
        let events = app
            .scope(async || {
                let _http = client::fake().with(
                    "*",
                    sse_response(&[
                        created("resp_123"),
                        json!({"type": event_type, "delta": "Let me think...", "item_id": "rs_1"}),
                        json!({"type": "response.output_item.done", "item": {"type": "reasoning", "id": "rs_1", "summary": []}}),
                        delta("Answer"),
                        text_done(),
                        completed("resp_123", json!([message("Answer")]), usage(10, 5, 0, 3)),
                    ]),
                );
                collect_stream_events(AssistantAgent, "xai").await.unwrap()
            })
            .await;

        assert!(events.iter().any(|e| matches!(e, StreamEvent::ReasoningStart(_))), "{event_type}");
        assert!(events.iter().any(|e| matches!(e, StreamEvent::ReasoningEnd(_))), "{event_type}");
        assert!(matches!(first(&events, "reasoning_delta"), StreamEvent::ReasoningDelta(d) if d.delta == "Let me think..."), "{event_type}");
    }
}

#[laravel::test(app = helpers::app)]
async fn streaming_emits_citation_events_from_the_completed_response(_app: Application) {
    let _http = client::fake().with(
        "*",
        sse_response(&[
            created("resp_123"),
            delta("Here are sources"),
            text_done(),
            completed(
                "resp_123",
                json!([{"type": "message", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": "Here are sources", "annotations": [
                    {"type": "url_citation", "url": "https://example.com/one", "title": "Example One", "start_index": 0, "end_index": 10},
                    {"type": "url_citation", "url": "https://example.com/two", "title": "Example Two", "start_index": 11, "end_index": 25},
                ]}]}]),
                usage(10, 5, 0, 0),
            ),
        ]),
    );

    let events = collect_stream_events(AssistantAgent, "xai").await.unwrap();

    let StreamEvent::TextStart(text_start) = first(&events, "text_start") else { unreachable!() };
    let citations: Vec<_> = events.iter().filter_map(|e| if let StreamEvent::Citation(c) = e { Some(c) } else { None }).collect();
    assert_eq!(citations.len(), 2);
    assert_eq!(citations[0].message_id, text_start.message_id);
    assert_eq!(citations[1].message_id, text_start.message_id);
    assert_eq!(citations[0].citation.url, "https://example.com/one");
    assert_eq!(citations[0].citation.title.as_deref(), Some("Example One"));
    assert_eq!(citations[0].citation.start_index, Some(0));
    assert_eq!(citations[1].citation.url, "https://example.com/two");
}

#[laravel::test(app = helpers::app)]
async fn streaming_starts_a_new_text_part_after_each_text_end_in_the_same_step(_app: Application) {
    let _http = client::fake().with(
        "*",
        sse_response(&[
            created("resp_123"),
            delta("First"),
            text_done(),
            delta("Second"),
            text_done(),
            completed("resp_123", json!([message("FirstSecond")]), usage(10, 5, 0, 0)),
        ]),
    );

    let events = collect_stream_events(AssistantAgent, "xai").await.unwrap();

    let starts: Vec<&str> = events.iter().filter_map(|e| if let StreamEvent::TextStart(s) = e { Some(s.message_id.as_str()) } else { None }).collect();
    let ends: Vec<&str> = events.iter().filter_map(|e| if let StreamEvent::TextEnd(s) = e { Some(s.message_id.as_str()) } else { None }).collect();
    let deltas: Vec<&str> = events.iter().filter_map(|e| if let StreamEvent::TextDelta(s) = e { Some(s.message_id.as_str()) } else { None }).collect();
    assert_eq!(starts.len(), 2);
    assert_eq!(ends.len(), 2);
    assert_eq!(deltas.len(), 2);
    assert_ne!(starts[0], starts[1]);
    assert_eq!(ends, starts);
    assert_eq!(deltas, starts);
}

#[laravel::test(app = helpers::app)]
async fn streaming_handles_tool_calls(_app: Application) {
    let _http = client::fake().with("*", client::sequence().push(function_call_turn(&["{}"], "{}", 0)).push(text_turn(0)));

    let events = collect_stream_events(ProviderOptionsWithToolsAgent, "xai").await.unwrap();

    let calls: Vec<_> = events.iter().filter_map(|e| if let StreamEvent::ToolCall(c) = e { Some(c) } else { None }).collect();
    assert!(!calls.is_empty());
    assert_eq!(calls[0].tool_call.name, "FixedNumberGenerator");
    assert!(events.iter().any(|e| matches!(e, StreamEvent::ToolResult(_))));
}

#[laravel::test(app = helpers::app)]
async fn streaming_emits_the_tool_input_as_it_arrives_before_the_tool_call(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::sequence().push(function_call_turn(&["", "{\"sta", "rt\":1}"], "{\"start\":1}", 0)).push(text_turn(0)),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent, "xai").await.unwrap();

    assert_eq!(
        tool_input_events(&events),
        vec![
            json!(["start", "fc_1", "FixedNumberGenerator"]),
            json!(["delta", "fc_1", "{\"sta"]),
            json!(["delta", "fc_1", "rt\":1}"]),
            json!(["call", "fc_1", {"start": 1}]),
        ]
    );
}

#[laravel::test(app = helpers::app)]
async fn streaming_tool_loop_emits_a_single_stream_end_with_accumulated_usage(_app: Application) {
    let _http = client::fake().with("*", client::sequence().push(function_call_turn(&["{}"], "{}", 2)).push(text_turn(8)));

    let events = collect_stream_events(ProviderOptionsWithToolsAgent, "xai").await.unwrap();

    assert_eq!(events.iter().filter(|e| matches!(e, StreamEvent::StreamEnd(_))).count(), 1);
    let end = stream_end(&events);
    assert_eq!(end.reason, FinishReason::Stop.as_str());
    assert_eq!(end.usage.input_tokens, 30);
    assert_eq!(end.usage.output_tokens, 15);
    assert_eq!(end.usage.cache_read_input_tokens, Some(10));
}

#[laravel::test(app = helpers::app)]
async fn streaming_captures_usage(_app: Application) {
    let _http = client::fake().with(
        "*",
        sse_response(&[created("resp_123"), delta("Hi"), text_done(), completed("resp_123", json!([message("")]), usage(10, 5, 2, 3))]),
    );

    let events = collect_stream_events(AssistantAgent, "xai").await.unwrap();

    let end = stream_end(&events);
    assert_eq!(end.usage.input_tokens, 10);
    assert_eq!(end.usage.output_tokens, 8);
    assert_eq!(end.usage.cache_read_input_tokens, Some(2));
    assert_eq!(end.usage.reasoning_tokens, Some(3));
}

#[laravel::test(app = helpers::app)]
async fn streaming_error_event_stops_stream(_app: Application) {
    let _http = client::fake().with("*", sse_response(&[json!({"type": "error", "error": {"code": "server_error", "message": "Internal server error"}})]));

    let error = collect_stream_events(AssistantAgent, "xai").await.expect_err("the stream should fail");

    let Error::Stream(Some(event)) = &error else { panic!("expected a stream error event, got {error:?}") };
    assert_eq!(event.kind, "server_error");
    assert_eq!(event.message, "Internal server error");
}

#[laravel::test(app = helpers::app)]
async fn streaming_finish_reason_maps_correctly(app: Application) {
    let cases = [
        ("completed message maps to Stop", "completed", "message", FinishReason::Stop),
        ("completed function_call maps to ToolCalls", "completed", "function_call", FinishReason::ToolCalls),
        ("incomplete maps to Length", "incomplete", "message", FinishReason::Length),
        ("failed maps to Error", "failed", "message", FinishReason::Error),
        ("unknown status maps to Unknown", "mystery_status", "message", FinishReason::Unknown),
        ("completed unknown type maps to Unknown", "completed", "mystery_output", FinishReason::Unknown),
    ];

    for (name, status, ty, expected) in cases {
        let reason = app
            .scope(async || {
                let _http = client::fake().with(
                    "*",
                    sse_response(&[
                        created("resp_123"),
                        delta("Hello"),
                        text_done(),
                        json!({"type": "response.completed", "response": {
                            "id": "resp_123",
                            "status": status,
                            "output": [{"type": ty, "status": status, "role": "assistant", "content": [{"type": "output_text", "text": ""}]}],
                            "usage": usage(10, 5, 0, 0),
                        }}),
                    ]),
                );
                let events = collect_stream_events(AssistantAgent, "xai").await.unwrap();
                stream_end(&events).reason.clone()
            })
            .await;

        assert_eq!(reason, expected.as_str(), "{name}");
    }
}

#[laravel::test(app = helpers::app)]
async fn streaming_emits_provider_tool_events_for_code_interpreter_code_deltas(_app: Application) {
    let _http = client::fake().with(
        "*",
        sse_response(&[
            created("resp_123"),
            json!({"type": "response.code_interpreter_call_code.delta", "item_id": "ci_1", "output_index": 0, "delta": "print(1)"}),
            json!({"type": "response.code_interpreter_call_code.done", "item_id": "ci_1", "output_index": 0, "code": "print(1)"}),
            delta("1"),
            text_done(),
            completed("resp_123", json!([message("1")]), usage(10, 5, 0, 0)),
        ]),
    );

    let events = collect_stream_events(AssistantAgent, "xai").await.unwrap();

    let provider_events: Vec<_> = events.iter().filter_map(|e| if let StreamEvent::ProviderToolEvent(p) = e { Some(p) } else { None }).collect();
    let statuses: Vec<&str> = provider_events.iter().map(|e| e.status.as_str()).collect();
    assert_eq!(statuses, ["code_delta", "code_done"]);
    assert_eq!(provider_events[0].kind, "code_interpreter_call");
    assert_eq!(provider_events[0].item_id, "ci_1");
}

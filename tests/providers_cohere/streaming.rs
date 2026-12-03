//! Ported from tests/Feature/Providers/Cohere/StreamingTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::responses::data::FinishReason;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::StreamEnd;
use laravel_ai_rs::{Error, Promptable};
use serde_json::{Value, json};

use crate::common::agents::{AssistantAgent, ProviderOptionsWithToolsAgent};
use crate::common::streaming::{of_kind, tool_input_events};
use crate::{collect_stream_events, request_body, stream_response, stream_text_events, stream_tool_call_events, text_app as app};

fn delta(event: &StreamEvent) -> &str {
    match event {
        StreamEvent::TextDelta(e) => &e.delta,
        StreamEvent::ReasoningDelta(e) => &e.delta,
        other => panic!("expected a delta, got {other:?}"),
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

/// The tool call stream, then the follow-up text.
fn tool_call_then_text(first: Vec<Value>, follow_up: &str) -> client::Sequence {
    client::sequence().push(stream_response(&first)).push(stream_response(&stream_text_events(&[follow_up])))
}

#[laravel::test(app = app)]
async fn streaming_emits_text_events(_app: Application) {
    let _http = client::fake().with("*", stream_response(&stream_text_events(&["Hello", " world"])));

    let events = collect_stream_events(AssistantAgent).await.unwrap();

    assert!(matches!(events[0], StreamEvent::StreamStart(_)), "{:?}", events[0]);
    assert!(matches!(events[1], StreamEvent::TextStart(_)), "{:?}", events[1]);
    assert_eq!(delta(&events[2]), "Hello");
    assert_eq!(delta(&events[3]), " world");
    assert!(matches!(events[4], StreamEvent::TextEnd(_)), "{:?}", events[4]);
    assert!(matches!(events[5], StreamEvent::StreamEnd(_)), "{:?}", events[5]);
    assert_eq!(events.len(), 6);
}

#[laravel::test(app = app)]
async fn streaming_captures_usage_and_finish_reason(_app: Application) {
    let _http = client::fake().with("*", stream_response(&stream_text_events(&["Hi"])));

    let events = collect_stream_events(AssistantAgent).await.unwrap();

    let Some(StreamEvent::StreamEnd(end)) = events.last() else { panic!("expected a stream end last, got {:?}", events.last()) };
    assert_eq!(end.reason, FinishReason::Stop.as_str());
    assert_eq!(end.usage.input_tokens, 20);
    assert_eq!(end.usage.output_tokens, 10);
}

#[laravel::test(app = app)]
async fn streaming_accumulates_tool_call_arguments_and_runs_the_tool(_app: Application) {
    let http = client::fake().with(
        "*",
        tool_call_then_text(
            stream_tool_call_events("FixedNumberGenerator", "get_number_ejj5xe67w3e1", &["{\"", "city", "\":", " \"", "Paris", "\"}"]),
            "The number is 72019",
        ),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    let calls: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::ToolCall(call) => Some(&call.tool_call),
            _ => None,
        })
        .collect();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "get_number_ejj5xe67w3e1");
    assert_eq!(calls[0].name, "FixedNumberGenerator");
    assert_eq!(Value::Object(calls[0].arguments.clone()), json!({"city": "Paris"}));
    assert_eq!(of_kind(&events, "tool_result").len(), 1);
    let ends = stream_ends(&events);
    assert_eq!(ends.len(), 1);
    assert_eq!(ends[0].reason, FinishReason::Stop.as_str());
    assert_eq!(ends[0].usage.input_tokens, 30);
    assert_eq!(ends[0].usage.output_tokens, 15);

    let follow_up = request_body(&http.sent()[1]);
    let tool = follow_up["messages"].as_array().unwrap().iter().find(|m| m["role"] == "tool").cloned().unwrap();
    assert_eq!(tool["tool_call_id"], "get_number_ejj5xe67w3e1");
}

#[laravel::test(app = app)]
async fn streaming_emits_the_tool_input_as_it_arrives_before_the_tool_call(_app: Application) {
    let _http = client::fake().with(
        "*",
        tool_call_then_text(stream_tool_call_events("FixedNumberGenerator", "get_number_ejj5xe67w3e1", &["", "{\"sta", "rt\":1}"]), "The number is 72019"),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    assert_eq!(
        tool_input_events(&events),
        vec![
            json!(["start", "get_number_ejj5xe67w3e1", "FixedNumberGenerator"]),
            json!(["delta", "get_number_ejj5xe67w3e1", "{\"sta"]),
            json!(["delta", "get_number_ejj5xe67w3e1", "rt\":1}"]),
            json!(["call", "get_number_ejj5xe67w3e1", {"start": 1}]),
        ]
    );
}

#[laravel::test(app = app)]
async fn streaming_fails_a_tool_call_the_length_limit_cut_off_instead_of_calling_it(_app: Application) {
    let mut events = stream_tool_call_events("FixedNumberGenerator", "call_1", &["{\"sta"]);
    events.pop();
    events.push(json!({"type": "message-end", "delta": {"finish_reason": "MAX_TOKENS", "usage": {"tokens": {"input_tokens": 10, "output_tokens": 5}}}}));
    let _http = client::fake().with("*", stream_response(&events));

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    assert_eq!(
        tool_input_events(&events),
        vec![json!(["start", "call_1", "FixedNumberGenerator"]), json!(["delta", "call_1", "{\"sta"]), json!(["error", "call_1", "{\"sta"])]
    );
}

#[laravel::test(app = app)]
async fn streaming_ignores_tool_plan_deltas(_app: Application) {
    let _http = client::fake().with("*", tool_call_then_text(stream_tool_call_events("FixedNumberGenerator", "call_1", &["{}"]), "Done"));

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    let deltas: Vec<&str> = of_kind(&events, "text_delta").into_iter().map(delta).collect();
    assert_eq!(deltas, vec!["Done"]);
}

#[laravel::test(app = app)]
async fn streaming_emits_reasoning_events_before_the_text(_app: Application) {
    let _http = client::fake().with(
        "*",
        stream_response(&[
            json!({"type": "message-start", "id": "msg_1", "delta": {"message": {"role": "assistant"}}}),
            json!({"type": "content-start", "index": 0, "delta": {"message": {"content": {"type": "thinking", "thinking": ""}}}}),
            json!({"type": "content-delta", "index": 0, "delta": {"message": {"content": {"thinking": "Let me "}}}}),
            json!({"type": "content-delta", "index": 0, "delta": {"message": {"content": {"thinking": "think..."}}}}),
            json!({"type": "content-end", "index": 0}),
            json!({"type": "content-start", "index": 1, "delta": {"message": {"content": {"type": "text", "text": ""}}}}),
            json!({"type": "content-delta", "index": 1, "delta": {"message": {"content": {"text": "Hello"}}}}),
            json!({"type": "content-end", "index": 1}),
            json!({"type": "message-end", "delta": {"finish_reason": "COMPLETE", "usage": {"tokens": {"input_tokens": 5, "output_tokens": 5}}}}),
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
}

#[laravel::test(app = app)]
async fn streaming_exposes_the_combined_reasoning_on_the_response(_app: Application) {
    let _http = client::fake().with(
        "*",
        stream_response(&[
            json!({"type": "content-delta", "index": 0, "delta": {"message": {"content": {"thinking": "Let me "}}}}),
            json!({"type": "content-delta", "index": 0, "delta": {"message": {"content": {"thinking": "think..."}}}}),
            json!({"type": "content-delta", "index": 1, "delta": {"message": {"content": {"text": "Hello"}}}}),
            json!({"type": "message-end", "delta": {"finish_reason": "COMPLETE", "usage": {"tokens": {"input_tokens": 5, "output_tokens": 5}}}}),
        ]),
    );

    let mut stream = AssistantAgent.stream("Hello").provider("cohere").await.unwrap();
    stream.each(|_| true).await.unwrap();

    let streamed = stream.streamed().unwrap();
    assert_eq!(streamed.reasoning, "Let me think...");
    assert_eq!(streamed.text, "Hello");
}

#[laravel::test(app = app)]
async fn streaming_error_event_stops_stream(_app: Application) {
    let _http = client::fake().with(
        "*",
        stream_response(&[
            json!({"type": "content-delta", "index": 0, "delta": {"message": {"content": {"text": "Hel"}}}}),
            json!({"type": "message-end", "delta": {"finish_reason": "TIMEOUT", "error": "Generation timed out"}}),
        ]),
    );

    let error = collect_stream_events(AssistantAgent).await.expect_err("the stream should fail");

    let Error::Stream(Some(event)) = &error else { panic!("expected a stream error event, got {error:?}") };
    assert_eq!(event.kind, "timeout");
    assert_eq!(event.message, "Generation timed out");
}

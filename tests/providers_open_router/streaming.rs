//! Ported from tests/Feature/Providers/OpenRouter/StreamingTest.php.

use std::sync::Arc;

use laravel::http::client;
use laravel::stream::StreamExt;
use laravel::testing::prelude::*;
use laravel_ai_rs::responses::data::FinishReason;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::StreamEnd;
use laravel_ai_rs::{Agent, Error, Promptable, Tool, agent};
use serde_json::{Value, json};

use crate::common::streaming::{collect_stream_events, of_kind, tool_input_events};
use crate::common::tools::FixedNumberGenerator;
use crate::helpers::{self, chunk, chunk_finish, chunk_tool_call_delta, chunk_tool_call_start, sse_response, usage};

fn stream_ends(events: &[StreamEvent]) -> Vec<&StreamEnd> {
    events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::StreamEnd(end) => Some(end),
            _ => None,
        })
        .collect()
}

/// A raw chunk of the PHP tests, with its own id.
fn raw(id: &str, delta: Value, finish_reason: Option<&str>, usage: Option<Value>) -> Value {
    let mut chunk = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "model": "anthropic/claude-sonnet-4.6",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
    });
    if let Some(usage) = usage {
        chunk["usage"] = usage;
    }
    chunk
}

fn number_agent() -> impl Agent {
    agent().with_tools([Arc::new(FixedNumberGenerator::default()) as Arc<dyn Tool>])
}

fn tool_call_turn(input: u64, output: u64) -> client::FakeResponse {
    sse_response(&[
        raw(
            "chatcmpl-1",
            json!({"role": "assistant", "tool_calls": [{"index": 0, "id": "call_123", "type": "function", "function": {"name": "FixedNumberGenerator", "arguments": ""}}]}),
            None,
            None,
        ),
        raw("chatcmpl-1", json!({"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}), None, None),
        raw("chatcmpl-1", json!([]), Some("tool_calls"), usage(input, output)),
    ])
}

fn answer_turn(input: u64, output: u64) -> client::FakeResponse {
    sse_response(&[
        raw("chatcmpl-2", json!({"role": "assistant", "content": "The number is 72019"}), None, None),
        raw("chatcmpl-2", json!([]), Some("stop"), usage(input, output)),
    ])
}

#[laravel::test(app = helpers::app)]
async fn streaming_emits_text_events(_app: Application) {
    let _http = client::fake().with(
        "*",
        sse_response(&[
            raw("chatcmpl-1", json!({"role": "assistant", "content": "Hello"}), None, None),
            raw("chatcmpl-1", json!({"content": " world"}), None, None),
            raw("chatcmpl-1", json!([]), Some("stop"), usage(5, 2)),
        ]),
    );

    let events = collect_stream_events(agent(), "openrouter").await.unwrap();

    for kind in ["stream_start", "text_start", "text_delta", "text_end", "stream_end"] {
        assert!(!of_kind(&events, kind).is_empty(), "no {kind} event");
    }
    let deltas: Vec<&str> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::TextDelta(d) => Some(d.delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(deltas[..2], ["Hello", " world"]);
}

#[laravel::test(app = helpers::app)]
async fn streaming_handles_tool_calls(_app: Application) {
    let _http = client::fake().with("*", client::sequence().push(tool_call_turn(5, 10)).push(answer_turn(20, 5)));

    let events = collect_stream_events(number_agent(), "openrouter").await.unwrap();

    let calls = of_kind(&events, "tool_call");
    assert_eq!(calls.len(), 1);
    assert!(matches!(calls[0], StreamEvent::ToolCall(call) if call.tool_call.name == "FixedNumberGenerator"));
    assert_eq!(of_kind(&events, "tool_result").len(), 1);
    let ends = stream_ends(&events);
    assert_eq!(ends.len(), 1);
    assert!(matches!(events.last(), Some(StreamEvent::StreamEnd(_))));
    assert_eq!(ends[0].reason, FinishReason::Stop.as_str());
}

#[laravel::test(app = helpers::app)]
async fn streaming_emits_the_tool_input_as_it_arrives_before_the_tool_call(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::sequence()
            .push(sse_response(&[
                chunk_tool_call_start(0, "call_123", "FixedNumberGenerator"),
                chunk_tool_call_delta(0, ""),
                chunk_tool_call_delta(0, "{\"sta"),
                chunk_tool_call_delta(0, "rt\":1}"),
                chunk_finish("tool_calls", usage(5, 10)),
            ]))
            .push(sse_response(&[chunk(json!({"role": "assistant", "content": "The number is 72019"})), chunk_finish("stop", usage(20, 5))])),
    );

    let events = collect_stream_events(number_agent(), "openrouter").await.unwrap();

    assert_eq!(
        tool_input_events(&events),
        vec![
            json!(["start", "call_123", "FixedNumberGenerator"]),
            json!(["delta", "call_123", "{\"sta"]),
            json!(["delta", "call_123", "rt\":1}"]),
            json!(["call", "call_123", {"start": 1}]),
        ]
    );
}

#[laravel::test(app = helpers::app)]
async fn streaming_tool_loop_emits_a_single_stream_end_with_accumulated_usage(_app: Application) {
    let _http = client::fake().with("*", client::sequence().push(tool_call_turn(10, 5)).push(answer_turn(20, 10)));

    let events = collect_stream_events(number_agent(), "openrouter").await.unwrap();

    let ends = stream_ends(&events);
    assert_eq!(ends.len(), 1);
    assert_eq!(ends[0].reason, FinishReason::Stop.as_str());
    assert_eq!(ends[0].usage.input_tokens, 30);
    assert_eq!(ends[0].usage.output_tokens, 15);
}

#[laravel::test(app = helpers::app)]
async fn streaming_error_event_stops_stream(_app: Application) {
    let _http = client::fake().with("*", sse_response(&[json!({"error": {"code": "server_error", "message": "Internal error"}})]));

    let mut response = agent().stream("Hi").provider("openrouter").await.unwrap();
    let mut events = Vec::new();
    let error = loop {
        match response.next().await {
            Some(Ok(event)) => events.push(event),
            Some(Err(error)) => break error,
            None => panic!("the stream should fail"),
        }
    };

    let errors: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Error(error) => Some(error),
            _ => None,
        })
        .collect();
    assert_eq!(errors.len(), 1);
    assert_eq!(errors[0].kind, "server_error");
    let Error::Stream(Some(event)) = &error else { panic!("expected a stream error, got {error:?}") };
    assert_eq!((&event.kind, &event.message), (&errors[0].kind, &errors[0].message));
}

#[laravel::test(app = helpers::app)]
async fn streaming_error_finish_reason_emits_error_event(_app: Application) {
    let _http = client::fake().with(
        "*",
        sse_response(&[
            raw("chatcmpl-1", json!({"role": "assistant", "content": "Partial"}), None, None),
            json!({
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "model": "anthropic/claude-sonnet-4.6",
                "choices": [{"index": 0, "delta": [], "finish_reason": "error", "error": {"code": 502, "message": "Provider returned error"}}],
            }),
        ]),
    );

    let mut response = agent().stream("Hi").provider("openrouter").await.unwrap();
    let mut events = Vec::new();
    let error = loop {
        match response.next().await {
            Some(Ok(event)) => events.push(event),
            Some(Err(error)) => break error,
            None => panic!("the stream should fail"),
        }
    };

    let errors: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Error(error) => Some(error),
            _ => None,
        })
        .collect();
    assert_eq!(errors.len(), 1);
    assert_eq!(errors[0].kind, "502");
    let Error::Stream(Some(event)) = &error else { panic!("expected a stream error, got {error:?}") };
    assert_eq!((&event.kind, &event.message), (&errors[0].kind, &errors[0].message));
}

#[laravel::test(app = helpers::app)]
async fn streaming_captures_usage_from_final_chunk(_app: Application) {
    let _http = client::fake().with(
        "*",
        sse_response(&[
            raw("chatcmpl-1", json!({"role": "assistant", "content": "Hi"}), None, None),
            raw("chatcmpl-1", json!([]), Some("stop"), None),
            json!({"id": "chatcmpl-1", "object": "chat.completion.chunk", "model": "anthropic/claude-sonnet-4.6", "choices": [], "usage": {"prompt_tokens": 15, "completion_tokens": 3}}),
        ]),
    );

    let events = collect_stream_events(agent(), "openrouter").await.unwrap();

    let ends = stream_ends(&events);
    assert_eq!(ends.len(), 1);
    assert_eq!(ends[0].usage.input_tokens, 15);
    assert_eq!(ends[0].usage.output_tokens, 3);
}

#[laravel::test(app = helpers::app)]
async fn streaming_reports_cached_tokens_within_the_input_token_count(_app: Application) {
    let _http = client::fake().with(
        "*",
        sse_response(&[
            raw("chatcmpl-1", json!({"role": "assistant", "content": "Hi"}), None, None),
            raw("chatcmpl-1", json!([]), Some("stop"), None),
            json!({
                "id": "chatcmpl-1",
                "object": "chat.completion.chunk",
                "model": "anthropic/claude-sonnet-4.6",
                "choices": [],
                "usage": {"prompt_tokens": 100, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 20, "cache_write_tokens": 30}},
            }),
        ]),
    );

    let events = collect_stream_events(agent(), "openrouter").await.unwrap();

    let ends = stream_ends(&events);
    assert_eq!(ends.len(), 1);
    assert_eq!(ends[0].usage.input_tokens, 100);
    assert_eq!(ends[0].usage.output_tokens, 5);
    assert_eq!(ends[0].usage.cache_read_input_tokens, Some(20));
    assert_eq!(ends[0].usage.cache_write_input_tokens, Some(30));
}

#[laravel::test(app = helpers::app)]
async fn streaming_finish_reason_maps_correctly(_app: Application) {
    for (api_reason, expected) in [
        ("stop", FinishReason::Stop),
        ("tool_calls", FinishReason::ToolCalls),
        ("length", FinishReason::Length),
        ("content_filter", FinishReason::ContentFilter),
        ("unknown_reason", FinishReason::Unknown),
    ] {
        let _http = client::fake().with(
            "*",
            sse_response(&[
                raw("chatcmpl-1", json!({"role": "assistant", "content": "Hello"}), None, None),
                raw("chatcmpl-1", json!([]), Some(api_reason), usage(10, 5)),
            ]),
        );

        let events = collect_stream_events(agent(), "openrouter").await.unwrap();

        assert_eq!(stream_ends(&events)[0].reason, expected.as_str(), "{api_reason}");
    }
}

fn citations(events: &[StreamEvent]) -> Vec<&laravel_ai_rs::responses::data::UrlCitation> {
    events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Citation(c) => Some(&c.citation),
            _ => None,
        })
        .collect()
}

#[laravel::test(app = helpers::app)]
async fn streaming_emits_citation_events_for_web_search_annotations(_app: Application) {
    let _http = client::fake().with(
        "*",
        sse_response(&[
            chunk(json!({"role": "assistant", "content": "Paris is the capital"})),
            chunk(json!({"content": " of France.", "annotations": [{
                "type": "url_citation",
                "url_citation": {"url": "https://example.com/paris", "title": "Paris - Wikipedia", "start_index": 0, "end_index": 30},
            }]})),
            chunk_finish("stop", usage(10, 5)),
        ]),
    );

    let events = collect_stream_events(agent(), "openrouter").await.unwrap();

    let citations = citations(&events);
    assert_eq!(citations.len(), 1);
    assert_eq!(citations[0].url, "https://example.com/paris");
    assert_eq!(citations[0].title.as_deref(), Some("Paris - Wikipedia"));
    assert_eq!(citations[0].start_index, Some(0));
    assert_eq!(citations[0].end_index, Some(30));
}

#[laravel::test(app = helpers::app)]
async fn streaming_emits_multiple_citation_events_across_chunks(_app: Application) {
    let _http = client::fake().with(
        "*",
        sse_response(&[
            chunk(json!({"role": "assistant", "content": "Answer", "annotations": [{"type": "url_citation", "url_citation": {"url": "https://example.com/one", "title": "One"}}]})),
            chunk(json!({"content": " more", "annotations": [{"type": "url_citation", "url_citation": {"url": "https://example.com/two", "title": "Two"}}]})),
            chunk_finish("stop", usage(5, 2)),
        ]),
    );

    let events = collect_stream_events(agent(), "openrouter").await.unwrap();

    let citations = citations(&events);
    assert_eq!(citations.len(), 2);
    assert_eq!(citations[0].url, "https://example.com/one");
    assert_eq!(citations[1].url, "https://example.com/two");
}

#[laravel::test(app = helpers::app)]
async fn streaming_ignores_non_url_citation_annotation_types(_app: Application) {
    let _http = client::fake().with(
        "*",
        sse_response(&[
            chunk(json!({"role": "assistant", "content": "Answer", "annotations": [{"type": "other_type", "data": "something"}]})),
            chunk_finish("stop", usage(5, 2)),
        ]),
    );

    let events = collect_stream_events(agent(), "openrouter").await.unwrap();

    assert!(citations(&events).is_empty());
}

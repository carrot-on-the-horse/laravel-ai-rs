//! Ported from tests/Feature/Providers/OpenAi/StreamingTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Error;
use laravel_ai_rs::responses::data::{FinishReason, TextUsage};
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::StreamEnd;
use serde_json::{Value, json};

use crate::common::agents::{AssistantAgent, ProviderOptionsWithToolsAgent};
use crate::common::openai::{
    self, completed, function_call_arguments_delta, function_call_arguments_done, output_item_added, output_text_delta, output_text_done,
    response_completed, response_created, response_incomplete, sse_response,
};
use crate::common::streaming::{collect_stream_events, first, of_kind, tool_input_events};

fn stream_end(events: &[StreamEvent]) -> &StreamEnd {
    match first(events, "stream_end") {
        StreamEvent::StreamEnd(end) => end,
        _ => unreachable!(),
    }
}

fn second_turn() -> client::FakeResponse {
    sse_response(&[
        json!({"type": "response.created", "response": {"id": "resp_2", "model": "gpt-5.4", "status": "in_progress", "output": []}}),
        output_text_delta("The number is 72019"),
        output_text_done("The number is 72019"),
        completed(20, 10),
    ])
}

async fn stream_error(events: &[Value]) -> Error {
    let _http = client::fake().with("api.openai.com/*", sse_response(events));

    collect_stream_events(AssistantAgent, "openai").await.expect_err("the stream should fail")
}

fn error_event(error: &Error) -> &laravel_ai_rs::streaming::events::Error {
    match error {
        Error::Stream(Some(event)) => event,
        other => panic!("expected a stream error event, got {other:?}"),
    }
}

#[laravel::test(app = openai::app)]
async fn streaming_emits_text_events(_app: Application) {
    let _http = client::fake().with(
        "api.openai.com/*",
        sse_response(&[response_created(), output_text_delta("Hello"), output_text_delta(" world"), output_text_done("Hello world"), completed(10, 5)]),
    );

    let events = collect_stream_events(AssistantAgent, "openai").await.unwrap();

    assert!(matches!(events[0], StreamEvent::StreamStart(_)));
    assert!(matches!(events[1], StreamEvent::TextStart(_)));
    assert!(matches!(&events[2], StreamEvent::TextDelta(d) if d.delta == "Hello"));
    assert!(matches!(&events[3], StreamEvent::TextDelta(d) if d.delta == " world"));
    assert!(matches!(events[4], StreamEvent::TextEnd(_)));
    assert!(matches!(events.last(), Some(StreamEvent::StreamEnd(_))));
}

#[laravel::test(app = openai::app)]
async fn streaming_emits_citation_events_for_web_search_url_citations(_app: Application) {
    let annotation = |index: u64, url: &str, title: &str, start: u64, end: u64| {
        json!({
            "type": "response.output_text.annotation.added", "item_id": "msg_1", "output_index": 0, "content_index": 0, "annotation_index": index,
            "annotation": {"type": "url_citation", "url": url, "title": title, "start_index": start, "end_index": end},
        })
    };
    let _http = client::fake().with(
        "api.openai.com/*",
        sse_response(&[
            response_created(),
            output_text_delta("Here are sources"),
            annotation(0, "https://example.com/one", "Example One", 0, 10),
            annotation(1, "https://example.com/two", "Example Two", 11, 25),
            output_text_done("Here are sources"),
            completed(10, 5),
        ]),
    );

    let events = collect_stream_events(AssistantAgent, "openai").await.unwrap();
    let citations: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Citation(c) => Some(&c.citation),
            _ => None,
        })
        .collect();

    assert_eq!(citations.len(), 2);
    assert_eq!(citations[0].url, "https://example.com/one");
    assert_eq!(citations[0].title.as_deref(), Some("Example One"));
    assert_eq!(citations[0].start_index, Some(0));
    assert_eq!(citations[0].end_index, Some(10));
    assert_eq!(citations[1].url, "https://example.com/two");
}

#[laravel::test(app = openai::app)]
async fn streaming_starts_a_new_text_part_after_each_text_end_in_the_same_step(_app: Application) {
    let _http = client::fake().with(
        "api.openai.com/*",
        sse_response(&[
            response_created(),
            output_text_delta("First"),
            output_text_done("First"),
            output_text_delta("Second"),
            output_text_done("Second"),
            response_completed(10, 5, 0, 0, 0, Some(json!([{
                "type": "message", "status": "completed", "role": "assistant",
                "content": [{"type": "output_text", "text": "First"}, {"type": "output_text", "text": "Second"}],
            }]))),
        ]),
    );

    let events = collect_stream_events(AssistantAgent, "openai").await.unwrap();
    let message_ids = |kind: &str| -> Vec<String> {
        of_kind(&events, kind)
            .into_iter()
            .map(|e| match e {
                StreamEvent::TextStart(e) => e.message_id.clone(),
                StreamEvent::TextDelta(e) => e.message_id.clone(),
                StreamEvent::TextEnd(e) => e.message_id.clone(),
                _ => unreachable!(),
            })
            .collect()
    };
    let (starts, ends, deltas) = (message_ids("text_start"), message_ids("text_end"), message_ids("text_delta"));

    assert_eq!((starts.len(), ends.len(), deltas.len()), (2, 2, 2));
    assert_ne!(starts[0], starts[1]);
    assert_eq!(ends, starts);
    assert_eq!(deltas, starts);
}

#[laravel::test(app = openai::app)]
async fn streaming_handles_tool_calls(_app: Application) {
    let _http = client::fake().with(
        "api.openai.com/*",
        client::sequence()
            .push(sse_response(&[
                response_created(),
                output_item_added("fc_1", "call_1", "FixedNumberGenerator"),
                function_call_arguments_delta("fc_1", "{}"),
                function_call_arguments_done("fc_1", "{}"),
                response_completed(10, 5, 0, 0, 0, Some(json!([
                    {"type": "function_call", "status": "completed", "id": "fc_1", "call_id": "call_1", "name": "FixedNumberGenerator", "arguments": "{}"},
                ]))),
            ]))
            .push(second_turn()),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent, "openai").await.unwrap();
    let tool_calls: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::ToolCall(c) => Some(&c.tool_call),
            _ => None,
        })
        .collect();
    let end = stream_end(&events);

    assert!(!tool_calls.is_empty());
    assert_eq!(tool_calls[0].name, "FixedNumberGenerator");
    assert_eq!(tool_calls[0].result_id.as_deref(), Some("call_1"));
    assert_eq!(end.reason, FinishReason::Stop.as_str());
    assert_eq!(end.usage.input_tokens, 30);
    assert_eq!(end.usage.output_tokens, 15);
}

#[laravel::test(app = openai::app)]
async fn streaming_emits_the_tool_input_as_it_arrives_before_the_tool_call(_app: Application) {
    let _http = client::fake().with(
        "api.openai.com/*",
        client::sequence()
            .push(sse_response(&[
                response_created(),
                output_item_added("fc_1", "call_1", "FixedNumberGenerator"),
                function_call_arguments_delta("fc_1", ""),
                // A fragment event without a delta is skipped rather than ending the stream...
                json!({"type": "response.function_call_arguments.delta", "item_id": "fc_1", "output_index": 0}),
                function_call_arguments_delta("fc_1", r#"{"sta"#),
                function_call_arguments_delta("fc_1", r#"rt":1}"#),
                function_call_arguments_done("fc_1", r#"{"start":1}"#),
                response_completed(10, 5, 0, 0, 0, Some(json!([
                    {"type": "function_call", "status": "completed", "id": "fc_1", "call_id": "call_1", "name": "FixedNumberGenerator", "arguments": "{\"start\":1}"},
                ]))),
            ]))
            .push(second_turn()),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent, "openai").await.unwrap();

    assert_eq!(
        tool_input_events(&events),
        [
            json!(["start", "fc_1", "FixedNumberGenerator"]),
            json!(["delta", "fc_1", "{\"sta"]),
            json!(["delta", "fc_1", "rt\":1}"]),
            json!(["call", "fc_1", {"start": 1}]),
        ]
    );
}

#[laravel::test(app = openai::app)]
async fn streaming_fails_a_tool_call_the_output_limit_cut_off_instead_of_calling_it(_app: Application) {
    let http = client::fake().with(
        "api.openai.com/*",
        sse_response(&[
            response_created(),
            output_item_added("fc_1", "call_1", "FixedNumberGenerator"),
            function_call_arguments_delta("fc_1", r#"{"sta"#),
            response_incomplete("max_output_tokens", 10, 5, Some(json!([
                {"type": "function_call", "status": "incomplete", "id": "fc_1", "call_id": "call_1", "name": "FixedNumberGenerator", "arguments": "{\"sta"},
            ]))),
        ]),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent, "openai").await.unwrap();

    assert_eq!(
        tool_input_events(&events),
        [json!(["start", "fc_1", "FixedNumberGenerator"]), json!(["delta", "fc_1", "{\"sta"]), json!(["error", "fc_1", "{\"sta"])]
    );
    http.assert_sent_count(1);
}

#[laravel::test(app = openai::app)]
async fn streaming_handles_reasoning_events(_app: Application) {
    for event_type in ["response.reasoning_summary_text.delta", "response.reasoning_text.delta"] {
        let _http = client::fake().with(
            "api.openai.com/*",
            sse_response(&[
                response_created(),
                json!({"type": event_type, "delta": "Let me think...", "item_id": "rs_1"}),
                json!({"type": "response.output_item.done", "item": {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Let me think..."}]}}),
                output_text_delta("Answer"),
                output_text_done("Answer"),
                completed(10, 15),
            ]),
        );

        let events = collect_stream_events(AssistantAgent, "openai").await.unwrap();
        let kinds: Vec<&str> = events.iter().map(StreamEvent::kind).collect();

        assert!(kinds.contains(&"reasoning_start") && kinds.contains(&"reasoning_delta") && kinds.contains(&"reasoning_end"), "{event_type}");
        assert!(matches!(first(&events, "reasoning_delta"), StreamEvent::ReasoningDelta(d) if d.delta == "Let me think..."));
    }
}

#[laravel::test(app = openai::app)]
async fn streaming_error_event_stops_stream(_app: Application) {
    let cases = [
        json!({"type": "error", "code": "server_error", "message": "Server overloaded"}),
        json!({"type": "error", "error": {"code": "server_error", "message": "Server overloaded"}}),
        json!({"type": "response.failed", "response": {"id": "resp_1", "status": "failed", "error": {"code": "server_error", "message": "Server overloaded"}}}),
    ];

    for event in cases {
        let error = stream_error(&[event]).await;
        let event = error_event(&error);

        assert_eq!(event.kind, "server_error");
        assert_eq!(event.message, "Server overloaded");
    }
}

#[laravel::test(app = openai::app)]
async fn streaming_failed_response_keeps_its_usage(_app: Application) {
    let error = stream_error(&[
        response_created(),
        output_text_delta("Partial"),
        json!({"type": "response.failed", "response": {
            "id": "resp_1",
            "status": "failed",
            "error": {"code": "server_error", "message": "Server overloaded"},
            "usage": {"input_tokens": 42, "output_tokens": 7, "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}},
        }}),
    ])
    .await;

    assert_eq!(
        error_event(&error).usage,
        Some(TextUsage { input_tokens: 42, output_tokens: 7, cache_read_input_tokens: Some(0), cache_write_input_tokens: None, reasoning_tokens: Some(0) })
    );
}

#[laravel::test(app = openai::app)]
async fn streaming_failed_response_without_usage_reports_none(_app: Application) {
    let error = stream_error(&[
        response_created(),
        json!({"type": "response.failed", "response": {
            "id": "resp_1", "status": "failed", "error": {"code": "server_error", "message": "Server overloaded"}, "usage": null,
        }}),
    ])
    .await;

    assert_eq!(error_event(&error).message, "Server overloaded");
    assert_eq!(error_event(&error).usage, None);
}

#[laravel::test(app = openai::app)]
async fn streaming_without_a_terminal_response_throws(_app: Application) {
    let error = stream_error(&[response_created(), output_text_delta("Partial")]).await;

    assert!(matches!(error, Error::Stream(None)), "{error:?}");
    assert_eq!(error.to_string(), "The provider ended the stream without completing the step.");
}

#[laravel::test(app = openai::app)]
async fn streaming_incomplete_response_keeps_usage_and_skips_tool_calls(_app: Application) {
    let cases = [
        ("max_output_tokens", FinishReason::Length),
        ("content_filter", FinishReason::ContentFilter),
        ("max_messages", FinishReason::Unknown),
    ];

    for (reason, expected) in cases {
        let http = client::fake().with(
            "api.openai.com/*",
            sse_response(&[
                response_created(),
                output_item_added("fc_1", "call_1", "FixedNumberGenerator"),
                function_call_arguments_done("fc_1", "{}"),
                response_incomplete(reason, 42, 128, Some(json!([
                    {"type": "function_call", "status": "completed", "id": "fc_1", "call_id": "call_1", "name": "FixedNumberGenerator", "arguments": "{}"},
                ]))),
            ]),
        );

        let events = collect_stream_events(ProviderOptionsWithToolsAgent, "openai").await.unwrap();
        let end = stream_end(&events);

        assert_eq!(end.reason, expected.as_str(), "{reason}");
        assert_eq!(end.usage.input_tokens, 42);
        assert_eq!(end.usage.output_tokens, 128);
        http.assert_sent_count(1);
    }
}

#[laravel::test(app = openai::app)]
async fn streaming_captures_usage_from_response_completed(_app: Application) {
    let _http = client::fake().with(
        "api.openai.com/*",
        sse_response(&[response_created(), output_text_delta("Hello"), output_text_done("Hello"), response_completed(42, 10, 5, 0, 0, None)]),
    );

    let events = collect_stream_events(AssistantAgent, "openai").await.unwrap();
    let end = stream_end(&events);

    assert_eq!(end.usage.input_tokens, 42);
    assert_eq!(end.usage.output_tokens, 10);
    assert_eq!(end.usage.cache_read_input_tokens, Some(5));
}

#[laravel::test(app = openai::app)]
async fn streaming_finish_reason_maps_correctly(_app: Application) {
    let cases = [
        ("completed", "message", FinishReason::Stop),
        ("completed", "function_call", FinishReason::ToolCalls),
        ("incomplete", "message", FinishReason::Length),
        ("failed", "message", FinishReason::Error),
        ("mystery_status", "message", FinishReason::Unknown),
        ("completed", "mystery_output", FinishReason::Unknown),
    ];

    for (status, kind, expected) in cases {
        let _http = client::fake().with(
            "api.openai.com/*",
            sse_response(&[
                response_created(),
                output_text_delta("Hello"),
                output_text_done("Hello"),
                response_completed(10, 5, 0, 0, 0, Some(json!([
                    {"type": kind, "status": status, "role": "assistant", "content": [{"type": "output_text", "text": ""}]},
                ]))),
            ]),
        );

        let events = collect_stream_events(AssistantAgent, "openai").await.unwrap();

        assert_eq!(stream_end(&events).reason, expected.as_str(), "{status} {kind}");
    }
}

#[laravel::test(app = openai::app)]
async fn streaming_captures_cache_write_tokens_from_response_completed(_app: Application) {
    let _http = client::fake().with(
        "api.openai.com/*",
        sse_response(&[response_created(), output_text_delta("Hello"), output_text_done("Hello"), response_completed(8817, 120, 0, 0, 8814, None)]),
    );

    let events = collect_stream_events(AssistantAgent, "openai").await.unwrap();
    let end = stream_end(&events);

    assert_eq!(end.usage.cache_write_input_tokens, Some(8814));
    assert_eq!(end.usage.cache_read_input_tokens, Some(0));
    assert_eq!(end.usage.input_tokens, 8817);
    assert_eq!(end.usage.output_tokens, 120);
}

#[laravel::test(app = openai::app)]
async fn streaming_emits_provider_tool_events_for_code_interpreter_code_deltas(_app: Application) {
    let _http = client::fake().with(
        "api.openai.com/*",
        sse_response(&[
            response_created(),
            json!({"type": "response.code_interpreter_call.in_progress", "item_id": "ci_1", "output_index": 0}),
            json!({"type": "response.code_interpreter_call_code.delta", "item_id": "ci_1", "output_index": 0, "delta": "print(1)"}),
            json!({"type": "response.code_interpreter_call_code.done", "item_id": "ci_1", "output_index": 0, "code": "print(1)"}),
            json!({"type": "response.code_interpreter_call.completed", "item_id": "ci_1", "output_index": 0}),
            output_text_delta("1"),
            output_text_done("1"),
            completed(10, 5),
        ]),
    );

    let events = collect_stream_events(AssistantAgent, "openai").await.unwrap();
    let provider_events: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::ProviderToolEvent(p) => Some(p),
            _ => None,
        })
        .collect();

    assert_eq!(provider_events.iter().map(|e| e.status.as_str()).collect::<Vec<_>>(), ["in_progress", "code_delta", "code_done", "completed"]);
    assert_eq!(provider_events[1].kind, "code_interpreter_call");
    assert_eq!(provider_events[1].item_id, "ci_1");
    assert_eq!(provider_events[1].data["delta"], "print(1)");
}

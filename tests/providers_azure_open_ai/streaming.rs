//! Ported from tests/Feature/Providers/AzureOpenAi/StreamingTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Error;
use laravel_ai_rs::responses::data::FinishReason;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::StreamEnd;
use serde_json::{Value, json};

use crate::common::agents::{AssistantAgent, ProviderOptionsWithToolsAgent};
use crate::common::streaming::first;
use crate::helpers::{
    self, collect_stream_events, function_call_arguments_delta, function_call_arguments_done, output_item_added, output_text_delta,
    output_text_done, response_completed, response_created, sse_response,
};

const HOST: &str = "my-resource.cognitiveservices.azure.com/*";

fn stream_end(events: &[StreamEvent]) -> &StreamEnd {
    match first(events, "stream_end") {
        StreamEvent::StreamEnd(end) => end,
        _ => unreachable!(),
    }
}

#[laravel::test(app = helpers::app)]
async fn streaming_emits_text_events(_app: Application) {
    let _http = client::fake().with(
        HOST,
        sse_response(&[
            response_created(),
            output_text_delta("Hello"),
            output_text_delta(" world"),
            output_text_done("Hello world"),
            response_completed(10, 5, 0, 0, None),
        ]),
    );

    let events = collect_stream_events(AssistantAgent).await.unwrap();

    assert!(matches!(events[0], StreamEvent::StreamStart(_)));
    assert!(matches!(events[1], StreamEvent::TextStart(_)));
    assert!(matches!(&events[2], StreamEvent::TextDelta(d) if d.delta == "Hello"));
    assert!(matches!(&events[3], StreamEvent::TextDelta(d) if d.delta == " world"));
    assert!(matches!(events[4], StreamEvent::TextEnd(_)));
    assert!(matches!(events.last(), Some(StreamEvent::StreamEnd(_))));
}

#[laravel::test(app = helpers::app)]
async fn streaming_handles_reasoning_text_events(_app: Application) {
    let _http = client::fake().with(
        HOST,
        sse_response(&[
            response_created(),
            json!({"type": "response.reasoning_text.delta", "delta": "Let me think...", "item_id": "rs_1"}),
            json!({"type": "response.output_item.done", "item": {"type": "reasoning", "id": "rs_1", "summary": []}}),
            output_text_delta("Answer"),
            output_text_done("Answer"),
            response_completed(10, 15, 0, 0, None),
        ]),
    );

    let events = collect_stream_events(AssistantAgent).await.unwrap();
    let kinds: Vec<&str> = events.iter().map(StreamEvent::kind).collect();

    assert!(kinds.contains(&"reasoning_start") && kinds.contains(&"reasoning_delta") && kinds.contains(&"reasoning_end"), "{kinds:?}");
    assert!(matches!(first(&events, "reasoning_delta"), StreamEvent::ReasoningDelta(d) if d.delta == "Let me think..."));
}

#[laravel::test(app = helpers::app)]
async fn streaming_handles_tool_calls(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::sequence()
            .push(sse_response(&[
                response_created(),
                output_item_added("fc_1", "call_1", "FixedNumberGenerator"),
                function_call_arguments_delta("fc_1", "{}"),
                function_call_arguments_done("fc_1", "{}"),
                response_completed(
                    10,
                    5,
                    0,
                    0,
                    Some(json!([
                        {"type": "function_call", "status": "completed", "id": "fc_1", "call_id": "call_1", "name": "FixedNumberGenerator", "arguments": "{}"},
                    ])),
                ),
            ]))
            .push(sse_response(&[
                response_created(),
                output_text_delta("The number is 72019"),
                output_text_done("The number is 72019"),
                response_completed(20, 10, 0, 0, None),
            ])),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();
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

#[laravel::test(app = helpers::app)]
async fn streaming_error_event_stops_stream(_app: Application) {
    let _http = client::fake().with(
        HOST,
        sse_response(&[json!({"type": "error", "error": {"code": "rate_limit_exceeded", "message": "Rate limit exceeded"}})]),
    );

    let error = collect_stream_events(AssistantAgent).await.expect_err("the stream should fail");

    match error {
        Error::Stream(Some(event)) => {
            assert_eq!(event.kind, "rate_limit_exceeded");
            assert_eq!(event.message, "Rate limit exceeded");
        }
        other => panic!("expected a stream error event, got {other:?}"),
    }
}

#[laravel::test(app = helpers::app)]
async fn streaming_captures_usage_from_completed_event(_app: Application) {
    let _http = client::fake().with(
        HOST,
        sse_response(&[response_created(), output_text_delta("Hello"), output_text_done("Hello"), response_completed(42, 10, 0, 0, None)]),
    );

    let events = collect_stream_events(AssistantAgent).await.unwrap();
    let end = stream_end(&events);

    assert_eq!(end.usage.input_tokens, 42);
    assert_eq!(end.usage.output_tokens, 10);
}

#[laravel::test(app = helpers::app)]
async fn streaming_finish_reason_maps_correctly(app: Application) {
    let message = |status: &str| json!([{"type": "message", "status": status, "role": "assistant", "content": [{"type": "output_text", "text": ""}]}]);
    let cases: [(&str, Value, FinishReason); 6] = [
        ("completed message maps to Stop", message("completed"), FinishReason::Stop),
        ("incomplete maps to Length", message("incomplete"), FinishReason::Length),
        (
            "completed function_call maps to ToolCalls",
            json!([{"type": "function_call", "status": "completed", "name": "FixedNumberGenerator", "arguments": "{}"}]),
            FinishReason::ToolCalls,
        ),
        ("failed maps to Error", message("failed"), FinishReason::Error),
        ("unknown status maps to Unknown", message("mystery_status"), FinishReason::Unknown),
        ("completed unknown type maps to Unknown", json!([{"type": "mystery_output", "status": "completed"}]), FinishReason::Unknown),
    ];

    for (name, output, expected) in cases {
        let reason = app
            .scope(async || {
                let _http = client::fake().with(HOST, sse_response(&[response_created(), response_completed(10, 5, 0, 0, Some(output))]));
                let events = collect_stream_events(AssistantAgent).await.unwrap();
                stream_end(&events).reason.clone()
            })
            .await;

        assert_eq!(reason, expected.as_str(), "{name}");
    }
}

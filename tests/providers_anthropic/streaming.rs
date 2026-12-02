//! Ported from tests/Feature/Providers/Anthropic/StreamingTest.php.
//!
//! The `StepFailed` event assertions wait for the event port; those tests check the usage on the
//! stream error itself.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::Error;
use laravel_ai_rs::responses::data::{FinishReason, TextUsage};
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::{StreamEnd, combine_text};
use serde_json::{Value, json};

use crate::common::agents::ProviderOptionsWithToolsAgent;
use crate::common::anthropic::{
    self, body, collect_default_stream_events, collect_stream_events, content_block_delta, content_block_start, content_block_stop,
    message_delta, message_start, sse_response,
};
use crate::common::streaming::tool_input_events;

fn text_block(index: u64, text: &str) -> Vec<Value> {
    vec![
        content_block_start(index, json!({"type": "text", "text": ""})),
        content_block_delta(index, json!({"type": "text_delta", "text": text})),
        content_block_stop(index),
    ]
}

fn empty_block(index: u64, block: Value) -> Vec<Value> {
    vec![content_block_start(index, block), content_block_stop(index)]
}

fn tool_use_block(index: u64, id: &str, json_input: &str) -> Vec<Value> {
    vec![
        content_block_start(index, json!({"type": "tool_use", "id": id, "name": "FixedNumberGenerator", "input": ""})),
        content_block_delta(index, json!({"type": "input_json_delta", "partial_json": json_input})),
        content_block_stop(index),
    ]
}

fn server_tool(index: u64, id: &str) -> Vec<Value> {
    empty_block(index, json!({"type": "server_tool_use", "id": id, "name": "web_search"}))
}

/// A stream of `message_start`, the given blocks, then `message_delta`.
fn stream(blocks: Vec<Vec<Value>>, stop_reason: &str, output_tokens: u64) -> FakeResponse {
    let mut events = vec![message_start()];
    events.extend(blocks.into_iter().flatten());
    events.push(message_delta(stop_reason, output_tokens, None));
    sse_response(&events)
}

fn message_start_with_usage(id: &str, input: u64, output: u64, cache_write: u64, cache_read: u64) -> Value {
    json!({
        "type": "message_start",
        "message": {
            "id": id, "model": "claude-sonnet-4-6", "role": "assistant", "content": [],
            "usage": {"input_tokens": input, "output_tokens": output, "cache_creation_input_tokens": cache_write, "cache_read_input_tokens": cache_read},
        },
    })
}

fn second_message_response() -> FakeResponse {
    client::response().json(json!({
        "id": "msg_2",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": [{"type": "text", "text": "The number is 72019"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 20, "output_tokens": 10},
    }))
}

fn overloaded() -> Value {
    json!({"type": "error", "error": {"type": "overloaded_error", "message": "Server overloaded"}})
}

fn text_deltas(events: &[StreamEvent]) -> Vec<&laravel_ai_rs::streaming::events::TextDelta> {
    events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::TextDelta(d) => Some(d),
            _ => None,
        })
        .collect()
}

fn joined_deltas(events: &[StreamEvent]) -> String {
    text_deltas(events).iter().map(|d| d.delta.as_str()).collect()
}

fn message_ids(events: &[StreamEvent], kind: &str) -> Vec<String> {
    events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::TextStart(s) if kind == "text_start" => Some(s.message_id.clone()),
            StreamEvent::TextEnd(s) if kind == "text_end" => Some(s.message_id.clone()),
            StreamEvent::TextDelta(s) if kind == "text_delta" => Some(s.message_id.clone()),
            _ => None,
        })
        .collect()
}

fn count(events: &[StreamEvent], kind: &str) -> usize {
    events.iter().filter(|e| e.kind() == kind).count()
}

fn stream_end(events: &[StreamEvent]) -> &StreamEnd {
    events
        .iter()
        .find_map(|e| match e {
            StreamEvent::StreamEnd(end) => Some(end),
            _ => None,
        })
        .expect("a stream end event")
}

fn error_event(error: &Error) -> &laravel_ai_rs::streaming::events::Error {
    match error {
        Error::Stream(Some(event)) => event,
        other => panic!("expected a stream error event, got {other:?}"),
    }
}

// text streaming

#[laravel::test(app = anthropic::app)]
async fn streaming_emits_text_events(_app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        sse_response(&[
            message_start(),
            content_block_start(0, json!({"type": "text", "text": ""})),
            content_block_delta(0, json!({"type": "text_delta", "text": "Hello"})),
            content_block_delta(0, json!({"type": "text_delta", "text": " world"})),
            content_block_stop(0),
            message_delta("end_turn", 10, None),
        ]),
    );

    let events = collect_default_stream_events().await.unwrap();

    assert!(matches!(events[0], StreamEvent::StreamStart(_)));
    assert!(matches!(events[1], StreamEvent::TextStart(_)));
    assert!(matches!(&events[2], StreamEvent::TextDelta(d) if d.delta == "Hello"));
    assert!(matches!(&events[3], StreamEvent::TextDelta(d) if d.delta == " world"));
    assert!(matches!(events[4], StreamEvent::TextEnd(_)));
    assert!(matches!(events[5], StreamEvent::StreamEnd(_)));
}

#[laravel::test(app = anthropic::app)]
async fn streaming_reports_the_text_blocks_of_one_step_as_a_single_message(_app: Application) {
    let _http = client::fake()
        .with("api.anthropic.com/*", stream(vec![text_block(0, "First"), server_tool(1, "srvtoolu_1"), text_block(2, "Second")], "end_turn", 10));

    let events = collect_default_stream_events().await.unwrap();

    // A web search closes the text block and reopens it mid-answer, but the step reports one message...
    let starts = message_ids(&events, "text_start");
    let ends = message_ids(&events, "text_end");
    let deltas = text_deltas(&events);
    assert_eq!(starts.len(), 1);
    assert_eq!(ends.len(), 1);
    assert_eq!(deltas.len(), 2);
    assert_eq!(ends[0], starts[0]);
    assert!(deltas.iter().all(|d| d.message_id == starts[0]));
    assert_eq!(deltas[0].delta, "First");
    assert_eq!(deltas[1].delta, "\n\nSecond");

    let position = |kind: &str| events.iter().rposition(|e| e.kind() == kind).unwrap();
    assert!(position("text_end") > position("text_delta"));
}

#[laravel::test(app = anthropic::app)]
async fn streaming_keeps_a_thinking_block_out_of_the_message_the_step_s_text_belongs_to(_app: Application) {
    let thinking = vec![
        content_block_start(1, json!({"type": "thinking", "thinking": ""})),
        content_block_delta(1, json!({"type": "thinking_delta", "thinking": "Pondering"})),
        content_block_stop(1),
    ];
    let _http = client::fake().with("api.anthropic.com/*", stream(vec![text_block(0, "First"), thinking, text_block(2, "Second")], "end_turn", 10));

    let events = collect_default_stream_events().await.unwrap();

    let starts = message_ids(&events, "text_start");
    let deltas = text_deltas(&events);
    let reasoning: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::ReasoningDelta(d) => Some(d),
            _ => None,
        })
        .collect();

    assert_eq!(starts.len(), 1);
    assert_eq!(count(&events, "text_end"), 1);
    assert_eq!(count(&events, "reasoning_start"), 1);
    assert_eq!(count(&events, "reasoning_end"), 1);
    assert!(deltas.iter().all(|d| d.message_id == starts[0]));
    assert_ne!(reasoning[0].reasoning_id, starts[0]);
    assert_eq!(combine_text(&events), "FirstSecond");
    assert_eq!(reasoning[0].delta, "Pondering");
}

// tool calls

#[laravel::test(app = anthropic::app)]
async fn streaming_handles_tool_calls(_app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence().push(stream(vec![tool_use_block(0, "toolu_1", "{}")], "tool_use", 5)).push(second_message_response()),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    let call = events
        .iter()
        .find_map(|e| match e {
            StreamEvent::ToolCall(c) => Some(&c.tool_call),
            _ => None,
        })
        .expect("a tool call event");
    assert_eq!(call.name, "FixedNumberGenerator");
    assert_eq!(call.id, "toolu_1");
}

#[laravel::test(app = anthropic::app)]
async fn streaming_emits_the_tool_input_as_it_arrives_before_the_tool_call(_app: Application) {
    let first = sse_response(&[
        message_start(),
        content_block_start(0, json!({"type": "tool_use", "id": "toolu_1", "name": "FixedNumberGenerator", "input": ""})),
        // Anthropic opens a tool input with an empty fragment, which carries no delta...
        content_block_delta(0, json!({"type": "input_json_delta", "partial_json": ""})),
        content_block_delta(0, json!({"type": "input_json_delta", "partial_json": "{\"sta"})),
        content_block_delta(0, json!({"type": "input_json_delta", "partial_json": "rt\":1}"})),
        content_block_stop(0),
        message_delta("tool_use", 5, None),
    ]);
    let _http = client::fake().with("api.anthropic.com/*", client::sequence().push(first).push(second_message_response()));

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    assert_eq!(
        tool_input_events(&events),
        [
            json!(["start", "toolu_1", "FixedNumberGenerator"]),
            json!(["delta", "toolu_1", "{\"sta"]),
            json!(["delta", "toolu_1", "rt\":1}"]),
            json!(["call", "toolu_1", {"start": 1}]),
        ]
    );
}

#[laravel::test(app = anthropic::app)]
async fn streaming_fails_a_tool_call_the_length_limit_cut_off_instead_of_calling_it(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", stream(vec![tool_use_block(0, "toolu_1", "{\"sta")], "max_tokens", 5));

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    assert_eq!(
        tool_input_events(&events),
        [json!(["start", "toolu_1", "FixedNumberGenerator"]), json!(["delta", "toolu_1", "{\"sta"]), json!(["error", "toolu_1", "{\"sta"])]
    );
}

#[laravel::test(app = anthropic::app)]
async fn streaming_reuses_the_code_execution_container_on_the_follow_up_request(_app: Application) {
    let mut first = vec![message_start()];
    first.extend(tool_use_block(0, "toolu_1", "{}"));
    first.push(json!({
        "type": "message_delta",
        "delta": {"stop_reason": "tool_use", "container": {"id": "container_123", "expires_at": "2026-11-08T11:00:00Z"}},
        "usage": {"output_tokens": 5},
    }));
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence().push(sse_response(&first)).push(stream(vec![text_block(0, "The number is 72019")], "end_turn", 10)),
    );

    collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    assert!(body(&sent[0]).get("container").is_none());
    assert_eq!(body(&sent[1])["container"], "container_123");
}

#[laravel::test(app = anthropic::app)]
async fn streaming_runs_tool_calls_when_the_message_ends_with_end_turn(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(stream(
                vec![
                    text_block(0, "Let me generate two numbers."),
                    tool_use_block(1, "toolu_1", "{}"),
                    text_block(2, "And another one."),
                    tool_use_block(3, "toolu_2", "{}"),
                ],
                "end_turn",
                5,
            ))
            .push(stream(vec![text_block(0, "Both numbers are 72019")], "end_turn", 10)),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    let results: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::ToolResult(r) => Some(r.tool_result.id.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(http.sent().len(), 2);
    assert_eq!(results, ["toolu_1", "toolu_2"]);
    assert!(combine_text(&events).ends_with("Both numbers are 72019"));
}

// thinking blocks

#[laravel::test(app = anthropic::app)]
async fn streaming_handles_thinking_blocks(_app: Application) {
    let thinking = vec![
        content_block_start(0, json!({"type": "thinking", "thinking": ""})),
        content_block_delta(0, json!({"type": "thinking_delta", "thinking": "Let me think..."})),
        content_block_stop(0),
    ];
    let _http = client::fake().with("api.anthropic.com/*", stream(vec![thinking, text_block(1, "Answer")], "end_turn", 15));

    let events = collect_default_stream_events().await.unwrap();

    for kind in ["reasoning_start", "reasoning_delta", "reasoning_end"] {
        assert!(count(&events, kind) > 0, "missing {kind}");
    }
    let delta = events.iter().find_map(|e| match e {
        StreamEvent::ReasoningDelta(d) => Some(d.delta.clone()),
        _ => None,
    });
    assert_eq!(delta.as_deref(), Some("Let me think..."));
}

fn provider_tool_events(events: &[StreamEvent]) -> Vec<&laravel_ai_rs::streaming::events::ProviderToolEvent> {
    events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::ProviderToolEvent(p) => Some(p),
            _ => None,
        })
        .collect()
}

#[laravel::test(app = anthropic::app)]
async fn streaming_handles_server_tool_use(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", stream(vec![server_tool(0, "srvtoolu_1"), text_block(1, "Result")], "end_turn", 10));

    let events = collect_default_stream_events().await.unwrap();
    let provider_events = provider_tool_events(&events);

    assert_eq!(provider_events.len(), 2);
    assert_eq!(provider_events[0].status, "started");
    assert_eq!(provider_events[0].item_id, "srvtoolu_1");
    assert_eq!(provider_events[0].provider, "anthropic");
    assert_eq!(provider_events[1].status, "completed");
}

#[laravel::test(app = anthropic::app)]
async fn streaming_handles_provider_tool_results(_app: Application) {
    let result = empty_block(0, json!({"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []}));
    let _http = client::fake().with("api.anthropic.com/*", stream(vec![result, text_block(1, "Found it")], "end_turn", 10));

    let events = collect_default_stream_events().await.unwrap();
    let provider_events = provider_tool_events(&events);

    assert!(!provider_events.is_empty());
    assert_eq!(provider_events[0].status, "result_received");
    assert_eq!(provider_events[0].kind, "web_search_tool_result");
}

// pause_turn

#[laravel::test(app = anthropic::app)]
async fn streaming_pause_turn_triggers_follow_up_stream_with_assistant_replayed(_app: Application) {
    let paused = vec![
        content_block_start(0, json!({"type": "server_tool_use", "id": "srvtoolu_pause", "name": "web_search"})),
        content_block_delta(0, json!({"type": "input_json_delta", "partial_json": "{\"query\":\"laravel ai\"}"})),
        content_block_stop(0),
    ];
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence().push(stream(vec![paused], "pause_turn", 5)).push(stream(vec![text_block(0, "Resumed")], "end_turn", 5)),
    );

    let events = collect_default_stream_events().await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    let follow_up = body(&sent[1]);
    let last = follow_up["messages"].as_array().unwrap().last().unwrap().clone();
    assert_eq!(last["role"], "assistant");
    assert_eq!(last["content"][0]["type"], "server_tool_use");
    assert!(last["content"][0]["input"].is_object());
    assert_eq!(last["content"][0]["input"]["query"], "laravel ai");

    assert_eq!(text_deltas(&events).first().map(|d| d.delta.as_str()), Some("Resumed"));
}

#[laravel::test(app = anthropic::app)]
async fn streaming_replays_text_blocks_around_a_server_tool_without_the_separator(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(stream(vec![text_block(0, "First"), server_tool(1, "srvtoolu_1"), text_block(2, "Second")], "pause_turn", 5))
            .push(stream(vec![], "end_turn", 5)),
    );

    let events = collect_default_stream_events().await.unwrap();

    let follow_up = body(&http.sent()[1]);
    let replayed = follow_up["messages"].as_array().unwrap().last().unwrap()["content"].clone();
    assert_eq!([&replayed[0]["text"], &replayed[2]["text"]], [&json!("First"), &json!("Second")]);
    assert_eq!(combine_text(&events), "First\n\nSecond");
}

#[laravel::test(app = anthropic::app)]
async fn streaming_does_not_separate_text_after_a_server_tool_when_the_model_already_ended_the_line(_app: Application) {
    let _http = client::fake()
        .with("api.anthropic.com/*", stream(vec![text_block(0, "First\n"), server_tool(1, "srvtoolu_1"), text_block(2, "Second")], "end_turn", 10));

    let events = collect_default_stream_events().await.unwrap();

    let deltas: Vec<&str> = text_deltas(&events).iter().map(|d| d.delta.as_str()).collect();
    assert_eq!(deltas, ["First\n", "Second"]);
}

#[laravel::test(app = anthropic::app)]
async fn streaming_continues_a_paused_step_that_ran_no_tools_without_a_separator(_app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(stream(vec![text_block(0, "The latest figures show that")], "pause_turn", 5))
            .push(stream(vec![text_block(0, " revenue grew.")], "end_turn", 5)),
    );

    let events = collect_default_stream_events().await.unwrap();

    assert_eq!(joined_deltas(&events), "The latest figures show that revenue grew.");
    assert_eq!(combine_text(&events), "The latest figures show that revenue grew.");
}

#[laravel::test(app = anthropic::app)]
async fn streaming_separates_text_resumed_after_a_paused_server_tool(_app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(stream(vec![text_block(0, "Let me check."), server_tool(1, "srvtoolu_1")], "pause_turn", 5))
            .push(stream(vec![text_block(0, "Revenue grew.")], "end_turn", 5)),
    );

    let events = collect_default_stream_events().await.unwrap();

    assert_eq!(joined_deltas(&events), "Let me check.\n\nRevenue grew.");
    assert_eq!(combine_text(&events), "Let me check.\n\nRevenue grew.");
}

#[laravel::test(app = anthropic::app)]
async fn streaming_separates_text_resumed_after_a_turn_paused_twice(_app: Application) {
    let result = |index: u64, id: &str| empty_block(index, json!({"type": "web_search_tool_result", "tool_use_id": id, "content": []}));
    let _http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(stream(vec![text_block(0, "Let me check."), server_tool(1, "srvtoolu_1")], "pause_turn", 5))
            .push(stream(vec![result(0, "srvtoolu_1"), server_tool(1, "srvtoolu_2")], "pause_turn", 5))
            .push(stream(vec![result(0, "srvtoolu_2"), text_block(1, "Revenue grew.")], "end_turn", 5)),
    );

    let events = collect_default_stream_events().await.unwrap();

    assert_eq!(joined_deltas(&events), "Let me check.\n\nRevenue grew.");
    assert_eq!(combine_text(&events), "Let me check.\n\nRevenue grew.");
}

// error handling

async fn stream_error(events: &[Value]) -> Error {
    let _http = client::fake().with("api.anthropic.com/*", sse_response(events));

    collect_default_stream_events().await.expect_err("the stream should fail")
}

#[laravel::test(app = anthropic::app)]
async fn streaming_error_event_stops_stream(_app: Application) {
    let error = stream_error(&[overloaded()]).await;

    assert_eq!(error_event(&error).kind, "overloaded_error");
    assert_eq!(error_event(&error).message, "Server overloaded");
}

#[laravel::test(app = anthropic::app)]
async fn streaming_error_keeps_the_usage_reported_before_it(_app: Application) {
    let error = stream_error(&[
        message_start(),
        content_block_start(0, json!({"type": "text", "text": ""})),
        content_block_delta(0, json!({"type": "text_delta", "text": "Partial"})),
        overloaded(),
    ])
    .await;

    assert_eq!(error_event(&error).usage, Some(TextUsage::new(10, 0)));
}

#[laravel::test(app = anthropic::app)]
async fn streaming_error_after_a_message_delta_keeps_its_cumulative_usage(_app: Application) {
    let error = stream_error(&[
        message_start(),
        content_block_start(0, json!({"type": "text", "text": ""})),
        content_block_delta(0, json!({"type": "text_delta", "text": "Partial"})),
        message_delta("end_turn", 12, None),
        overloaded(),
    ])
    .await;

    assert_eq!(error_event(&error).usage, Some(TextUsage::new(10, 12)));
}

#[laravel::test(app = anthropic::app)]
async fn streaming_error_before_any_usage_reports_none(_app: Application) {
    let error = stream_error(&[overloaded()]).await;

    assert_eq!(error_event(&error).usage, None);
}

// usage tracking

#[laravel::test(app = anthropic::app)]
async fn streaming_captures_input_tokens_from_message_start(_app: Application) {
    let mut events = vec![message_start_with_usage("msg_1", 42, 0, 100, 50)];
    events.extend(text_block(0, "Hello"));
    events.push(message_delta("end_turn", 10, Some(6)));
    let _http = client::fake().with("api.anthropic.com/*", sse_response(&events));

    let events = collect_default_stream_events().await.unwrap();
    let usage = stream_end(&events).usage;

    assert_eq!(usage.input_tokens, 192);
    assert_eq!(usage.output_tokens, 10);
    assert_eq!(usage.cache_write_input_tokens, Some(100));
    assert_eq!(usage.cache_read_input_tokens, Some(50));
    assert_eq!(usage.reasoning_tokens, Some(6));
}

#[laravel::test(app = anthropic::app)]
async fn streaming_prefers_the_cumulative_usage_reported_on_message_delta(_app: Application) {
    let mut events = vec![message_start_with_usage("msg_1", 2679, 3, 0, 0)];
    events.extend(text_block(0, "Hello"));
    events.push(json!({
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn"},
        "usage": {"input_tokens": 10682, "output_tokens": 510, "cache_creation_input_tokens": 25, "cache_read_input_tokens": 75},
    }));
    let _http = client::fake().with("api.anthropic.com/*", sse_response(&events));

    let events = collect_default_stream_events().await.unwrap();
    let usage = stream_end(&events).usage;

    assert_eq!(usage.input_tokens, 10782);
    assert_eq!(usage.output_tokens, 510);
    assert_eq!(usage.cache_write_input_tokens, Some(25));
    assert_eq!(usage.cache_read_input_tokens, Some(75));
}

#[laravel::test(app = anthropic::app)]
async fn streaming_tool_loop_emits_a_single_stream_end_with_accumulated_usage(_app: Application) {
    let mut first = vec![message_start_with_usage("msg_1", 10, 0, 3, 2)];
    first.extend(tool_use_block(0, "toolu_1", "{}"));
    first.push(message_delta("tool_use", 5, None));
    let mut second = vec![message_start_with_usage("msg_2", 20, 0, 7, 8)];
    second.extend(text_block(0, "The number is 72019"));
    second.push(message_delta("end_turn", 10, None));
    let _http = client::fake().with("api.anthropic.com/*", client::sequence().push(sse_response(&first)).push(sse_response(&second)));

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    assert_eq!(count(&events, "stream_end"), 1);
    let end = stream_end(&events);
    assert_eq!(end.reason, FinishReason::Stop.as_str());
    assert_eq!(end.usage.input_tokens, 50);
    assert_eq!(end.usage.output_tokens, 15);
    assert_eq!(end.usage.cache_write_input_tokens, Some(10));
    assert_eq!(end.usage.cache_read_input_tokens, Some(10));
}

#[laravel::test]
async fn streaming_finish_reason_maps_correctly() {
    let cases = [
        ("end_turn", FinishReason::Stop),
        ("stop_sequence", FinishReason::Stop),
        ("max_tokens", FinishReason::Length),
        ("model_context_window_exceeded", FinishReason::Length),
        ("refusal", FinishReason::ContentFilter),
        // tool_use without tool blocks normalizes to Stop (StreamEnd still emitted)
        ("tool_use", FinishReason::Stop),
    ];

    for (api_reason, expected) in cases {
        let app = anthropic::app();
        app.scope(async || {
            let _http = client::fake().with("api.anthropic.com/*", stream(vec![text_block(0, "Hello")], api_reason, 10));

            let events = collect_default_stream_events().await.unwrap();

            assert_eq!(stream_end(&events).reason, expected.as_str(), "{api_reason}");
        })
        .await;
    }
}

// provider tool citations

fn citations(events: &[StreamEvent]) -> Vec<(String, Option<String>)> {
    events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Citation(c) => Some((c.citation.url.clone(), c.citation.title.clone())),
            _ => None,
        })
        .collect()
}

#[laravel::test(app = anthropic::app)]
async fn streaming_emits_a_citation_for_a_fetched_url(_app: Application) {
    let fetched = empty_block(
        0,
        json!({
            "type": "web_fetch_tool_result",
            "tool_use_id": "srvtoolu_1",
            "content": {"type": "web_fetch_result", "url": "https://example.com/article", "content": {"type": "document", "title": "Article Title"}},
        }),
    );
    let _http = client::fake().with("api.anthropic.com/*", stream(vec![fetched, text_block(1, "The article argues X.")], "end_turn", 10));

    let events = collect_default_stream_events().await.unwrap();

    assert_eq!(citations(&events), [("https://example.com/article".to_string(), Some("Article Title".to_string()))]);
}

#[laravel::test(app = anthropic::app)]
async fn streaming_skips_citations_for_a_failed_fetch(_app: Application) {
    let failed = empty_block(
        0,
        json!({
            "type": "web_fetch_tool_result",
            "tool_use_id": "srvtoolu_1",
            "content": {"type": "web_fetch_tool_result_error", "error_code": "url_not_accessible"},
        }),
    );
    let _http = client::fake().with("api.anthropic.com/*", stream(vec![failed], "end_turn", 10));

    let events = collect_default_stream_events().await.unwrap();

    assert!(citations(&events).is_empty());
}

#[laravel::test(app = anthropic::app)]
async fn streaming_emits_one_citation_per_cited_web_search_source(_app: Application) {
    let citation = json!({"type": "citations_delta", "citation": {
        "type": "web_search_result_location", "url": "https://laravel-news.com/laravel-13", "title": "Laravel 13", "cited_text": "Laravel 13", "encrypted_index": "xyz",
    }});
    let search = empty_block(
        0,
        json!({
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_1",
            "content": [
                {"type": "web_search_result", "url": "https://laravel.com/docs/releases", "title": "Release Notes", "encrypted_content": "abc", "page_age": null},
                {"type": "web_search_result", "url": "https://laravel-news.com/laravel-13", "title": "Laravel 13", "encrypted_content": "def", "page_age": null},
            ],
        }),
    );
    let cited = |index: u64, text: &str| {
        vec![
            content_block_start(index, json!({"type": "text", "text": "", "citations": []})),
            content_block_delta(index, citation.clone()),
            content_block_delta(index, json!({"type": "text_delta", "text": text})),
            content_block_stop(index),
        ]
    };
    let _http = client::fake().with(
        "api.anthropic.com/*",
        stream(vec![search, cited(1, "The latest version is Laravel 13."), cited(2, " It ships with PHP 8.3 support.")], "end_turn", 10),
    );

    let events = collect_default_stream_events().await.unwrap();

    assert_eq!(citations(&events), [("https://laravel-news.com/laravel-13".to_string(), Some("Laravel 13".to_string()))]);
}

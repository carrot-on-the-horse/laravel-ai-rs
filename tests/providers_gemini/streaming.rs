//! Ported from tests/Feature/Providers/Gemini/StreamingTest.php.

use std::sync::Arc;

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::responses::data::FinishReason;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::{ProviderToolEvent, StreamEnd};
use laravel_ai_rs::{Error, agent};
use serde_json::{Value, json};

use crate::common::agents::{ProviderOptionsWithToolsAgent, StoredToolAgent};
use crate::common::gemini::{
    self, arguments_delta, body, collect_default_stream_events, collect_stream_events, interaction_completed, sse_response, step_delta,
    step_start, step_stop,
};
use crate::common::streaming::tool_input_events;
use crate::common::tools::FixedNumberGenerator;

const HOST: &str = "generativelanguage.googleapis.com/*";

fn completed() -> Value {
    interaction_completed(json!({}), "completed")
}

fn raw_delta(index: u64, delta: Value) -> Value {
    json!({"event_type": "step.delta", "index": index, "delta": delta})
}

fn bare_completed() -> Value {
    json!({"event_type": "interaction.completed", "status": "completed"})
}

fn function_call(index: u64) -> Value {
    step_start(index, json!({"type": "function_call", "id": "call_1", "name": "FixedNumberGenerator"}))
}

fn text_reply(text: &str) -> FakeResponse {
    sse_response(&[step_delta(0, "text", text), completed()])
}

fn provider_events(events: &[StreamEvent]) -> Vec<&ProviderToolEvent> {
    events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::ProviderToolEvent(p) => Some(p),
            _ => None,
        })
        .collect()
}

fn tool_calls(events: &[StreamEvent]) -> Vec<&laravel_ai_rs::responses::data::ToolCall> {
    events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::ToolCall(c) => Some(&c.tool_call),
            _ => None,
        })
        .collect()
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

fn fixed_number_agent() -> laravel_ai_rs::AnonymousAgent {
    agent().with_tools([Arc::new(FixedNumberGenerator::default()) as Arc<dyn laravel_ai_rs::Tool>])
}

// text streaming

#[laravel::test(app = gemini::app)]
async fn streaming_emits_provider_tool_events_for_code_execution_steps(_app: Application) {
    let _http = client::fake().with(
        HOST,
        sse_response(&[
            step_start(0, json!({"type": "code_execution_call", "id": "ce_1"})),
            step_delta(0, "text", "print(1)"),
            step_stop(0),
            step_start(1, json!({"type": "code_execution_result", "id": "ce_1"})),
            step_delta(1, "text", "1"),
            step_stop(1),
            step_start(2, json!({"type": "model_output"})),
            step_delta(2, "text", "The answer is 1."),
            step_stop(2),
            completed(),
        ]),
    );

    let events = collect_default_stream_events().await.unwrap();
    let provider = provider_events(&events);

    assert_eq!(provider.iter().map(|e| e.status.as_str()).collect::<Vec<_>>(), ["completed", "result_received"]);
    assert_eq!(provider[0].kind, "code_execution");
    assert_eq!(provider[0].provider, "gemini");
    assert_eq!(provider[1].kind, "code_execution");
}

#[laravel::test(app = gemini::app)]
async fn streaming_keeps_the_step_payload_gemini_only_sends_as_deltas(_app: Application) {
    let http = client::fake().with(
        HOST,
        client::sequence()
            .push(sse_response(&[
                step_start(0, json!({"type": "thought"})),
                raw_delta(0, json!({"type": "thought_signature", "signature": "sig_abc"})),
                step_stop(0),
                step_start(1, json!({"type": "code_execution_call", "id": "ce_1"})),
                raw_delta(1, json!({"type": "code_execution_call", "arguments": {"language": "python", "code": "print(1)"}})),
                step_stop(1),
                step_start(2, json!({"type": "function_call", "id": "call_1", "name": "FixedNumberGenerator", "arguments": []})),
                step_stop(2),
                completed(),
            ]))
            .push(sse_response(&[step_start(0, json!({"type": "model_output"})), step_delta(0, "text", "Done."), completed()])),
    );

    let events = collect_stream_events(fixed_number_agent()).await.unwrap();

    let provider = provider_events(&events);
    let sent = http.sent();
    assert_eq!(provider[0].data["arguments"], json!({"language": "python", "code": "print(1)"}));
    assert_eq!(body(&sent[1])["input"][1], json!({"type": "thought", "signature": "sig_abc"}));
    assert!(String::from_utf8_lossy(sent[1].body()).contains(r#""name":"FixedNumberGenerator","arguments":{}"#));
}

#[laravel::test(app = gemini::app)]
async fn streaming_replays_provider_tool_steps_when_continuing_after_a_function_call(_app: Application) {
    let http = client::fake().with(
        HOST,
        client::sequence()
            .push(sse_response(&[
                step_start(0, json!({"type": "code_execution_call", "id": "ce_1", "content": [{"type": "text", "text": "print(1)"}]})),
                step_stop(0),
                step_start(1, json!({"type": "code_execution_result", "id": "ce_1", "content": [{"type": "text", "text": "1"}]})),
                step_stop(1),
                step_start(2, json!({"type": "function_call", "id": "call_1", "name": "FixedNumberGenerator", "arguments": []})),
                step_stop(2),
                completed(),
            ]))
            .push(sse_response(&[step_start(0, json!({"type": "model_output"})), step_delta(0, "text", "Done."), completed()])),
    );

    collect_stream_events(fixed_number_agent()).await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    let types: Vec<Value> = body(&sent[1])["input"].as_array().unwrap().iter().map(|s| s["type"].clone()).collect();
    assert_eq!(types, ["user_input", "code_execution_call", "code_execution_result", "function_call", "function_result"]);
}

#[laravel::test(app = gemini::app)]
async fn streaming_emits_citation_events_for_annotations_on_the_completed_interaction(_app: Application) {
    let _http = client::fake().with(
        HOST,
        sse_response(&[
            step_start(0, json!({"type": "model_output"})),
            step_delta(0, "text", "Spain won Euro 2024."),
            json!({"event_type": "step.stop", "index": 0, "step": {"annotations": [
                {"type": "url_citation", "url": "https://example.com/euro", "title": "Euro 2024"},
                {"type": "url_citation", "url": "https://example.com/spain", "title": "Spain Wins"},
            ]}}),
            completed(),
        ]),
    );

    let events = collect_default_stream_events().await.unwrap();
    let citations: Vec<String> = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Citation(c) => Some(c.citation.url.clone()),
            _ => None,
        })
        .collect();

    assert_eq!(citations, ["https://example.com/euro", "https://example.com/spain"]);
}

#[laravel::test(app = gemini::app)]
async fn streaming_emits_text_events(_app: Application) {
    let _http = client::fake().with(
        HOST,
        sse_response(&[
            step_start(0, json!({"type": "model_output"})),
            step_delta(0, "text", "Hello"),
            step_delta(0, "text", " world"),
            step_stop(0),
            completed(),
        ]),
    );

    let events = collect_default_stream_events().await.unwrap();
    let n = events.len();

    assert!(matches!(events[0], StreamEvent::StreamStart(_)));
    assert!(matches!(events[1], StreamEvent::TextStart(_)));
    assert!(matches!(&events[2], StreamEvent::TextDelta(d) if d.delta == "Hello"));
    assert!(matches!(&events[3], StreamEvent::TextDelta(d) if d.delta == " world"));
    assert!(matches!(events[n - 2], StreamEvent::TextEnd(_)));
    assert!(matches!(events[n - 1], StreamEvent::StreamEnd(_)));
}

#[laravel::test(app = gemini::app)]
async fn streaming_posts_to_the_interactions_endpoint_with_sse_and_the_stream_flag(_app: Application) {
    let http = client::fake().with(HOST, text_reply("Hello"));

    collect_default_stream_events().await.unwrap();

    let sent = http.sent();
    assert!(sent[0].url().contains("interactions?alt=sse"));
    assert_eq!(body(&sent[0])["stream"], true);
}

// tool calls

#[laravel::test(app = gemini::app)]
async fn streaming_handles_tool_calls(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::sequence().push(sse_response(&[function_call(0), step_stop(0), completed()])).push(text_reply("The number is 72019")),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();
    let calls = tool_calls(&events);

    assert!(!calls.is_empty());
    assert_eq!(calls[0].name, "FixedNumberGenerator");
    assert_eq!(calls[0].id, "call_1");
}

#[laravel::test(app = gemini::app)]
async fn streaming_accumulates_function_call_arguments_from_argument_deltas(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::sequence()
            .push(sse_response(&[
                function_call(0),
                arguments_delta(0, "{\"see"),
                arguments_delta(0, "d\": 7}"),
                step_stop(0),
                bare_completed(),
            ]))
            .push(text_reply("Done")),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    assert_eq!(Value::Object(tool_calls(&events)[0].arguments.clone()), json!({"seed": 7}));
}

fn requires_action_with_seed() -> FakeResponse {
    sse_response(&[
        function_call(0),
        arguments_delta(0, "{\"see"),
        arguments_delta(0, "d\": 7}"),
        step_stop(0),
        interaction_completed(json!({}), "requires_action"),
    ])
}

#[laravel::test(app = gemini::app)]
async fn streaming_emits_the_tool_input_as_it_arrives_before_the_tool_call(_app: Application) {
    let _http = client::fake().with(HOST, client::sequence().push(requires_action_with_seed()).push(text_reply("Done")));

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    assert_eq!(
        tool_input_events(&events),
        [
            json!(["start", "call_1", "FixedNumberGenerator"]),
            json!(["delta", "call_1", "{\"see"]),
            json!(["delta", "call_1", "d\": 7}"]),
            json!(["call", "call_1", {"seed": 7}]),
        ]
    );
}

#[laravel::test(app = gemini::app)]
async fn streaming_fails_a_tool_call_the_length_limit_cut_off_instead_of_calling_it(_app: Application) {
    let _http = client::fake().with(
        HOST,
        sse_response(&[function_call(0), arguments_delta(0, "{\"see"), interaction_completed(json!({}), "incomplete")]),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    assert_eq!(
        tool_input_events(&events),
        [json!(["start", "call_1", "FixedNumberGenerator"]), json!(["delta", "call_1", "{\"see"]), json!(["error", "call_1", "{\"see"])]
    );
}

#[laravel::test(app = gemini::app)]
async fn streamed_argument_deltas_are_replayed_to_gemini_as_an_object(_app: Application) {
    let http = client::fake().with(HOST, client::sequence().push(requires_action_with_seed()).push(text_reply("Done")));

    collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    assert!(String::from_utf8_lossy(http.sent()[1].body()).contains(r#""name":"FixedNumberGenerator","arguments":{"seed":7}"#));
}

#[laravel::test(app = gemini::app)]
async fn streaming_tool_loop_emits_a_single_stream_end_with_accumulated_usage(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::sequence()
            .push(sse_response(&[
                function_call(0),
                step_stop(0),
                interaction_completed(json!({"total_input_tokens": 10, "total_output_tokens": 5}), "completed"),
            ]))
            .push(sse_response(&[
                step_delta(0, "text", "The number is 72019"),
                interaction_completed(json!({"total_input_tokens": 20, "total_output_tokens": 10}), "completed"),
            ])),
    );

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();
    let ends = stream_ends(&events);

    assert_eq!(ends.len(), 1);
    assert_eq!(ends[0].reason, FinishReason::Stop.as_str());
    assert_eq!(ends[0].usage.input_tokens, 30);
    assert_eq!(ends[0].usage.output_tokens, 15);
}

#[laravel::test(app = gemini::app)]
async fn streaming_replays_thought_steps_verbatim_into_the_tool_call_continuation(_app: Application) {
    let http = client::fake().with(
        HOST,
        client::sequence()
            .push(sse_response(&[
                step_start(0, json!({"type": "thought"})),
                step_delta(0, "thought_summary", "thinking..."),
                raw_delta(0, json!({"type": "thought_signature", "signature": "sig_stream_555"})),
                step_stop(0),
                function_call(1),
                step_stop(1),
                completed(),
            ]))
            .push(text_reply("The number is 72019")),
    );

    collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();

    let input = body(&http.sent()[1])["input"].as_array().unwrap().clone();
    let replayed: Vec<Value> = input.into_iter().filter(|s| s["type"] == "thought").collect();
    assert_eq!(
        replayed,
        [json!({"type": "thought", "summary": [{"type": "text", "text": "thinking..."}], "signature": "sig_stream_555"})]
    );
}

#[laravel::test(app = gemini::app)]
async fn a_completed_event_sent_without_an_interaction_wrapper_still_closes_the_stream(_app: Application) {
    let _http = client::fake()
        .with(HOST, client::sequence().push(sse_response(&[function_call(0), step_stop(0), bare_completed()])).push(text_reply("Done")));

    let events = collect_stream_events(ProviderOptionsWithToolsAgent).await.unwrap();
    let calls = tool_calls(&events);

    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "call_1");
}

// thinking blocks

#[laravel::test(app = gemini::app)]
async fn streaming_handles_thought_summary_deltas(_app: Application) {
    let _http = client::fake().with(
        HOST,
        sse_response(&[
            step_start(0, json!({"type": "thought"})),
            step_delta(0, "thought_summary", "Let me think..."),
            step_stop(0),
            step_start(1, json!({"type": "model_output"})),
            step_delta(1, "text", "Answer"),
            step_stop(1),
            completed(),
        ]),
    );

    let events = collect_default_stream_events().await.unwrap();

    for kind in ["reasoning_start", "reasoning_delta", "reasoning_end"] {
        assert!(events.iter().any(|e| e.kind() == kind), "missing {kind}");
    }
    let delta = events.iter().find_map(|e| match e {
        StreamEvent::ReasoningDelta(d) => Some(d.delta.clone()),
        _ => None,
    });
    assert_eq!(delta.as_deref(), Some("Let me think..."));
}

// error handling

#[laravel::test(app = gemini::app)]
async fn streaming_error_event_stops_stream(_app: Application) {
    let _http = client::fake()
        .with(HOST, sse_response(&[json!({"event_type": "error", "error": {"code": "overloaded", "message": "Server overloaded"}})]));

    let error = collect_default_stream_events().await.unwrap_err();

    let Error::Stream(Some(event)) = error else { panic!("expected a stream error, got {error:?}") };
    assert_eq!(event.kind, "overloaded");
    assert_eq!(event.message, "Server overloaded");
}

// usage tracking

#[laravel::test(app = gemini::app)]
async fn streaming_captures_usage_from_the_completed_event(_app: Application) {
    let _http = client::fake().with(
        HOST,
        sse_response(&[
            step_delta(0, "text", "Hello"),
            interaction_completed(json!({"total_input_tokens": 42, "total_output_tokens": 10, "total_cached_tokens": 5}), "completed"),
        ]),
    );

    let events = collect_default_stream_events().await.unwrap();
    let end = stream_ends(&events)[0];

    assert_eq!(end.usage.input_tokens, 42);
    assert_eq!(end.usage.output_tokens, 10);
    assert_eq!(end.usage.cache_read_input_tokens, Some(5));
}

#[laravel::test(app = gemini::app)]
async fn streaming_finish_reason_maps_from_the_interaction_status(app: Application) {
    for (status, expected) in [("completed", FinishReason::Stop), ("incomplete", FinishReason::Length)] {
        app.scope(async || {
            let _http = client::fake().with(HOST, sse_response(&[step_delta(0, "text", "Hello"), interaction_completed(json!({}), status)]));

            let events = collect_default_stream_events().await.unwrap();

            assert_eq!(stream_ends(&events)[0].reason, expected.as_str(), "{status}");
        })
        .await;
    }
}

// stored interactions

#[laravel::test(app = gemini::app)]
async fn a_stored_stream_is_continued_with_previous_interaction_id(_app: Application) {
    let http = client::fake().with(
        HOST,
        client::sequence().push(sse_response(&[function_call(0), step_stop(0), completed()])).push(text_reply("The number is 72019")),
    );

    collect_stream_events(StoredToolAgent::default()).await.unwrap();

    let follow_up = body(&http.sent()[1]);
    assert_eq!(follow_up["previous_interaction_id"], "int_123");
    assert_eq!(follow_up["input"].as_array().unwrap().len(), 1);
    assert_eq!(follow_up["input"][0]["type"], "function_result");
    assert_eq!(follow_up["input"][0]["call_id"], "call_1");
}

#[laravel::test(app = gemini::app)]
async fn a_stored_stream_without_an_interaction_id_replays_the_full_history(_app: Application) {
    let http = client::fake()
        .with(HOST, client::sequence().push(sse_response(&[function_call(0), step_stop(0), bare_completed()])).push(text_reply("Done")));

    collect_stream_events(StoredToolAgent::default()).await.unwrap();

    let follow_up = body(&http.sent()[1]);
    assert!(follow_up.get("previous_interaction_id").is_none());
    let types: Vec<Value> = follow_up["input"].as_array().unwrap().iter().map(|s| s["type"].clone()).collect();
    assert_eq!(types, ["user_input", "function_call", "function_result"]);
}

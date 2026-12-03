//! Ported from tests/Feature/Providers/Bedrock/StreamingTest.php.

use std::sync::Arc;

use laravel::http::client::{self, HttpFake};
use laravel::testing::prelude::*;
use laravel_ai_rs::Tool;
use laravel_ai_rs::gateway::text_loop::LoopInput;
use laravel_ai_rs::streaming::StreamEvent;
use serde_json::{Value, json};

use crate::common::streaming::tool_input_events;
use crate::common::tools::FixedNumberGenerator;
use crate::helpers::{
    self, MODEL, body, content_block_delta, content_block_start, content_block_stop, input, message_stop, stream, stream_result,
};

fn fixed() -> Vec<Arc<dyn Tool>> {
    vec![Arc::new(FixedNumberGenerator::default())]
}

fn with_tools(model: &str) -> LoopInput {
    LoopInput { tools: fixed(), ..input(model) }
}

fn tool_use_start(index: u64) -> Value {
    content_block_start(index, Some(json!({"toolUse": {"toolUseId": "t1", "name": "FixedNumberGenerator"}})))
}

fn done_turn() -> Vec<Value> {
    vec![content_block_start(0, None), content_block_delta(0, json!({"text": "Done"})), content_block_stop(0), message_stop("end_turn")]
}

/// Stream a tool step then a final answer, returning the fake to inspect the follow-up.
async fn tool_loop(first: Vec<Value>, model: &str) -> HttpFake {
    let http = client::fake().with("*", client::sequence().push(stream_result(&first)).push(stream_result(&done_turn())));
    stream(with_tools(model)).await.unwrap();
    http
}

/// The assistant turn the follow-up request replays.
fn assistant_turn(http: &HttpFake) -> Value {
    body(http.sent().last().unwrap())["messages"][0].clone()
}

#[laravel::test(app = helpers::app)]
async fn streaming_handles_reasoning_and_text_blocks(_app: Application) {
    let _http = client::fake().with(
        "*",
        stream_result(&[
            content_block_start(0, None),
            content_block_delta(0, json!({"reasoningContent": {"text": "Let me think"}})),
            content_block_delta(0, json!({"reasoningContent": {"text": " carefully"}})),
            content_block_delta(0, json!({"reasoningContent": {"signature": "sig-abc"}})),
            content_block_stop(0),
            content_block_start(1, None),
            content_block_delta(1, json!({"text": "Hello "})),
            content_block_delta(1, json!({"text": "world"})),
            content_block_stop(1),
            message_stop("end_turn"),
        ]),
    );

    let events = stream(input(MODEL)).await.unwrap();

    let kinds: Vec<&str> = events.iter().map(StreamEvent::kind).collect();
    assert_eq!(
        kinds,
        [
            "stream_start",
            "reasoning_start",
            "reasoning_delta",
            "reasoning_delta",
            "reasoning_end",
            "text_start",
            "text_delta",
            "text_delta",
            "text_end",
            "stream_end"
        ]
    );
    let deltas: Vec<&str> = events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::ReasoningDelta(e) => Some(e.delta.as_str()),
            StreamEvent::TextDelta(e) => Some(e.delta.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(deltas, ["Let me think", " carefully", "Hello ", "world"]);
}

#[laravel::test(app = helpers::app)]
async fn each_text_block_in_a_stream_gets_a_distinct_message_id(_app: Application) {
    let _http = client::fake().with(
        "*",
        stream_result(&[
            content_block_start(0, None),
            content_block_delta(0, json!({"text": "first"})),
            content_block_stop(0),
            content_block_start(1, None),
            content_block_delta(1, json!({"text": "second"})),
            content_block_stop(1),
            message_stop("end_turn"),
        ]),
    );

    let events = stream(input(MODEL)).await.unwrap();

    let starts: Vec<&str> = events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::TextStart(e) => Some(e.message_id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(starts.len(), 2);
    assert_ne!(starts[0], starts[1]);
}

#[laravel::test(app = helpers::app)]
async fn streaming_emits_the_tool_input_as_it_arrives_before_the_tool_call(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::sequence()
            .push(stream_result(&[
                tool_use_start(0),
                content_block_delta(0, json!({"toolUse": {"input": ""}})),
                content_block_delta(0, json!({"toolUse": {"input": "{\"sta"}})),
                content_block_delta(0, json!({"toolUse": {"input": "rt\":1}"}})),
                content_block_stop(0),
                message_stop("tool_use"),
            ]))
            .push(stream_result(&done_turn())),
    );

    let events = stream(with_tools(MODEL)).await.unwrap();

    assert_eq!(
        tool_input_events(&events),
        [
            json!(["start", "t1", "FixedNumberGenerator"]),
            json!(["delta", "t1", "{\"sta"]),
            json!(["delta", "t1", "rt\":1}"]),
            json!(["call", "t1", {"start": 1}]),
        ]
    );
}

#[laravel::test(app = helpers::app)]
async fn streaming_fails_a_tool_call_the_length_limit_cut_off_instead_of_calling_it(_app: Application) {
    let _http = client::fake().with(
        "*",
        stream_result(&[
            tool_use_start(0),
            content_block_delta(0, json!({"toolUse": {"input": "{\"sta"}})),
            content_block_stop(0),
            message_stop("max_tokens"),
        ]),
    );

    let events = stream(with_tools(MODEL)).await.unwrap();

    assert_eq!(
        tool_input_events(&events),
        [json!(["start", "t1", "FixedNumberGenerator"]), json!(["delta", "t1", "{\"sta"]), json!(["error", "t1", "{\"sta"])]
    );
}

#[laravel::test(app = helpers::app)]
async fn streaming_round_trips_reasoning_block_on_follow_up_tool_step(_app: Application) {
    let http = tool_loop(
        vec![
            content_block_start(0, None),
            content_block_delta(0, json!({"reasoningContent": {"text": "I should call the tool"}})),
            content_block_delta(0, json!({"reasoningContent": {"signature": "sig-xyz"}})),
            content_block_stop(0),
            tool_use_start(1),
            content_block_delta(1, json!({"toolUse": {"input": "{}"}})),
            content_block_stop(1),
            message_stop("tool_use"),
        ],
        MODEL,
    )
    .await;

    let turn = assistant_turn(&http);
    assert_eq!(turn["role"], "assistant");
    assert_eq!(turn["content"][0], json!({"reasoningContent": {"reasoningText": {"text": "I should call the tool", "signature": "sig-xyz"}}}));
    assert_eq!(turn["content"][1]["toolUse"]["toolUseId"], "t1");
    assert_eq!(turn["content"][1]["toolUse"]["name"], "FixedNumberGenerator");
}

#[laravel::test(app = helpers::app)]
async fn streaming_does_not_round_trip_an_empty_text_block_on_follow_up_tool_step(_app: Application) {
    let http = tool_loop(
        vec![
            content_block_start(0, None),
            content_block_delta(0, json!({"text": ""})),
            content_block_stop(0),
            tool_use_start(1),
            content_block_delta(1, json!({"toolUse": {"input": "{}"}})),
            content_block_stop(1),
            message_stop("tool_use"),
        ],
        "anthropic.claude-sonnet-5",
    )
    .await;

    let content = assistant_turn(&http)["content"].as_array().cloned().unwrap();
    assert_eq!(content.len(), 1);
    assert!(content[0].get("toolUse").is_some());
}

#[laravel::test(app = helpers::app)]
async fn streaming_preserves_empty_text_blocks_between_reasoning_blocks_on_follow_up_tool_step(_app: Application) {
    let http = tool_loop(
        vec![
            content_block_start(0, None),
            content_block_delta(0, json!({"reasoningContent": {"text": "I should call the tool"}})),
            content_block_delta(0, json!({"reasoningContent": {"signature": "sig-1"}})),
            content_block_stop(0),
            content_block_start(1, None),
            content_block_delta(1, json!({"text": ""})),
            content_block_stop(1),
            content_block_start(2, None),
            content_block_delta(2, json!({"reasoningContent": {"text": "I need the result"}})),
            content_block_delta(2, json!({"reasoningContent": {"signature": "sig-2"}})),
            content_block_stop(2),
            tool_use_start(3),
            content_block_delta(3, json!({"toolUse": {"input": "{}"}})),
            content_block_stop(3),
            message_stop("tool_use"),
        ],
        "anthropic.claude-sonnet-5",
    )
    .await;

    let content = assistant_turn(&http)["content"].as_array().cloned().unwrap();
    assert_eq!(content.len(), 4);
    assert_eq!(content[0], json!({"reasoningContent": {"reasoningText": {"text": "I should call the tool", "signature": "sig-1"}}}));
    assert_eq!(content[1], json!({"text": ""}));
    assert_eq!(content[2], json!({"reasoningContent": {"reasoningText": {"text": "I need the result", "signature": "sig-2"}}}));
    assert_eq!(content[3]["toolUse"]["toolUseId"], "t1");
    assert_eq!(content[3]["toolUse"]["name"], "FixedNumberGenerator");
}

#[laravel::test(app = helpers::app)]
async fn streaming_does_not_round_trip_an_empty_reasoning_block_on_follow_up_tool_step(_app: Application) {
    for delta in [
        json!({"reasoningContent": {"text": ""}}),
        json!({"reasoningContent": {"signature": ""}}),
        json!({"reasoningContent": {"redactedContent": ""}}),
    ] {
        let http = tool_loop(
            vec![
                content_block_start(0, None),
                content_block_delta(0, delta.clone()),
                content_block_stop(0),
                tool_use_start(1),
                content_block_delta(1, json!({"toolUse": {"input": "{}"}})),
                content_block_stop(1),
                message_stop("tool_use"),
            ],
            "anthropic.claude-sonnet-5",
        )
        .await;

        let content = assistant_turn(&http)["content"].as_array().cloned().unwrap();
        assert_eq!(content.len(), 1, "{delta}");
        assert!(content[0].get("toolUse").is_some(), "{delta}");
    }
}

#[laravel::test(app = helpers::app)]
async fn streaming_omits_an_empty_reasoning_signature_on_follow_up_tool_step(_app: Application) {
    let http = tool_loop(
        vec![
            content_block_start(0, None),
            content_block_delta(0, json!({"reasoningContent": {"text": "I should call the tool"}})),
            content_block_stop(0),
            tool_use_start(1),
            content_block_delta(1, json!({"toolUse": {"input": "{}"}})),
            content_block_stop(1),
            message_stop("tool_use"),
        ],
        "openai.gpt-oss-120b-1:0",
    )
    .await;

    assert_eq!(assistant_turn(&http)["content"][0], json!({"reasoningContent": {"reasoningText": {"text": "I should call the tool"}}}));
}

#[laravel::test(app = helpers::app)]
async fn streaming_round_trips_redacted_reasoning_block(_app: Application) {
    let http = tool_loop(
        vec![
            content_block_start(0, None),
            content_block_delta(0, json!({"reasoningContent": {"redactedContent": "redacted-bytes"}})),
            content_block_stop(0),
            tool_use_start(1),
            content_block_delta(1, json!({"toolUse": {"input": "{}"}})),
            content_block_stop(1),
            message_stop("tool_use"),
        ],
        MODEL,
    )
    .await;

    assert_eq!(assistant_turn(&http)["content"][0], json!({"reasoningContent": {"redactedContent": "redacted-bytes"}}));
}

//! Ported from tests/Feature/Providers/OpenAiCompatible/ReasoningTest.php.

use laravel::http::client::{self, HttpFake};
use laravel::testing::prelude::*;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::combine_reasoning;
use laravel_ai_rs::{Promptable, agent};
use serde_json::{Map, Value, json};

use crate::common::agents::ProviderOptionsWithToolsAgent;
use crate::helpers::{self, body, chunk, sse};

const PROVIDER: &str = "openai-compatible";
const FIELDS: [&str; 2] = ["reasoning_content", "reasoning"];

/// `openAiCompatibleToolCallResponse()`.
fn tool_call_response(reasoning: Map<String, Value>) -> Value {
    let mut message = json!({"role": "assistant", "content": null});
    message.as_object_mut().unwrap().extend(reasoning);
    message["tool_calls"] = json!([{"id": "call_1", "type": "function", "function": {"name": "FixedNumberGenerator", "arguments": "{}"}}]);
    json!({
        "id": "chatcmpl-tool",
        "object": "chat.completion",
        "model": "local-model",
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    })
}

/// `openAiCompatibleTextResponse()`.
fn text_response(text: &str) -> Value {
    json!({
        "id": "chatcmpl-text",
        "object": "chat.completion",
        "model": "local-model",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1},
    })
}

/// `openAiCompatibleReplayedToolCallMessage()`.
fn replayed_tool_call_message(http: &HttpFake) -> Value {
    body(&http.sent()[1])["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|m| m["role"] == "assistant" && m.get("tool_calls").is_some())
        .cloned()
        .expect("an assistant message with tool calls")
}

fn field(name: &str, value: &str) -> Map<String, Value> {
    let mut map = Map::new();
    map.insert(name.into(), value.into());
    map
}

#[laravel::test(app = helpers::app)]
async fn prompt_reads_reasoning_off_the_response(app: Application) {
    for field in FIELDS {
        app.scope(async || {
            let _http = client::fake().with(
                "*",
                client::response().json(json!({
                    "id": "chatcmpl-123",
                    "object": "chat.completion",
                    "model": "local-model",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello", field: "Let me think..."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                })),
            );

            let response = agent().prompt("Hi").provider(PROVIDER).await.unwrap();

            assert_eq!(response.reasoning, "Let me think...", "{field}");
            assert_eq!(response.text, "Hello", "{field}");
        })
        .await;
    }
}

#[laravel::test(app = helpers::app)]
async fn streaming_emits_reasoning_events_before_the_text(app: Application) {
    for field in FIELDS {
        app.scope(async || {
            let _http = client::fake().with(
                "*",
                sse(vec![
                    chunk(json!({"role": "assistant", field: "Let me "}), None),
                    chunk(json!({field: "think..."}), None),
                    chunk(json!({"content": "Hello"}), None),
                    chunk(json!({}), Some("stop")),
                ]),
            );

            let events = agent().stream("Hi").provider(PROVIDER).await.unwrap().collect_events().await.unwrap();

            assert!(matches!(events[1], StreamEvent::ReasoningStart(_)), "{field}");
            assert!(matches!(&events[2], StreamEvent::ReasoningDelta(d) if d.delta == "Let me "), "{field}");
            assert!(matches!(&events[3], StreamEvent::ReasoningDelta(d) if d.delta == "think..."), "{field}");
            assert!(matches!(events[4], StreamEvent::ReasoningEnd(_)), "{field}");
            assert!(matches!(events[5], StreamEvent::TextStart(_)), "{field}");
            assert!(matches!(&events[6], StreamEvent::TextDelta(d) if d.delta == "Hello"), "{field}");
            assert_eq!(combine_reasoning(&events), "Let me think...", "{field}");
        })
        .await;
    }
}

#[laravel::test(app = helpers::app)]
async fn tool_loops_send_reasoning_back_under_the_field_the_server_used(app: Application) {
    for name in FIELDS {
        app.scope(async || {
            let http = client::fake().with(
                "*",
                client::sequence()
                    .push(client::response().json(tool_call_response(field(name, "I need a number."))))
                    .push(client::response().json(text_response("The number is 72019"))),
            );

            ProviderOptionsWithToolsAgent.prompt("Generate a number").provider(PROVIDER).await.unwrap();

            assert_eq!(
                replayed_tool_call_message(&http),
                json!({
                    "role": "assistant",
                    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "FixedNumberGenerator", "arguments": "{}"}}],
                    name: "I need a number.",
                }),
                "{name}"
            );
        })
        .await;
    }
}

#[laravel::test(app = helpers::app)]
async fn streamed_tool_loops_send_reasoning_back_under_the_field_the_server_used(app: Application) {
    for name in FIELDS {
        app.scope(async || {
            let http = client::fake().with(
                "*",
                client::sequence()
                    .push(sse(vec![
                        chunk(json!({"role": "assistant", name: "I need "}), None),
                        chunk(json!({name: "a number."}), None),
                        chunk(
                            json!({"tool_calls": [{"index": 0, "id": "call_1", "type": "function", "function": {"name": "FixedNumberGenerator", "arguments": "{}"}}]}),
                            None,
                        ),
                        chunk(json!({}), Some("tool_calls")),
                    ]))
                    .push(sse(vec![chunk(json!({"role": "assistant", "content": "The number is 72019"}), None), chunk(json!({}), Some("stop"))])),
            );

            let mut response = ProviderOptionsWithToolsAgent.stream("Generate a number").provider(PROVIDER).await.unwrap();
            response.collect_events().await.unwrap();

            assert_eq!(replayed_tool_call_message(&http)[name], "I need a number.", "{name}");
        })
        .await;
    }
}

#[laravel::test(app = helpers::app)]
async fn tool_loops_send_no_reasoning_when_the_server_returned_none(_app: Application) {
    let http = client::fake().with(
        "*",
        client::sequence()
            .push(client::response().json(tool_call_response(Map::new())))
            .push(client::response().json(text_response("The number is 72019"))),
    );

    ProviderOptionsWithToolsAgent.prompt("Generate a number").provider(PROVIDER).await.unwrap();

    let message = replayed_tool_call_message(&http);
    assert!(message.get("reasoning").is_none() && message.get("reasoning_content").is_none(), "{message}");
}

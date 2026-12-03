//! Ported from tests/Feature/Providers/DeepSeek/ReasoningTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::agent::ProviderSelection;
use laravel_ai_rs::messages::{AssistantMessage, Message};
use laravel_ai_rs::responses::data::{ToolCall, ToolResult};
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::{Agent, Promptable};
use serde_json::{Map, Value, json};

use crate::common::agents::{AssistantAgent, ProviderOptionsWithToolsAgent, ToolUsingAgent};
use crate::common::streaming::collect_stream_events;
use crate::helpers::{
    self, HOST, chunk, chunk_finish, chunk_tool_call_delta, chunk_tool_call_start, done, fake_response, filter_messages, find_message,
    request_messages, sse_response, usage,
};

/// The `Tests\Fixtures\Agents\Historical*Agent` fixtures: a DeepSeek conversation to continue.
struct HistoricalAgent(Vec<Message>);

impl Agent for HistoricalAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn provider(&self) -> Option<ProviderSelection> {
        Some("deepseek".into())
    }

    fn messages(&self) -> Vec<Message> {
        self.0.clone()
    }
}

fn keyword() -> Map<String, Value> {
    json!({"keyword": "lampu"}).as_object().cloned().unwrap()
}

/// A tool call turn with the given replay blocks, its result, and a follow-up question.
fn historical_tool_call_agent(id: &str, replay_blocks: Vec<Value>) -> HistoricalAgent {
    HistoricalAgent(vec![
        Message::user("check stock"),
        Message::Assistant(AssistantMessage {
            content: "Found the products.".into(),
            tool_calls: vec![ToolCall::new(id, "SearchProducts", keyword()).with_result_id(id)],
            replay_blocks,
            replay_blocks_provider: None,
        }),
        Message::tool_results(vec![ToolResult::new(id, "SearchProducts", keyword(), r#"[{"name":"Lampu LED"}]"#).with_result_id(id)]),
        Message::user("tell me more"),
    ])
}

#[laravel::test(app = helpers::app)]
async fn prompt_reads_reasoning_content_off_the_response(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::response().json(json!({
            "id": "chatcmpl-deepseek-123",
            "object": "chat.completion",
            "model": "deepseek-reasoner",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello", "reasoning_content": "Let me think..."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        })),
    );

    assert_eq!(AssistantAgent.prompt("Hi").provider("deepseek").await.unwrap().reasoning, "Let me think...");
}

#[laravel::test(app = helpers::app)]
async fn preserves_reasoning_content_across_tool_call_loops(_app: Application) {
    let http = client::fake().with(
        HOST,
        client::sequence()
            .push(client::response().json(json!({
                "id": "chatcmpl-deepseek-tool-123",
                "object": "chat.completion",
                "model": "deepseek-chat",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": null,
                        "reasoning_content": "Let me think. I need to call the FixedNumberGenerator.",
                        "tool_calls": [{"id": "call_123", "type": "function", "function": {"name": "FixedNumberGenerator", "arguments": "{}"}}],
                    },
                    "finish_reason": "tool_calls",
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            })))
            .push(fake_response("The number is 72019")),
    );

    ToolUsingAgent::fixed().prompt("Generate a number").provider("deepseek").await.unwrap();

    let messages = request_messages(&http, 1);
    let assistant = find_message(&messages, "assistant", Some("tool_calls")).expect("the tool call turn is replayed");
    assert_eq!(assistant["reasoning_content"], "Let me think. I need to call the FixedNumberGenerator.");
    assert_eq!(assistant["tool_calls"][0]["function"]["name"], "FixedNumberGenerator");
}

#[laravel::test(app = helpers::app)]
async fn emits_reasoning_start_delta_and_end_events_while_streaming(_app: Application) {
    let _http = client::fake().with(
        HOST,
        sse_response(&[
            chunk(json!({"role": "assistant", "reasoning_content": "Hmm, let"})),
            chunk(json!({"reasoning_content": " me think."})),
            chunk(json!({"content": "Hello"})),
            chunk(json!({"content": " world"})),
            chunk_finish("stop", usage(10, 5)),
            done(),
        ]),
    );

    let events = collect_stream_events(AssistantAgent, "deepseek").await.unwrap();

    assert!(matches!(events[0], StreamEvent::StreamStart(_)));
    assert!(matches!(events[1], StreamEvent::ReasoningStart(_)));
    assert!(matches!(&events[2], StreamEvent::ReasoningDelta(d) if d.delta == "Hmm, let"));
    assert!(matches!(&events[3], StreamEvent::ReasoningDelta(d) if d.delta == " me think."));
    assert!(matches!(events[4], StreamEvent::ReasoningEnd(_)));
    assert!(matches!(events[5], StreamEvent::TextStart(_)));
    assert!(matches!(&events[6], StreamEvent::TextDelta(d) if d.delta == "Hello"));
    assert!(matches!(&events[7], StreamEvent::TextDelta(d) if d.delta == " world"));
    assert!(matches!(events[8], StreamEvent::TextEnd(_)));
    assert!(matches!(events[9], StreamEvent::StreamEnd(_)));
}

#[laravel::test(app = helpers::app)]
async fn preserves_reasoning_content_across_streaming_tool_call_loops(_app: Application) {
    let http = client::fake().with(
        HOST,
        client::sequence()
            .push(sse_response(&[
                chunk(json!({"role": "assistant", "reasoning_content": "Thinking process..."})),
                chunk_tool_call_start(0, "call_1", "FixedNumberGenerator"),
                chunk_tool_call_delta(0, "{}"),
                chunk_finish("tool_calls", usage(10, 5)),
                done(),
            ]))
            .push(sse_response(&[
                chunk(json!({"role": "assistant", "content": "The number is 72019"})),
                chunk_finish("stop", usage(20, 10)),
                done(),
            ])),
    );

    collect_stream_events(ProviderOptionsWithToolsAgent, "deepseek").await.unwrap();

    let messages = request_messages(&http, 1);
    let assistant = find_message(&messages, "assistant", Some("tool_calls")).expect("the tool call turn is replayed");
    assert_eq!(assistant["reasoning_content"], "Thinking process...");
    assert_eq!(assistant["tool_calls"][0]["function"]["name"], "FixedNumberGenerator");
}

#[laravel::test(app = helpers::app)]
async fn strips_reasoning_from_deepseek_reasoner_historical_messages_without_tool_calls(_app: Application) {
    let http = client::fake().with(
        HOST,
        client::response().json(json!({
            "id": "chatcmpl-reasoner-2",
            "object": "chat.completion",
            "model": "deepseek-reasoner",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "The answer is 6."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        })),
    );

    // `HistoricalReasoningWithoutToolCallsAgent`.
    let agent = HistoricalAgent(vec![
        Message::user("What is 4+4?"),
        Message::Assistant(AssistantMessage {
            content: "The answer is 8.".into(),
            replay_blocks: vec![json!({"type": "reasoning", "reasoning_content": "Let me think... 4+4 = 8."})],
            ..Default::default()
        }),
    ]);
    agent.prompt("What is 3+3?").provider("deepseek").model("deepseek-reasoner").await.unwrap();

    let messages = request_messages(&http, 0);
    let assistant = find_message(&messages, "assistant", None).unwrap();
    assert_eq!(assistant["content"], "The answer is 8.");
    assert!(assistant.get("reasoning_content").is_none());
    assert!(assistant.get("tool_calls").is_none());
}

#[laravel::test(app = helpers::app)]
async fn defaults_reasoning_content_to_empty_string_when_historical_reasoning_is_empty(_app: Application) {
    let http = client::fake().with(HOST, fake_response("Here you go."));

    // `HistoricalToolCallWithEmptyReasoningAgent`.
    historical_tool_call_agent("call_empty", vec![json!({"type": "reasoning", "reasoning_content": ""})])
        .prompt("tell me more")
        .provider("deepseek")
        .await
        .unwrap();

    let messages = request_messages(&http, 0);
    let assistant = find_message(&messages, "assistant", None).unwrap();
    assert_eq!(assistant["content"], "Found the products.");
    assert_eq!(assistant["reasoning_content"], "");
    assert_eq!(assistant["tool_calls"].as_array().unwrap().len(), 1);
    assert_eq!(assistant["tool_calls"][0]["function"]["name"], "SearchProducts");
    assert_eq!(filter_messages(&messages, "tool").len(), 1);
}

#[laravel::test(app = helpers::app)]
async fn defaults_reasoning_content_to_empty_string_when_historical_reasoning_is_missing(_app: Application) {
    let http = client::fake().with(HOST, fake_response("Sure, here is the info."));

    // `HistoricalToolCallWithoutReasoningAgent`.
    historical_tool_call_agent("call_1", Vec::new()).prompt("tell me more").provider("deepseek").await.unwrap();

    let messages = request_messages(&http, 0);
    let assistant = find_message(&messages, "assistant", None).unwrap();
    assert_eq!(assistant["content"], "Found the products.");
    assert_eq!(assistant["reasoning_content"], "");
    assert_eq!(assistant["tool_calls"].as_array().unwrap().len(), 1);
    assert_eq!(assistant["tool_calls"][0]["function"]["name"], "SearchProducts");
    assert_eq!(filter_messages(&messages, "tool").len(), 1);
}

#[laravel::test(app = helpers::app)]
async fn preserves_tool_calls_when_historical_reasoning_content_is_present(_app: Application) {
    let http = client::fake().with(HOST, fake_response("Here you go."));

    // `HistoricalToolCallWithReasoningAgent`.
    historical_tool_call_agent("call_1", vec![json!({"type": "reasoning", "reasoning_content": "I need to search for lampu products."})])
        .prompt("tell me more")
        .provider("deepseek")
        .await
        .unwrap();

    let messages = request_messages(&http, 0);
    let assistant = find_message(&messages, "assistant", None).unwrap();
    assert_eq!(assistant["content"], "Found the products.");
    assert_eq!(assistant["reasoning_content"], "I need to search for lampu products.");
    assert_eq!(assistant["tool_calls"].as_array().unwrap().len(), 1);
    assert_eq!(assistant["tool_calls"][0]["function"]["name"], "SearchProducts");
    assert_eq!(filter_messages(&messages, "tool").len(), 1);
}

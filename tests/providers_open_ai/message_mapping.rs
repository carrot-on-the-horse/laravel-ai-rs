//! Ported from tests/Feature/Providers/OpenAi/MessageMappingTest.php.
//! Attachment and AG-UI cases are ported with file and AG-UI support.

use std::sync::Arc;

use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::messages::Message;
use laravel_ai_rs::responses::data::{ToolCall, ToolResult};
use laravel_ai_rs::{Agent, Promptable, Tool, agent};
use serde_json::{Map, Value, json};

use crate::common::agents::{AssistantAgent, ToolUsingAgent};
use crate::common::openai::{self, body, fake_response, fake_tool_call_response};

fn input(request: &Request) -> Vec<Value> {
    body(request)["input"].as_array().cloned().unwrap_or_default()
}

fn args(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}

fn fixed_tool() -> Arc<dyn Tool> {
    ToolUsingAgent::fixed().tools().remove(0)
}

#[laravel::test(app = openai::app)]
async fn user_message_maps_to_openai_format(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("Hello"));

    AssistantAgent.prompt("What is Laravel?").provider("openai").await.unwrap();

    http.assert_sent(|request| {
        input(request)
            .iter()
            .find(|m| m["role"] == "user")
            .is_some_and(|m| m["content"][0]["type"] == "input_text" && m["content"][0]["text"] == "What is Laravel?")
    });
}

#[laravel::test(app = openai::app)]
async fn tool_result_follow_up_uses_previous_response_id(_app: Application) {
    let http = client::fake().with(
        "api.openai.com/*",
        client::sequence().push(fake_tool_call_response()).push(fake_response("The number is 72019")),
    );

    ToolUsingAgent::fixed().prompt("Generate a number").provider("openai").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    let follow_up = body(&sent[1]);
    assert_eq!(follow_up["previous_response_id"], "resp_tool_123");

    let outputs: Vec<&Value> = follow_up["input"].as_array().unwrap().iter().filter(|i| i["type"] == "function_call_output").collect();
    assert!(!outputs.is_empty());
    for item in outputs {
        assert_eq!(item["call_id"], "call_123");
        assert!(!item["output"].as_str().unwrap().is_empty());
    }
}

#[laravel::test(app = openai::app)]
async fn empty_tool_arguments_serialize_as_object_string_on_assistant_replay(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("hi"));

    agent()
        .with_instructions("Hi.")
        .with_messages([
            Message::user("list"),
            Message::assistant_with_tool_calls(
                "Listing.",
                vec![ToolCall::new("call_empty", "FixedNumberGenerator", Map::new()).with_result_id("call_empty")],
            ),
            Message::tool_results(vec![ToolResult::new("call_empty", "FixedNumberGenerator", Map::new(), "42").with_result_id("call_empty")]),
            Message::user("thanks"),
        ])
        .with_tools([fixed_tool()])
        .prompt("")
        .provider("openai")
        .await
        .unwrap();

    http.assert_sent(|request| input(request).iter().find(|i| i["type"] == "function_call").is_some_and(|c| c["arguments"] == "{}"));
}

#[laravel::test(app = openai::app)]
async fn non_empty_tool_arguments_preserve_shape_on_assistant_replay(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("hi"));

    agent()
        .with_instructions("Hi.")
        .with_messages([
            Message::user("search"),
            Message::assistant_with_tool_calls(
                "Searching.",
                vec![ToolCall::new("call_args", "FixedNumberGenerator", args(json!({"query": "test"}))).with_result_id("call_args")],
            ),
            Message::tool_results(vec![
                ToolResult::new("call_args", "FixedNumberGenerator", args(json!({"query": "test"})), "42").with_result_id("call_args"),
            ]),
            Message::user("thanks"),
        ])
        .with_tools([fixed_tool()])
        .prompt("")
        .provider("openai")
        .await
        .unwrap();

    http.assert_sent(|request| {
        input(request).iter().find(|i| i["type"] == "function_call").is_some_and(|c| {
            serde_json::from_str::<Value>(c["arguments"].as_str().unwrap_or_default()).ok() == Some(json!({"query": "test"}))
        })
    });
}

#[laravel::test(app = openai::app)]
async fn reasoning_blocks_are_interleaved_with_associated_tool_calls_on_assistant_replay(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("hi"));

    agent()
        .with_instructions("Hi.")
        .with_messages([
            Message::user("search"),
            Message::assistant_with_tool_calls(
                "Searching.",
                vec![
                    ToolCall::new("fc_1", "FixedNumberGenerator", args(json!({"q": "foo"}))).with_result_id("call_1").with_reasoning("rs_1", json!([])),
                    ToolCall::new("fc_2", "FixedNumberGenerator", args(json!({"q": "bar"}))).with_result_id("call_2").with_reasoning("rs_2", json!([])),
                    ToolCall::new("fc_3", "FixedNumberGenerator", args(json!({"q": "baz"}))).with_result_id("call_3"),
                ],
            ),
            Message::tool_results(vec![ToolResult::new("fc_1", "FixedNumberGenerator", args(json!({"q": "foo"})), "42").with_result_id("call_1")]),
            Message::user("thanks"),
        ])
        .with_tools([fixed_tool()])
        .prompt("")
        .provider("openai")
        .await
        .unwrap();

    http.assert_sent(|request| {
        let input = input(request);
        let position = |f: &dyn Fn(&Value) -> bool| input.iter().position(f);
        let rs1 = position(&|i| i["type"] == "reasoning" && i["id"] == "rs_1");
        let call1 = position(&|i| i["id"] == "fc_1");
        let rs2 = position(&|i| i["type"] == "reasoning" && i["id"] == "rs_2");
        let call2 = position(&|i| i["id"] == "fc_2");
        let call3 = input.iter().find(|i| i["call_id"] == "call_3");

        matches!((rs1, call1), (Some(r), Some(c)) if r + 1 == c)
            && matches!((rs2, call2), (Some(r), Some(c)) if r + 1 == c)
            // A call with no reasoning of its own goes out without its item id, which the API only accepts beside a reasoning item...
            && call3.is_some_and(|c| c.get("id").is_none())
    });
}

#[laravel::test(app = openai::app)]
async fn a_tool_call_another_provider_made_replays_without_an_item_id_openai_would_reject(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("hi"));

    agent()
        .with_instructions("Hi.")
        .with_messages([
            Message::user("number"),
            Message::assistant_with_tool_calls("", vec![ToolCall::new("toolu_01ABC", "FixedNumberGenerator", Map::new()).with_result_id("toolu_01ABC")]),
            Message::tool_results(vec![ToolResult::new("toolu_01ABC", "FixedNumberGenerator", Map::new(), "72019").with_result_id("toolu_01ABC")]),
            Message::user("again"),
        ])
        .with_tools([fixed_tool()])
        .prompt("")
        .provider("openai")
        .await
        .unwrap();

    http.assert_sent(|request| {
        input(request)
            .iter()
            .find(|i| i["type"] == "function_call")
            .is_some_and(|c| c.get("id").is_none() && c["call_id"] == "toolu_01ABC")
    });
}

#[laravel::test(app = openai::app)]
async fn system_instructions_are_in_input_array_as_system_role(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("Hello"));

    AssistantAgent.prompt("Hi").provider("openai").await.unwrap();

    http.assert_sent(|request| {
        input(request)
            .iter()
            .find(|m| m["role"] == "system")
            .is_some_and(|m| m["content"].as_str().unwrap_or_default().contains("helpful assistant"))
    });
}

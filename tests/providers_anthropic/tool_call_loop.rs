//! Ported from tests/Feature/Providers/Anthropic/ToolCallLoopTest.php.

use std::sync::Arc;

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Agent, Promptable, Tool};
use serde_json::{Map, Value, json};

use crate::common::agents::ToolUsingAgent;
use crate::common::anthropic::{self, body, text_response, unique_tool_call_response};
use crate::common::tools::FixedNumberGenerator;

fn message(content: Value, stop_reason: &str, container: Option<&str>) -> FakeResponse {
    let mut data = json!({
        "id": "msg_tool_123",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": content,
        "stop_reason": stop_reason,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    });
    if let Some(id) = container {
        data["container"] = json!({"id": id, "expires_at": "2026-11-08T11:00:00Z"});
    }
    client::response().json(data)
}

fn fixed_tool_use() -> Value {
    json!({"type": "tool_use", "id": "toolu_123", "name": "FixedNumberGenerator", "input": {}})
}

#[laravel::test(app = anthropic::app)]
async fn tool_calls_trigger_follow_up_request(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence().push(unique_tool_call_response()).push(text_response("The number is 72019")),
    );

    ToolUsingAgent::fixed().prompt("Generate a random number").provider("anthropic").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    let messages = body(&sent[1])["messages"].as_array().cloned().unwrap_or_default();
    let blocks = |role: &str| -> Vec<Value> {
        messages.iter().filter(|m| m["role"] == role).flat_map(|m| m["content"].as_array().cloned().unwrap_or_default()).collect()
    };
    assert!(blocks("assistant").iter().any(|b| b["type"] == "tool_use"), "Follow-up request should include assistant message with tool_use block");
    assert!(blocks("user").iter().any(|b| b["type"] == "tool_result"), "Follow-up request should include user message with tool_result block");
}

#[laravel::test(app = anthropic::app)]
async fn tool_calls_run_when_the_message_ends_with_end_turn(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(message(json!([{"type": "text", "text": "Let me generate a number."}, fixed_tool_use()]), "end_turn", None))
            .push(text_response("The number is 72019")),
    );

    let response = ToolUsingAgent::fixed().prompt("Generate a random number").provider("anthropic").await.unwrap();

    assert_eq!(http.sent().len(), 2);
    assert_eq!(response.text, "The number is 72019");
}

#[laravel::test(app = anthropic::app)]
async fn the_code_execution_container_is_reused_by_the_follow_up_request(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(message(json!([fixed_tool_use()]), "tool_use", Some("container_123")))
            .push(text_response("The number is 72019")),
    );

    ToolUsingAgent::fixed().prompt("Generate a random number").provider("anthropic").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    assert!(body(&sent[0]).get("container").is_none());
    assert_eq!(body(&sent[1])["container"], "container_123");
}

#[laravel::test(app = anthropic::app)]
async fn the_code_execution_container_is_reused_when_a_paused_turn_resumes(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(message(
                json!([{"type": "server_tool_use", "id": "srvtoolu_1", "name": "bash_code_execution", "input": {"command": "ls"}}]),
                "pause_turn",
                Some("container_123"),
            ))
            .push(text_response("Done")),
    );

    ToolUsingAgent::fixed().prompt("Ask").provider("anthropic").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    assert_eq!(body(&sent[1])["container"], "container_123");
}

struct ContainerAgent(Value);

impl Agent for ContainerAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(FixedNumberGenerator::default())]
    }

    fn provider_options(&self, _provider: &str) -> Option<Map<String, Value>> {
        let mut options = Map::new();
        options.insert("container".into(), self.0.clone());
        Some(options)
    }
}

#[laravel::test(app = anthropic::app)]
async fn a_container_set_with_provider_options_carries_over_to_the_follow_up_request(app: Application) {
    let skills = json!({"skills": [{"type": "anthropic", "skill_id": "xlsx", "version": "latest"}]});
    let cases = [
        (skills.clone(), json!({"skills": [{"type": "anthropic", "skill_id": "xlsx", "version": "latest"}], "id": "container_123"})),
        (json!("container_user"), json!("container_user")),
    ];
    for (container, follow_up) in cases {
        app.scope(async || {
            let http = client::fake().with(
                "api.anthropic.com/*",
                client::sequence()
                    .push(message(json!([fixed_tool_use()]), "tool_use", Some("container_123")))
                    .push(text_response("The number is 72019")),
            );

            ContainerAgent(container.clone()).prompt("Generate a random number").provider("anthropic").await.unwrap();

            let sent = http.sent();
            assert_eq!(sent.len(), 2);
            assert_eq!(body(&sent[0])["container"], container);
            assert_eq!(body(&sent[1])["container"], follow_up);
        })
        .await;
    }
}

#[laravel::test(app = anthropic::app)]
async fn tool_calls_do_not_run_when_the_message_ends_with_max_tokens(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        message(json!([{"type": "text", "text": "Let me generate a number."}, fixed_tool_use()]), "max_tokens", None),
    );

    ToolUsingAgent::fixed().prompt("Generate a random number").provider("anthropic").await.unwrap();

    assert_eq!(http.sent().len(), 1);
}

#[laravel::test(app = anthropic::app)]
async fn server_tool_use_input_is_serialized_as_object_on_follow_up_replay(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(message(
                json!([{"type": "server_tool_use", "id": "srvtoolu_123", "name": "advisor", "input": {}}, fixed_tool_use()]),
                "tool_use",
                None,
            ))
            .push(text_response("done")),
    );

    ToolUsingAgent::fixed().prompt("Generate a random number").provider("anthropic").await.unwrap();

    let follow_up = String::from_utf8(http.sent()[1].body().to_vec()).unwrap();
    assert!(follow_up.contains(r#""type":"server_tool_use""#));
    assert!(!follow_up.contains(r#""input":[]"#));
}

#[laravel::test(app = anthropic::app)]
async fn pause_turn_resumes_when_last_block_is_text_following_a_web_search_tool_result(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(message(
                json!([
                    {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {"query": "q"}},
                    {"type": "web_search_tool_result", "tool_use_id": "srvtoolu_1", "content": []},
                    {"type": "text", "text": "Paused mid-summary."},
                ]),
                "pause_turn",
                None,
            ))
            .push(text_response("Done")),
    );

    ToolUsingAgent::fixed().prompt("Ask").provider("anthropic").await.unwrap();

    assert_eq!(http.sent().len(), 2);
}

#[laravel::test(app = anthropic::app)]
async fn full_compose_pause_turn_server_tool_use_replay_with_input_cast_and_block_order_preserved(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(message(
                json!([
                    {"type": "server_tool_use", "id": "srvtoolu_1", "name": "advisor", "input": {}},
                    {"type": "advisor_tool_result", "tool_use_id": "srvtoolu_1", "content": {"type": "advisor_result", "text": "Plan."}},
                    {"type": "text", "text": "Consulting again."},
                    {"type": "server_tool_use", "id": "srvtoolu_2", "name": "advisor", "input": {}},
                ]),
                "pause_turn",
                None,
            ))
            .push(text_response("Done")),
    );

    ToolUsingAgent::fixed().prompt("Compose test").provider("anthropic").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    let payload = body(&sent[1]);
    let assistant = payload["messages"].as_array().unwrap().iter().find(|m| m["role"] == "assistant").unwrap().clone();
    let content = assistant["content"].as_array().unwrap();
    let types: Vec<&str> = content.iter().map(|b| b["type"].as_str().unwrap()).collect();
    assert_eq!(types, ["server_tool_use", "advisor_tool_result", "text", "server_tool_use"]);
    let server_blocks: Vec<&Value> = content.iter().filter(|b| b["type"] == "server_tool_use").collect();
    assert_eq!(server_blocks.len(), 2);
    assert!(server_blocks.iter().all(|b| b["input"].is_object()));
}

#[laravel::test(app = anthropic::app)]
async fn max_steps_limits_tool_call_depth(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(unique_tool_call_response())
            .push(unique_tool_call_response())
            .push(unique_tool_call_response())
            .push(text_response("Done")),
    );

    ToolUsingAgent::fixed().prompt("Generate numbers").provider("anthropic").await.unwrap();

    assert!(http.sent().len() <= 3);
}

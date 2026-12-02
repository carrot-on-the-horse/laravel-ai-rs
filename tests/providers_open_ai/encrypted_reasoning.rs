//! Ported from tests/Feature/Providers/OpenAi/EncryptedReasoningTest.php.

use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::messages::Message;
use laravel_ai_rs::Promptable;
use serde_json::{Value, json};

use crate::common::agents::{MultiStepToolAgent, OpenAiAgent, ProviderOptionsWithToolsAgent, ToolUsingAgent};
use crate::common::openai::{self, body, fake_response};

/// Every test here runs with `store` disabled (the file's `beforeEach`).
fn stateless_app() -> Application {
    store_app(false.into())
}

fn store_app(store: Value) -> Application {
    openai::app_with(move |settings| {
        settings.insert("store".into(), store);
    })
}

fn input(request: &Request) -> Vec<Value> {
    body(request)["input"].as_array().cloned().unwrap_or_default()
}

fn includes_encrypted_reasoning(body: &Value) -> bool {
    body["include"].as_array().is_some_and(|i| i.contains(&json!("reasoning.encrypted_content")))
}

/// `fakeOpenAiToolCallResponseWithEncryptedReasoning()`.
fn tool_call_with_encrypted_reasoning(reasoning_id: &str, encrypted: &str, function_call_id: &str, call_id: &str) -> FakeResponse {
    client::response().json(json!({
        "id": "resp_tool_1",
        "status": "completed",
        "model": "gpt-5.4",
        "output": [
            {"type": "reasoning", "id": reasoning_id, "summary": [], "encrypted_content": encrypted},
            {"type": "function_call", "id": function_call_id, "call_id": call_id, "name": "FixedNumberGenerator", "arguments": "{}", "status": "completed"},
        ],
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }))
}

fn tool_turn_with(output: Value) -> FakeResponse {
    client::response().json(json!({
        "id": "resp_tool_1",
        "status": "completed",
        "model": "gpt-5.4",
        "output": output,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }))
}

fn assistant_replay_blocks(messages: &[Message], last: bool) -> Vec<Value> {
    let mut assistants = messages.iter().filter_map(|m| match m {
        Message::Assistant(a) => Some(a.replay_blocks.clone()),
        _ => None,
    });
    (if last { assistants.next_back() } else { assistants.next() }).unwrap_or_default()
}

#[laravel::test(app = stateless_app)]
async fn initial_request_includes_store_false_and_reasoning_encrypted_content_in_include(_app: Application) {
    let http = client::fake().with("api.openai.com/*", fake_response("Hello"));

    OpenAiAgent.prompt("Hello").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["store"] == false && includes_encrypted_reasoning(&body)
    });
}

#[laravel::test(app = stateless_app)]
async fn tool_follow_up_omits_previous_response_id_and_echoes_encrypted_reasoning_back_inline(_app: Application) {
    let http = client::fake().with(
        "api.openai.com/*",
        client::sequence()
            .push(tool_call_with_encrypted_reasoning("rs_1", "enc-blob-1", "fc_1", "call_1"))
            .push(fake_response("The number is 72019")),
    );

    ToolUsingAgent::fixed().prompt("Generate a number").provider("openai").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    let follow_up = body(&sent[1]);
    assert!(follow_up.get("previous_response_id").is_none());
    assert_eq!(follow_up["store"], false);
    assert!(includes_encrypted_reasoning(&follow_up));

    let input = input(&sent[1]);
    assert!(
        input.iter().any(|i| i["role"] == "user"
            && i["content"].as_array().is_some_and(|c| c.iter().any(|c| c["text"] == "Generate a number"))),
        "original user message resent inline"
    );
    assert!(
        input.iter().any(|i| i["type"] == "reasoning" && i["id"] == "rs_1" && i["encrypted_content"] == "enc-blob-1"),
        "reasoning block with encrypted_content round-tripped"
    );
    assert!(input.iter().any(|i| i["type"] == "function_call" && i["call_id"] == "call_1"), "assistant function call resent");
    assert!(input.iter().any(|i| i["type"] == "function_call_output" && i["call_id"] == "call_1"), "tool result included");
}

#[laravel::test(app = stateless_app)]
async fn multi_step_tool_loop_accumulates_encrypted_reasoning_across_steps(_app: Application) {
    let http = client::fake().with(
        "api.openai.com/*",
        client::sequence()
            .push(tool_call_with_encrypted_reasoning("rs_1", "enc-blob-1", "fc_1", "call_1"))
            .push(tool_call_with_encrypted_reasoning("rs_2", "enc-blob-2", "fc_2", "call_2"))
            .push(fake_response("Done")),
    );

    MultiStepToolAgent.prompt("Generate a number").provider("openai").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 3);
    assert!(body(&sent[2]).get("previous_response_id").is_none());

    let input = input(&sent[2]);
    let count = |f: &dyn Fn(&Value) -> bool| input.iter().filter(|i| f(i)).count();
    assert_eq!(count(&|i| i["type"] == "reasoning" && i["encrypted_content"] == "enc-blob-1"), 1);
    assert_eq!(count(&|i| i["type"] == "reasoning" && i["encrypted_content"] == "enc-blob-2"), 1);
    assert_eq!(count(&|i| i["type"] == "function_call_output"), 2);
}

#[laravel::test(app = stateless_app)]
async fn non_reasoning_model_omits_reasoning_encrypted_content_include_even_with_store_false(_app: Application) {
    for model in ["gpt-4.1", "gpt-4o", "gpt-5-chat-latest"] {
        let http = client::fake().with("api.openai.com/*", fake_response("Hello"));

        OpenAiAgent.prompt("Hi").model(model).await.unwrap();

        http.assert_sent(|request| {
            let body = body(request);
            body["store"] == false && !includes_encrypted_reasoning(&body)
        });
    }
}

#[laravel::test]
async fn store_accepts_env_style_string_values() {
    let cases: [(Value, bool); 7] = [
        (false.into(), true),
        ("false".into(), true),
        ("0".into(), true),
        ("no".into(), true),
        (true.into(), false),
        ("true".into(), false),
        ("maybe".into(), false),
    ];

    for (store, should_be_stateless) in cases {
        let app = store_app(store.clone());
        app.scope(async || {
            let http = client::fake().with("api.openai.com/*", fake_response("Hello"));

            OpenAiAgent.prompt("Hi").await.unwrap();

            http.assert_sent(|request| (body(request)["store"] == false) == should_be_stateless);
        })
        .await;
    }
}

#[laravel::test(app = stateless_app)]
async fn default_store_true_preserves_previous_response_id_behaviour(_app: Application) {
    let app = store_app(true.into());
    app.scope(async || {
        let http = client::fake().with(
            "api.openai.com/*",
            client::sequence()
                .push(tool_call_with_encrypted_reasoning("rs_1", "enc-blob-1", "fc_1", "call_1"))
                .push(fake_response("Done")),
        );

        ToolUsingAgent::fixed().prompt("Generate a number").provider("openai").await.unwrap();

        let sent = http.sent();
        let follow_up = body(&sent[1]);
        assert_eq!(follow_up["previous_response_id"], "resp_tool_1");
        assert!(follow_up.get("store").is_none());
        assert!(includes_encrypted_reasoning(&follow_up));

        let input = input(&sent[1]);
        assert_eq!(input.len(), 1);
        assert_eq!(input[0]["type"], "function_call_output");
        assert_eq!(input[0]["call_id"], "call_1");
        assert!(!input.iter().any(|i| i["role"] == "user"));
        assert!(!input.iter().any(|i| i["type"] == "reasoning"));
    })
    .await;
}

#[laravel::test(app = stateless_app)]
async fn stateless_replay_preserves_the_original_order_of_reasoning_hosted_tool_and_function_call_items(_app: Application) {
    let http = client::fake().with(
        "api.openai.com/*",
        client::sequence()
            .push(tool_turn_with(json!([
                {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc-blob-1"},
                {"type": "web_search_call", "id": "ws_1", "status": "completed"},
                {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "FixedNumberGenerator", "arguments": "{}", "status": "completed"},
            ])))
            .push(fake_response("Done")),
    );

    ToolUsingAgent::fixed().prompt("Generate a number").provider("openai").await.unwrap();

    let input = input(&http.sent()[1]);
    let position = |kind: &str| input.iter().position(|i| i["type"] == kind).unwrap_or_else(|| panic!("no {kind} item"));
    let (reasoning, hosted, function) = (position("reasoning"), position("web_search_call"), position("function_call"));

    assert!(reasoning < hosted && hosted < function);
    assert_eq!(input[reasoning]["encrypted_content"], "enc-blob-1");
    assert!(input.iter().any(|i| i["type"] == "function_call_output" && i["call_id"] == "call_1"));
}

#[laravel::test(app = stateless_app)]
async fn stateless_store_false_responses_capture_replay_blocks(_app: Application) {
    let _http = client::fake().with("api.openai.com/*", fake_response("Hi"));

    let response = OpenAiAgent.prompt("Hello").provider("openai").await.unwrap();

    assert!(!assistant_replay_blocks(&response.messages, true).is_empty());
}

#[laravel::test(app = stateless_app)]
async fn default_store_true_still_retains_replay_blocks_with_encrypted_reasoning(_app: Application) {
    let app = store_app(true.into());
    app.scope(async || {
        let _http = client::fake().with(
            "api.openai.com/*",
            client::sequence()
                .push(tool_call_with_encrypted_reasoning("rs_1", "enc-blob-1", "fc_1", "call_1"))
                .push(fake_response("Done")),
        );

        let response = ToolUsingAgent::fixed().prompt("Generate a number").provider("openai").await.unwrap();

        let blocks = assistant_replay_blocks(&response.messages, false);
        let reasoning = blocks.iter().find(|b| b["type"] == "reasoning").expect("a reasoning block");
        assert_eq!(reasoning["id"], "rs_1");
        assert_eq!(reasoning["encrypted_content"], "enc-blob-1");
        assert_eq!(blocks.iter().find(|b| b["type"] == "function_call").unwrap()["call_id"], "call_1");
    })
    .await;
}

#[laravel::test(app = stateless_app)]
async fn stateless_tool_follow_up_drops_file_search_calls_but_keeps_the_surrounding_reasoning(_app: Application) {
    let http = client::fake().with(
        "api.openai.com/*",
        client::sequence()
            .push(tool_turn_with(json!([
                {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc-blob-1"},
                {"type": "file_search_call", "id": "fs_1", "status": "completed", "queries": ["numbers"], "results": null},
                {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "FixedNumberGenerator", "arguments": "{}", "status": "completed"},
            ])))
            .push(fake_response("Done")),
    );

    let response = ToolUsingAgent::fixed().prompt("Generate a number").provider("openai").await.unwrap();

    let input = input(&http.sent()[1]);
    let types: Vec<&str> = input.iter().filter_map(|i| i["type"].as_str()).collect();
    assert_eq!(types, ["reasoning", "function_call", "function_call_output"]);
    let reasoning = input.iter().find(|i| i["type"] == "reasoning").unwrap();
    assert_eq!(reasoning["id"], "rs_1");
    assert_eq!(reasoning["encrypted_content"], "enc-blob-1");

    let blocks = assistant_replay_blocks(&response.messages, false);
    assert_eq!(blocks.iter().find(|b| b["type"] == "file_search_call").unwrap()["id"], "fs_1");
}

#[laravel::test(app = stateless_app)]
async fn streaming_tool_follow_up_echoes_encrypted_reasoning_back_inline(_app: Application) {
    let http = client::fake().with(
        "api.openai.com/*",
        client::sequence()
            .push(openai::sse_response(&[
                openai::response_created(),
                json!({"type": "response.output_item.done", "item": {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc-blob-1"}}),
                openai::output_item_added("fc_1", "call_1", "FixedNumberGenerator"),
                openai::function_call_arguments_delta("fc_1", "{}"),
                openai::function_call_arguments_done("fc_1", "{}"),
                openai::response_completed(10, 5, 0, 0, 0, Some(json!([
                    {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc-blob-1"},
                    {"type": "function_call", "status": "completed", "id": "fc_1", "call_id": "call_1", "name": "FixedNumberGenerator", "arguments": "{}"},
                ]))),
            ]))
            .push(openai::sse_response(&[
                json!({"type": "response.created", "response": {"id": "resp_2", "model": "gpt-5.4", "status": "in_progress", "output": []}}),
                openai::output_text_delta("Done"),
                openai::output_text_done("Done"),
                openai::response_completed(20, 10, 0, 0, 0, None),
            ])),
    );

    let mut response = ProviderOptionsWithToolsAgent.stream("Generate a number").provider("openai").await.unwrap();
    response.collect_events().await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);

    let follow_up = body(&sent[1]);
    assert!(follow_up.get("previous_response_id").is_none());
    assert_eq!(follow_up["store"], false);
    assert!(includes_encrypted_reasoning(&follow_up));

    let input = input(&sent[1]);
    assert!(
        input.iter().any(|i| i["type"] == "reasoning" && i["id"] == "rs_1" && i["encrypted_content"] == "enc-blob-1"),
        "streamed reasoning block with encrypted_content round-tripped"
    );
    assert!(input.iter().any(|i| i["type"] == "function_call" && i["call_id"] == "call_1"), "streamed function call resent");
    assert!(input.iter().any(|i| i["type"] == "function_call_output" && i["call_id"] == "call_1"), "streamed tool result included");
}

//! Ported from tests/Feature/Providers/Gemini/ToolCallLoopTest.php.

use std::sync::Arc;

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::json_schema::{JsonSchema, Type};
use laravel_ai_rs::{Agent, Error, Promptable, Tool, agent};
use serde_json::{Map, Value, json};

use crate::common::agents::{MultiStepToolAgent, StoredToolAgent, ToolUsingAgent};
use crate::common::gemini::{
    self, body, completed, function_call_step, structured_response, text_response, tool_call_response, unique_tool_call_response,
};
use crate::common::tools::{FixedNumberGenerator, NamedTool};

const HOST: &str = "generativelanguage.googleapis.com/*";

/// `geminiFollowUpSteps()`: the follow-up request's input steps of one type.
fn follow_up_steps(sent: &[client::Request], ty: &str) -> Vec<Value> {
    body(&sent[1])["input"].as_array().unwrap().iter().filter(|s| s["type"] == ty).cloned().collect()
}

fn interaction(steps: Value) -> FakeResponse {
    client::response().json(completed(steps))
}

fn interaction_with_id(steps: Value, id: &str) -> FakeResponse {
    let mut data = completed(steps);
    data["id"] = id.into();
    client::response().json(data)
}

async fn prompt_fixed(prompt: &str) -> Result<laravel_ai_rs::responses::AgentResponse, Error> {
    ToolUsingAgent::fixed().prompt(prompt).provider("gemini").await
}

#[laravel::test(app = gemini::app)]
async fn tool_calls_trigger_follow_up_request(_app: Application) {
    let http = client::fake()
        .with(HOST, client::sequence().push(unique_tool_call_response()).push(text_response("The number is 72019")));

    prompt_fixed("Generate a random number").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    assert_eq!(follow_up_steps(&sent, "function_call").len(), 1);
    assert_eq!(follow_up_steps(&sent, "function_result").len(), 1);
}

#[laravel::test(app = gemini::app)]
async fn max_steps_limits_tool_call_depth(_app: Application) {
    let mut sequence = client::sequence();
    for _ in 0..5 {
        sequence = sequence.push(unique_tool_call_response());
    }
    let http = client::fake().with(HOST, sequence.push(text_response("Done")));

    let _ = prompt_fixed("Generate numbers").await;

    assert!(http.sent().len() <= 3);
}

#[laravel::test(app = gemini::app)]
async fn multi_step_tool_loop_returns_accumulated_response_shape(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::sequence().push(unique_tool_call_response()).push(unique_tool_call_response()).push(text_response("Done")),
    );

    let response = MultiStepToolAgent.prompt("Generate numbers").provider("gemini").await.unwrap();

    assert_eq!(response.to_string(), "Done");
    assert_eq!(response.messages.len(), 5);
    assert_eq!(response.steps.len(), 3);
    assert_eq!(response.tool_calls.len(), 2);
    assert_eq!(response.tool_results.len(), 2);
    assert_eq!(response.usage.input_tokens, 30);
    assert_eq!(response.usage.output_tokens, 15);
}

#[laravel::test(app = gemini::app)]
async fn unregistered_tool_call_throws(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::sequence().push(tool_call_response("NonExistentTool", Some("call_missing"))).push(text_response("Done")),
    );

    let error = prompt_fixed("Generate").await.unwrap_err();

    assert!(matches!(error, Error::NoSuchTool(_)), "{error:?}");
}

#[laravel::test(app = gemini::app)]
async fn function_result_carries_the_originating_call_id(_app: Application) {
    let http = client::fake().with(
        HOST,
        client::sequence().push(tool_call_response("FixedNumberGenerator", Some("call_abc123"))).push(text_response("The number is 72019")),
    );

    prompt_fixed("Generate").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    let result = follow_up_steps(&sent, "function_result").into_iter().next().expect("a function_result step");
    assert_eq!(result["name"], "FixedNumberGenerator");
    assert_eq!(result["call_id"], "call_abc123");
    assert_eq!(result["result"][0]["type"], "text");
}

#[laravel::test(app = gemini::app)]
async fn parallel_function_calls_preserve_unique_ids(_app: Application) {
    let http = client::fake().with(
        HOST,
        client::sequence()
            .push(interaction(json!([
                function_call_step("FixedNumberGenerator", json!([]), "call_1"),
                function_call_step("FixedNumberGenerator", json!([]), "call_2"),
            ])))
            .push(text_response("Done")),
    );

    prompt_fixed("Generate two").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    let ids: Vec<Value> = follow_up_steps(&sent, "function_result").iter().map(|s| s["call_id"].clone()).collect();
    assert_eq!(ids.len(), 2);
    assert!(ids.contains(&json!("call_1")));
    assert!(ids.contains(&json!("call_2")));
}

#[laravel::test(app = gemini::app)]
async fn tool_declaring_a_name_method_routes_the_function_call_back_to_itself(_app: Application) {
    let http = client::fake()
        .with(HOST, client::sequence().push(tool_call_response("aliased_tool", Some("call_named_1"))).push(text_response("done")));

    agent()
        .with_tools([Arc::new(NamedTool::new("aliased_tool")) as Arc<dyn Tool>])
        .prompt("Search")
        .provider("gemini")
        .await
        .unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    let result = follow_up_steps(&sent, "function_result").into_iter().next().expect("a function_result for the declared tool name");
    assert_eq!(result["name"], "aliased_tool");
}

#[laravel::test(app = gemini::app)]
async fn thought_steps_are_replayed_verbatim_across_the_tool_call_continuation(_app: Application) {
    let thought = json!({
        "type": "thought",
        "summary": [{"type": "text", "text": "Let me generate that..."}],
        "signature": "sig_abc_123",
    });
    let http = client::fake().with(
        HOST,
        client::sequence()
            .push(interaction(json!([thought, function_call_step("FixedNumberGenerator", json!([]), "call_1")])))
            .push(text_response("The number is 72019")),
    );

    prompt_fixed("Generate").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 2);
    // Gemini rejects tool-call history whose thought steps were altered, so they must survive the round trip byte for byte...
    assert_eq!(follow_up_steps(&sent, "thought"), [thought]);
}

#[laravel::test(app = gemini::app)]
async fn the_user_input_echoed_by_gemini_is_not_replayed_twice(_app: Application) {
    let http = client::fake().with(
        HOST,
        client::sequence()
            .push(interaction(json!([
                {"type": "user_input", "content": [{"type": "text", "text": "Generate"}]},
                function_call_step("FixedNumberGenerator", json!([]), "call_1"),
            ])))
            .push(text_response("Done")),
    );

    prompt_fixed("Generate").await.unwrap();

    assert_eq!(follow_up_steps(&http.sent(), "user_input").len(), 1);
}

#[laravel::test(app = gemini::app)]
async fn a_stored_interaction_is_continued_with_previous_interaction_id(_app: Application) {
    let http = client::fake()
        .with(HOST, client::sequence().push(unique_tool_call_response()).push(text_response("The number is 72019")));

    StoredToolAgent::default().prompt("Generate a random number").provider("gemini").await.unwrap();

    let sent = http.sent();
    let follow_up = body(&sent[1]);
    assert!(body(&sent[0]).get("previous_interaction_id").is_none());
    assert_eq!(follow_up["previous_interaction_id"], "int_123");
    assert_eq!(follow_up["input"].as_array().unwrap().len(), 1);
    assert_eq!(follow_up["input"][0]["type"], "function_result");
    assert_eq!(follow_up["input"][0]["name"], "FixedNumberGenerator");
    assert!(!follow_up["system_instruction"].is_null());
    assert!(!follow_up["tools"].as_array().unwrap().is_empty());
}

#[laravel::test(app = gemini::app)]
async fn each_step_of_a_stored_tool_loop_continues_from_the_interaction_before_it(_app: Application) {
    let http = client::fake().with(
        HOST,
        client::sequence()
            .push(interaction_with_id(json!([function_call_step("FixedNumberGenerator", json!([]), "call_1")]), "int_1"))
            .push(interaction_with_id(json!([function_call_step("FixedNumberGenerator", json!([]), "call_2")]), "int_2"))
            .push(text_response("Done")),
    );

    StoredToolAgent::default().prompt("Generate numbers").provider("gemini").await.unwrap();

    let sent = http.sent();
    assert_eq!(sent.len(), 3);
    assert_eq!(body(&sent[1])["previous_interaction_id"], "int_1");
    assert_eq!(body(&sent[1])["input"][0]["call_id"], "call_1");
    assert_eq!(body(&sent[2])["previous_interaction_id"], "int_2");
    assert_eq!(body(&sent[2])["input"][0]["call_id"], "call_2");
}

#[laravel::test(app = gemini::app)]
async fn a_stored_interaction_continues_from_the_caller_s_own_previous_interaction_only_on_the_first_step(_app: Application) {
    let http = client::fake().with(HOST, client::sequence().push(unique_tool_call_response()).push(text_response("Done")));

    let mut options = Map::new();
    options.insert("previous_interaction_id".into(), "int_earlier".into());
    StoredToolAgent { options }.prompt("Generate a random number").provider("gemini").await.unwrap();

    let sent = http.sent();
    assert_eq!(body(&sent[0])["previous_interaction_id"], "int_earlier");
    assert_eq!(body(&sent[1])["previous_interaction_id"], "int_123");
}

struct StoredStructuredToolAgent;

impl Agent for StoredStructuredToolAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that generates numbers.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(FixedNumberGenerator::default())]
    }

    fn schema(&self) -> Option<Vec<(String, Type)>> {
        Some(vec![("number".into(), JsonSchema::integer().required())])
    }

    fn provider_options(&self, _provider: &str) -> Option<Map<String, Value>> {
        json!({"store": true, "thinking_level": "high"}).as_object().cloned()
    }
}

#[laravel::test(app = gemini::app)]
async fn a_continuation_carries_the_same_schema_and_generation_config_as_the_first_request(_app: Application) {
    let http = client::fake()
        .with(HOST, client::sequence().push(unique_tool_call_response()).push(structured_response(json!({"number": 72019}))));

    StoredStructuredToolAgent.prompt("Generate a random number").provider("gemini").await.unwrap();

    let sent = http.sent();
    let (first, follow_up) = (body(&sent[0]), body(&sent[1]));
    assert_eq!(follow_up["previous_interaction_id"], "int_123");
    assert_eq!(follow_up["response_format"], first["response_format"]);
    assert_eq!(follow_up["response_format"]["mime_type"], "application/json");
    assert_eq!(follow_up["generation_config"], first["generation_config"]);
    assert_eq!(follow_up["generation_config"]["thinking_level"], "high");
}

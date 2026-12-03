//! Ported from tests/Feature/Providers/Xai/RequestMappingTest.php.

use std::sync::Arc;

use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Promptable, ToolChoice, agent};
use serde_json::{Value, json};

use crate::common::agents::{AssistantAgent, AttributeAgent, AttributeToolChoiceAgent, NestedStructuredAgent, StructuredAgent, ToolChoiceAgent};
use crate::common::tools::RandomNumberGenerator;
use crate::helpers::{self, body};

/// `fakeXaiRequestMappingResponse()`.
fn fake_response(text: &str) -> FakeResponse {
    client::response().json(json!({
        "id": "resp_123",
        "object": "response",
        "status": "completed",
        "model": helpers::MODEL,
        "output": [{"type": "message", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": text}]}],
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }))
}

fn input(request: &Request) -> Vec<Value> {
    body(request)["input"].as_array().cloned().unwrap_or_default()
}

#[laravel::test(app = helpers::app)]
async fn request_includes_model_and_input(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    agent().prompt("Hi there").provider("xai").model(helpers::MODEL).await.unwrap();

    http.assert_sent(|request| {
        body(request)["model"] == helpers::MODEL
            && input(request).iter().any(|m| {
                m["role"] == "user" && m["content"].as_array().is_some_and(|c| c.iter().any(|c| c["type"] == "input_text" && c["text"] == "Hi there"))
            })
    });
}

#[laravel::test(app = helpers::app)]
async fn system_instructions_are_sent_as_system_message(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    AssistantAgent.prompt("Hello").provider("xai").await.unwrap();

    http.assert_sent(|request| {
        input(request).iter().find(|m| m["role"] == "system").is_some_and(|m| m["content"].as_str().unwrap_or_default().contains("helpful assistant"))
    });
}

#[laravel::test(app = helpers::app)]
async fn temperature_and_max_tokens_are_included_when_set_via_attributes(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    AttributeAgent.prompt("Hello").provider("xai").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["temperature"] == 0.7 && body["max_output_tokens"] == 4096
    });
}

#[laravel::test(app = helpers::app)]
async fn temperature_and_max_tokens_are_excluded_when_not_set(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    agent().prompt("Hello").provider("xai").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body.get("temperature").is_none() && body.get("max_output_tokens").is_none()
    });
}

#[laravel::test(app = helpers::app)]
async fn tools_include_tool_choice_auto(_app: Application) {
    let http = client::fake().with("*", fake_response("42"));

    agent().with_tools([Arc::new(RandomNumberGenerator::default()) as _]).prompt("Give me a number").provider("xai").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["tool_choice"] == "auto" && body["tools"].as_array().is_some_and(|tools| !tools.is_empty())
    });
}

#[laravel::test(app = helpers::app)]
async fn request_without_tools_excludes_tool_fields(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    agent().prompt("Hello").provider("xai").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body.get("tools").is_none() && body.get("tool_choice").is_none()
    });
}

#[laravel::test(app = helpers::app)]
async fn required_tool_choice_forces_the_model_to_call_a_tool(_app: Application) {
    let http = client::fake().with("*", fake_response("42"));

    ToolChoiceAgent::new(ToolChoice::required()).prompt("Give me a number").provider("xai").await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == "required");
}

#[laravel::test(app = helpers::app)]
async fn required_tool_choice_can_be_set_via_attribute(_app: Application) {
    let http = client::fake().with("*", fake_response("42"));

    AttributeToolChoiceAgent.prompt("Give me a number").provider("xai").await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == "required");
}

#[laravel::test(app = helpers::app)]
async fn named_tool_choice_forces_a_specific_function(_app: Application) {
    let http = client::fake().with("*", fake_response("42"));

    ToolChoiceAgent::new(ToolChoice::tool("custom_named_tool")).prompt("Give me a number").provider("xai").await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == json!({"type": "function", "name": "custom_named_tool"}));
}

#[laravel::test(app = helpers::app)]
async fn none_tool_choice_prevents_tool_calls(_app: Application) {
    let http = client::fake().with("*", fake_response("Sure"));

    ToolChoiceAgent::new(ToolChoice::none()).prompt("Just talk").provider("xai").await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == "none");
}

#[laravel::test(app = helpers::app)]
async fn structured_output_includes_json_schema_text_format(_app: Application) {
    let http = client::fake().with("*", fake_response(r#"{"symbol": "Au"}"#));

    StructuredAgent.prompt("What is the symbol for Gold?").provider("xai").await.unwrap();

    http.assert_sent(|request| {
        let format = &body(request)["text"]["format"];
        format["type"] == "json_schema" && format.get("name").is_some() && format.get("schema").is_some() && format["strict"] == true
    });
}

#[laravel::test(app = helpers::app)]
async fn structured_output_without_strict_attribute_sends_strict_false_in_text_format(_app: Application) {
    let http = client::fake().with("*", fake_response(r#"{"elements": []}"#));

    NestedStructuredAgent.prompt("List elements.").provider("xai").await.unwrap();

    http.assert_sent(|request| {
        let format = &body(request)["text"]["format"];
        format["type"] == "json_schema" && format["strict"] == false
    });
}

#[laravel::test(app = helpers::app)]
async fn request_without_schema_excludes_text_format(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    agent().prompt("Hello").provider("xai").await.unwrap();

    http.assert_sent(|request| body(request).get("text").is_none());
}

#[laravel::test(app = helpers::app)]
async fn streaming_request_includes_stream_flag(_app: Application) {
    let sse = concat!(
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_123\",\"model\":\"grok-4-1-fast-reasoning\"}}\n\n",
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hi\"}\n\n",
        "data: {\"type\":\"response.output_text.done\"}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_123\",\"usage\":{\"input_tokens\":1,\"output_tokens\":1}}}\n\n",
    );
    let http = client::fake().with("*", client::response().body(sse));

    let mut stream = agent().stream("Hello").provider("xai").await.unwrap();
    stream.collect_events().await.unwrap();

    http.assert_sent(|request| body(request)["stream"] == true);
}

#[laravel::test(app = helpers::app)]
async fn request_sends_bearer_token_authorization(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    agent().prompt("Hello").provider("xai").await.unwrap();

    http.assert_sent(|request| request.header("Authorization") == Some("Bearer test-key"));
}

#[laravel::test(app = helpers::app)]
async fn response_text_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", fake_response("Laravel is great"));

    let response = agent().prompt("Tell me about Laravel").provider("xai").await.unwrap();

    assert_eq!(response.text, "Laravel is great");
    assert_eq!(response.meta.provider.as_deref(), Some("xai"));
}

#[laravel::test(app = helpers::app)]
async fn response_usage_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "id": "resp_123",
            "object": "response",
            "status": "completed",
            "model": helpers::MODEL,
            "output": [{"type": "message", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": "Hello"}]}],
            "usage": {
                "input_tokens": 10,
                "output_tokens": 5,
                "input_tokens_details": {"cached_tokens": 2},
                "output_tokens_details": {"reasoning_tokens": 3},
            },
        })),
    );

    let response = agent().prompt("Hello").provider("xai").await.unwrap();

    assert_eq!(response.usage.input_tokens, 10);
    assert_eq!(response.usage.output_tokens, 8);
    assert_eq!(response.usage.cache_read_input_tokens, Some(2));
    assert_eq!(response.usage.reasoning_tokens, Some(3));
}

#[laravel::test(app = helpers::app)]
async fn structured_response_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", fake_response(r#"{"symbol": "Au"}"#));

    let response = StructuredAgent.prompt("What is the symbol for Gold?").provider("xai").await.unwrap();

    assert_eq!(response["symbol"], "Au");
}

fn cited_response(text: &str, annotations: Value) -> FakeResponse {
    client::response().json(json!({
        "id": "resp_123",
        "object": "response",
        "status": "completed",
        "model": helpers::MODEL,
        "output": [{
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": annotations}],
        }],
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }))
}

#[laravel::test(app = helpers::app)]
async fn citations_preserve_every_annotation_with_span_indices(_app: Application) {
    let _http = client::fake().with(
        "*",
        cited_response(
            "Here are sources",
            json!([
                {"type": "url_citation", "url": "https://example.com/one", "title": "Same Title", "start_index": 0, "end_index": 10},
                {"type": "url_citation", "url": "https://example.com/two", "title": "Same Title", "start_index": 11, "end_index": 25},
                {"type": "url_citation", "url": "https://example.com/one", "title": "Same Title", "start_index": 26, "end_index": 40},
            ]),
        ),
    );

    let response = agent().prompt("Give me sources").provider("xai").await.unwrap();

    let citations = &response.meta.citations;
    assert_eq!(citations.len(), 3);
    assert_eq!(citations[0].url, "https://example.com/one");
    assert_eq!(citations[0].start_index, Some(0));
    assert_eq!(citations[0].end_index, Some(10));
    assert_eq!(citations[1].url, "https://example.com/two");
    assert_eq!(citations[1].start_index, Some(11));
    assert_eq!(citations[2].url, "https://example.com/one");
    assert_eq!(citations[2].start_index, Some(26));
}

#[laravel::test(app = helpers::app)]
async fn citations_omit_span_indices_when_not_provided_by_the_api(_app: Application) {
    let _http = client::fake().with("*", cited_response("Sources", json!([{"type": "url_citation", "url": "https://example.com/a", "title": "A"}])));

    let response = agent().prompt("Give me sources").provider("xai").await.unwrap();

    assert_eq!(response.meta.citations.len(), 1);
    assert_eq!(response.meta.citations[0].url, "https://example.com/a");
    assert_eq!(response.meta.citations[0].start_index, None);
    assert_eq!(response.meta.citations[0].end_index, None);
}

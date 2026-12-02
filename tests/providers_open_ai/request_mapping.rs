//! Ported from tests/Feature/Providers/OpenAi/RequestMappingTest.php.

use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Promptable, ToolChoice, agent};
use serde_json::{Value, json};

use crate::common::agents::{AssistantAgent, AttributeAgent, AttributeToolChoiceAgent, NestedStructuredAgent, StructuredAgent, ToolChoiceAgent};
use crate::common::openai::{self, body, fake_response};
use crate::common::tools::RandomNumberGenerator;

fn input(request: &Request) -> Vec<Value> {
    body(request)["input"].as_array().cloned().unwrap_or_default()
}

#[laravel::test(app = openai::app)]
async fn request_includes_model_and_input(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    agent().prompt("Hi there").provider("openai").model("gpt-5.4").await.unwrap();

    http.assert_sent(|request| {
        body(request)["model"] == "gpt-5.4"
            && input(request).iter().any(|m| {
                m["role"] == "user" && m["content"].as_array().is_some_and(|c| c.iter().any(|c| c["text"] == "Hi there"))
            })
    });
}

#[laravel::test(app = openai::app)]
async fn system_instructions_are_sent_as_system_message_in_input(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    AssistantAgent.prompt("Hello").provider("openai").await.unwrap();

    http.assert_sent(|request| {
        input(request)
            .iter()
            .find(|m| m["role"] == "system")
            .is_some_and(|m| m["content"].as_str().unwrap_or_default().contains("helpful assistant"))
    });
}

#[laravel::test(app = openai::app)]
async fn temperature_max_tokens_and_top_p_are_included_when_set_via_attributes(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    AttributeAgent.prompt("Hello").provider("openai").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["temperature"] == json!(0.7) && body["max_output_tokens"] == json!(4096) && body["top_p"] == json!(0.8)
    });
}

#[laravel::test(app = openai::app)]
async fn temperature_max_tokens_and_top_p_are_excluded_when_not_set(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    agent().prompt("Hello").provider("openai").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body.get("temperature").is_none() && body.get("max_output_tokens").is_none() && body.get("top_p").is_none()
    });
}

#[laravel::test(app = openai::app)]
async fn tools_include_tool_choice_auto(_app: Application) {
    let http = client::fake().with("*", fake_response("42"));

    agent().with_tools([std::sync::Arc::new(RandomNumberGenerator::default()) as _]).prompt("Give me a number").provider("openai").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["tool_choice"] == "auto" && body["tools"].as_array().is_some_and(|t| !t.is_empty())
    });
}

#[laravel::test(app = openai::app)]
async fn request_without_tools_excludes_tool_fields(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    agent().prompt("Hello").provider("openai").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body.get("tools").is_none() && body.get("tool_choice").is_none()
    });
}

#[laravel::test(app = openai::app)]
async fn structured_output_includes_json_schema_text_format(_app: Application) {
    let http = client::fake().with("*", fake_response(r#"{"symbol": "Au"}"#));

    StructuredAgent.prompt("What is the symbol for Gold?").provider("openai").await.unwrap();

    http.assert_sent(|request| {
        let format = &body(request)["text"]["format"];
        format["type"] == "json_schema" && format.get("name").is_some() && format.get("schema").is_some() && format["strict"] == true
    });
}

#[laravel::test(app = openai::app)]
async fn structured_agent_without_strict_attribute_sends_strict_false_in_text_format(_app: Application) {
    let http = client::fake().with("*", fake_response(r#"{"elements": []}"#));

    NestedStructuredAgent.prompt("List elements.").provider("openai").await.unwrap();

    http.assert_sent(|request| {
        let format = &body(request)["text"]["format"];
        format["type"] == "json_schema" && format["strict"] == false
    });
}

#[laravel::test(app = openai::app)]
async fn request_without_schema_excludes_text_format(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    agent().prompt("Hello").provider("openai").await.unwrap();

    http.assert_sent(|request| body(request).get("text").is_none());
}

#[laravel::test(app = openai::app)]
async fn request_sends_bearer_token_authorization(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    agent().prompt("Hello").provider("openai").await.unwrap();

    http.assert_sent(|request| request.has_header("Authorization", "Bearer test-key"));
}

#[laravel::test(app = openai::app)]
async fn response_text_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", fake_response("Laravel is great"));

    let response = agent().prompt("Tell me about Laravel").provider("openai").await.unwrap();

    assert_eq!(response.text, "Laravel is great");
    assert_eq!(response.meta.provider.as_deref(), Some("openai"));
}

#[laravel::test(app = openai::app)]
async fn response_usage_is_correctly_parsed(_app: Application) {
    let mut data = openai::response_json("Hello");
    data["usage"] = json!({"input_tokens": 10, "output_tokens": 5});
    let _http = client::fake().with("*", client::response().json(data));

    let response = agent().prompt("Hello").provider("openai").await.unwrap();

    assert_eq!(response.usage.input_tokens, 10);
    assert_eq!(response.usage.output_tokens, 5);
}

#[laravel::test(app = openai::app)]
async fn structured_response_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", fake_response(r#"{"symbol": "Au"}"#));

    let response = StructuredAgent.prompt("What is the symbol for Gold?").provider("openai").await.unwrap();

    assert_eq!(response["symbol"], "Au");
}

fn cited_response(text: &str, annotations: Value) -> client::FakeResponse {
    let mut data = openai::response_json(text);
    data["output"][0]["content"][0]["annotations"] = annotations;
    data["usage"] = json!({"input_tokens": 10, "output_tokens": 5});
    client::response().json(data)
}

#[laravel::test(app = openai::app)]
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

    let response = agent().prompt("Give me sources").provider("openai").await.unwrap();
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

#[laravel::test(app = openai::app)]
async fn citations_omit_span_indices_when_not_provided_by_the_api(_app: Application) {
    let _http = client::fake().with(
        "*",
        cited_response("Sources", json!([{"type": "url_citation", "url": "https://example.com/one", "title": "One"}])),
    );

    let response = agent().prompt("Give me sources").provider("openai").await.unwrap();

    assert_eq!(response.meta.citations.len(), 1);
    assert_eq!(response.meta.citations[0].start_index, None);
    assert_eq!(response.meta.citations[0].end_index, None);
}

#[laravel::test(app = openai::app)]
async fn required_tool_choice_forces_the_model_to_call_a_tool(_app: Application) {
    let http = client::fake().with("*", fake_response("42"));

    ToolChoiceAgent::new(ToolChoice::required()).prompt("Give me a number").provider("openai").await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == "required");
}

#[laravel::test(app = openai::app)]
async fn required_tool_choice_can_be_set_via_attribute(_app: Application) {
    let http = client::fake().with("*", fake_response("42"));

    AttributeToolChoiceAgent.prompt("Give me a number").provider("openai").await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == "required");
}

#[laravel::test(app = openai::app)]
async fn named_tool_choice_forces_a_specific_function(_app: Application) {
    let http = client::fake().with("*", fake_response("42"));

    ToolChoiceAgent::new(ToolChoice::tool("custom_named_tool")).prompt("Give me a number").provider("openai").await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == json!({"type": "function", "name": "custom_named_tool"}));
}

#[laravel::test(app = openai::app)]
async fn none_tool_choice_prevents_tool_calls(_app: Application) {
    let http = client::fake().with("*", fake_response("Sure"));

    ToolChoiceAgent::new(ToolChoice::none()).prompt("Just talk").provider("openai").await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == "none");
}

fn cache_usage_response(write: u64, read: u64) -> client::FakeResponse {
    let mut data = openai::response_json("Hello");
    data["model"] = "gpt-5.6-luna".into();
    data["usage"] = json!({
        "input_tokens": 8817,
        "output_tokens": 120,
        "input_tokens_details": {"cache_write_tokens": write, "cached_tokens": read},
        "output_tokens_details": {"reasoning_tokens": 64},
    });
    client::response().json(data)
}

#[laravel::test(app = openai::app)]
async fn response_usage_captures_cache_write_tokens(_app: Application) {
    let _http = client::fake().with("*", cache_usage_response(8814, 0));

    let response = agent().prompt("Hello").provider("openai").await.unwrap();

    assert_eq!(response.usage.cache_write_input_tokens, Some(8814));
    assert_eq!(response.usage.cache_read_input_tokens, Some(0));
    assert_eq!(response.usage.input_tokens, 8817);
    assert_eq!(response.usage.uncached_input_tokens(), 3);
    assert_eq!(response.usage.output_tokens, 120);
    assert_eq!(response.usage.reasoning_tokens, Some(64));
}

#[laravel::test(app = openai::app)]
async fn response_usage_separates_cache_reads_from_cache_writes(_app: Application) {
    let _http = client::fake().with("*", cache_usage_response(0, 8814));

    let response = agent().prompt("Hello").provider("openai").await.unwrap();

    assert_eq!(response.usage.cache_write_input_tokens, Some(0));
    assert_eq!(response.usage.cache_read_input_tokens, Some(8814));
    assert_eq!(response.usage.input_tokens, 8817);
    assert_eq!(response.usage.uncached_input_tokens(), 3);
}

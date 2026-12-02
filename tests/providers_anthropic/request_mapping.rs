//! Ported from tests/Feature/Providers/Anthropic/RequestMappingTest.php.

use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::json_schema::{JsonSchema, Type};
use laravel_ai_rs::{Agent, Error, Promptable, ToolChoice};
use serde_json::{Value, json};

use crate::common::agents::{
    AssistantAgent, AttributeAgent, AttributeToolChoiceAgent, ConstrainedStructuredAgent, StructuredAgent, StructuredWithThinkingAgent,
    ThinkingToolChoiceAgent, ToolChoiceAgent, ToolUsingAgent,
};
use crate::common::anthropic::{self, body, structured_response, synthetic_structured_response, text_response};

fn non_native_app() -> Application {
    anthropic::app_with(|settings| {
        settings.insert("use_native_structured_output".into(), false.into());
    })
}

fn has_structured_tool(body: &Value) -> bool {
    body["tools"].as_array().into_iter().flatten().any(|tool| tool["name"] == "output_structured_data")
}

fn lacks(body: &Value, keys: &[&str]) -> bool {
    keys.iter().all(|key| body.get(key).is_none())
}

// request structure

#[laravel::test(app = anthropic::app)]
async fn request_includes_model_and_messages(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Laravel is great"));

    AssistantAgent.prompt("What is Laravel?").provider("anthropic").model("claude-sonnet-4-6").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        request.url() == "https://api.anthropic.com/v1/messages"
            && body["model"] == "claude-sonnet-4-6"
            && body["messages"][0]["role"] == "user"
            && body["messages"][0]["content"][0]["text"] == "What is Laravel?"
    });
}

#[laravel::test(app = anthropic::app)]
async fn system_instructions_are_sent_as_top_level_system_field(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    AssistantAgent.prompt("Hi").provider("anthropic").await.unwrap();

    http.assert_sent(|request| body(request)["system"].as_str().is_some_and(|system| system.contains("helpful")));
}

#[laravel::test(app = anthropic::app)]
async fn max_tokens_defaults_to_64000(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    AssistantAgent.prompt("Hi").provider("anthropic").await.unwrap();

    http.assert_sent(|request| body(request)["max_tokens"] == 64000);
}

#[laravel::test(app = anthropic::app)]
async fn only_temperature_is_sent_when_temperature_and_top_p_are_both_set(app: Application) {
    for model in ["claude-sonnet-4-6", "claude-haiku-4-5-20251001"] {
        app.scope(async || {
            let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

            AttributeAgent.prompt("Hi").provider("anthropic").model(model).await.unwrap();

            http.assert_sent(|request| {
                let body = body(request);
                body["temperature"] == 0.7 && lacks(&body, &["top_p"])
            });
        })
        .await;
    }
}

/// `#[TopP(0.8)]` on an anonymous agent.
struct TopPAgent;

impl Agent for TopPAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn top_p(&self) -> Option<f64> {
        Some(0.8)
    }
}

#[laravel::test(app = anthropic::app)]
async fn top_p_is_sent_when_temperature_is_not_set(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    TopPAgent.prompt("Hi").provider("anthropic").model("claude-sonnet-4-6").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["top_p"] == 0.8 && lacks(&body, &["temperature"])
    });
}

#[laravel::test(app = anthropic::app)]
async fn temperature_and_top_p_are_dropped_for_models_that_reject_sampling_parameters(app: Application) {
    for model in ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-4-7", "claude-fable-5-1"] {
        app.scope(async || {
            let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

            AttributeAgent.prompt("Hi").provider("anthropic").model(model).await.unwrap();

            http.assert_sent(|request| lacks(&body(request), &["temperature", "top_p"]));
        })
        .await;
    }
}

#[laravel::test(app = anthropic::app)]
async fn temperature_and_top_p_are_excluded_when_not_set(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    AssistantAgent.prompt("Hi").provider("anthropic").await.unwrap();

    http.assert_sent(|request| lacks(&body(request), &["temperature", "top_p"]));
}

#[laravel::test(app = non_native_app)]
async fn tools_with_structured_output_use_tool_choice_any_when_native_structured_output_is_disabled(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("The number is 42"));

    ToolUsingAgent::fixed().prompt("Generate a number").provider("anthropic").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["tools"].as_array().is_some_and(|tools| !tools.is_empty()) && body["tool_choice"]["type"] == "any"
    });
}

#[laravel::test(app = anthropic::app)]
async fn request_without_tools_excludes_tool_fields(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    AssistantAgent.prompt("Hi").provider("anthropic").await.unwrap();

    http.assert_sent(|request| lacks(&body(request), &["tools", "tool_choice"]));
}

fn keyed_app() -> Application {
    anthropic::app_with(|settings| {
        settings.insert("key".into(), "test-key".into());
    })
}

#[laravel::test(app = keyed_app)]
async fn request_sends_correct_authentication_headers(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    AssistantAgent.prompt("Hi").provider("anthropic").await.unwrap();

    http.assert_sent(|request: &Request| {
        request.header("x-api-key") == Some("test-key") && request.header("anthropic-version") == Some("2023-06-01")
    });
}

fn keyless_app() -> Application {
    anthropic::app_with(|settings| {
        settings.insert("key".into(), Value::Null);
    })
}

#[laravel::test(app = keyless_app)]
async fn request_omits_the_api_key_header_when_no_key_is_configured(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    AssistantAgent.prompt("Hi").provider("anthropic").await.unwrap();

    http.assert_sent(|request: &Request| request.header("x-api-key").is_none() && request.header("anthropic-version") == Some("2023-06-01"));
}

// structured output

#[laravel::test(app = anthropic::app)]
async fn structured_output_uses_native_output_config_by_default(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", structured_response(json!({"name": "Taylor", "age": 30})));

    StructuredAgent.prompt("Tell me about Taylor").provider("anthropic").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["output_config"]["format"]["type"] == "json_schema" && !has_structured_tool(&body)
    });
}

#[laravel::test(app = anthropic::app)]
async fn native_structured_output_keeps_its_format_when_provider_options_set_output_config(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", structured_response(json!({"name": "Taylor", "age": 30})));

    StructuredWithThinkingAgent.prompt("Tell me about Taylor").provider("anthropic").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["output_config"]["format"]["type"] == "json_schema" && body["output_config"]["effort"] == "low" && body["thinking"]["type"] == "enabled"
    });
}

#[laravel::test(app = anthropic::app)]
async fn native_structured_output_strips_unsupported_constraints_and_folds_them_into_descriptions(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", structured_response(json!({"score": 5, "tags": ["a"]})));

    ConstrainedStructuredAgent.prompt("Score this").provider("anthropic").await.unwrap();

    let sent = http.sent();
    let properties = &body(&sent[0])["output_config"]["format"]["schema"]["properties"];
    assert!(lacks(&properties["score"], &["minimum", "maximum"]));
    assert_eq!(properties["score"]["description"], "Must be at least 1. Must be at most 10.");
    assert!(lacks(&properties["summary"], &["minLength", "maxLength"]));
    assert_eq!(properties["summary"]["description"], "Must be at least 1 character. Must be at most 280 characters.");
    assert!(lacks(&properties["tags"], &["maxItems"]));
    assert_eq!(properties["tags"]["minItems"], 1);
    assert_eq!(properties["tags"]["description"], "Must contain at most 5 items.");
    assert!(lacks(&properties["tags"]["items"], &["maxLength"]));
    assert_eq!(properties["tags"]["items"]["description"], "Must be at most 20 characters.");
}

#[laravel::test(app = non_native_app)]
async fn structured_output_falls_back_to_the_synthetic_tool_when_native_structured_output_is_disabled(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    StructuredAgent.prompt("Tell me about Taylor").provider("anthropic").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        has_structured_tool(&body) && body["tool_choice"]["type"] == "tool" && body["tool_choice"]["name"] == "output_structured_data"
    });
}

#[laravel::test(app = non_native_app)]
async fn structured_output_with_thinking_uses_auto_tool_choice_when_native_structured_output_is_disabled(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    StructuredWithThinkingAgent.prompt("Tell me about Taylor").provider("anthropic").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        has_structured_tool(&body) && body["tool_choice"]["type"] == "auto" && body["thinking"]["type"] == "enabled"
    });
}

#[laravel::test(app = anthropic::app)]
async fn native_structured_response_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", structured_response(json!({"name": "Taylor", "age": 30})));

    let response = StructuredAgent.prompt("Tell me about Taylor").provider("anthropic").await.unwrap();

    assert_eq!(response.structured, Some(json!({"name": "Taylor", "age": 30})));
}

#[laravel::test(app = non_native_app)]
async fn synthetic_tool_structured_response_is_correctly_parsed_when_native_structured_output_is_disabled(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", synthetic_structured_response(json!({"name": "Taylor", "age": 30})));

    let response = StructuredAgent.prompt("Tell me about Taylor").provider("anthropic").await.unwrap();

    assert_eq!(response.structured, Some(json!({"name": "Taylor", "age": 30})));
}

// response parsing

#[laravel::test(app = anthropic::app)]
async fn response_text_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", text_response("Laravel is a PHP framework"));

    let response = AssistantAgent.prompt("What is Laravel?").provider("anthropic").await.unwrap();

    assert_eq!(response.text, "Laravel is a PHP framework");
}

fn usage_response(usage: Value) -> client::FakeResponse {
    let mut data = anthropic::text_json("Hello");
    data["usage"] = usage;
    client::response().json(data)
}

#[laravel::test(app = anthropic::app)]
async fn response_usage_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with(
        "api.anthropic.com/*",
        usage_response(json!({
            "input_tokens": 25,
            "output_tokens": 15,
            "cache_creation_input_tokens": 5,
            "cache_read_input_tokens": 3,
            "output_tokens_details": {"thinking_tokens": 9},
        })),
    );

    let response = AssistantAgent.prompt("Hi").provider("anthropic").await.unwrap();

    let usage = &response.usage;
    assert_eq!(usage.input_tokens, 33);
    assert_eq!(usage.uncached_input_tokens(), 25);
    assert_eq!(usage.output_tokens, 15);
    assert_eq!(usage.cache_write_input_tokens, Some(5));
    assert_eq!(usage.cache_read_input_tokens, Some(3));
    assert_eq!(usage.reasoning_tokens, Some(9));
}

#[laravel::test(app = anthropic::app)]
async fn it_reports_no_reasoning_tokens_when_the_response_omits_the_breakdown(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", usage_response(json!({"input_tokens": 25, "output_tokens": 15})));

    let response = AssistantAgent.prompt("Hi").provider("anthropic").await.unwrap();

    assert_eq!(response.usage.output_tokens, 15);
    assert_eq!(response.usage.reasoning_tokens, None);
}

// tool choice

#[laravel::test(app = anthropic::app)]
async fn required_tool_choice_maps_to_any(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("The number is 42"));

    ToolChoiceAgent::new(ToolChoice::required()).prompt("Generate a number").provider("anthropic").await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == json!({"type": "any"}));
}

#[laravel::test(app = anthropic::app)]
async fn required_tool_choice_can_be_set_via_attribute(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("The number is 42"));

    AttributeToolChoiceAgent.prompt("Generate a number").provider("anthropic").await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == json!({"type": "any"}));
}

#[laravel::test(app = anthropic::app)]
async fn named_tool_choice_maps_to_a_specific_tool(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("The number is 42"));

    ToolChoiceAgent::new(ToolChoice::tool("custom_named_tool")).prompt("Generate a number").provider("anthropic").await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == json!({"type": "tool", "name": "custom_named_tool"}));
}

#[laravel::test(app = anthropic::app)]
async fn none_tool_choice_prevents_tool_calls(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Sure"));

    ToolChoiceAgent::new(ToolChoice::none()).prompt("Just talk").provider("anthropic").await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == json!({"type": "none"}));
}

/// `ToolChoiceAgent` with a structured output schema.
struct StructuredToolChoiceAgent(ToolChoiceAgent);

impl Agent for StructuredToolChoiceAgent {
    fn instructions(&self) -> String {
        self.0.instructions()
    }

    fn tool_choice(&self) -> Option<ToolChoice> {
        self.0.tool_choice()
    }

    fn tools(&self) -> Vec<std::sync::Arc<dyn laravel_ai_rs::Tool>> {
        self.0.tools()
    }

    fn schema(&self) -> Option<Vec<(String, Type)>> {
        Some(vec![("number".into(), JsonSchema::integer().required())])
    }
}

#[laravel::test(app = anthropic::app)]
async fn native_structured_output_honors_the_tool_choice(app: Application) {
    let cases = [
        (None, json!({"type": "auto"})),
        (Some(ToolChoice::required()), json!({"type": "any"})),
        (Some(ToolChoice::tool("custom_named_tool")), json!({"type": "tool", "name": "custom_named_tool"})),
        (Some(ToolChoice::none()), json!({"type": "none"})),
    ];
    for (choice, expected) in cases {
        app.scope(async || {
            let http = client::fake().with("api.anthropic.com/*", structured_response(json!({"number": 42})));

            let agent = StructuredToolChoiceAgent(ToolChoiceAgent { choice: choice.clone() });
            agent.prompt("Generate a number").provider("anthropic").await.unwrap();

            http.assert_sent(|request| {
                let body = body(request);
                body.get("output_config").is_some() && body["tool_choice"] == expected
            });
        })
        .await;
    }
}

#[laravel::test(app = anthropic::app)]
async fn forcing_a_tool_while_thinking_is_enabled_throws(_app: Application) {
    let _http = client::fake().with("api.anthropic.com/*", text_response("The number is 42"));

    let error = ThinkingToolChoiceAgent.prompt("Generate a number").provider("anthropic").await.unwrap_err();

    assert!(
        matches!(&error, Error::InvalidArgument(message) if message.contains("Anthropic cannot force tool use while extended thinking is enabled.")),
        "{error:?}"
    );
}

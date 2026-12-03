//! Ported from tests/Feature/Providers/AzureOpenAi/RequestMappingTest.php.

use std::sync::Arc;

use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::{Promptable, agent};
use serde_json::{Value, json};

use crate::common::agents::{AssistantAgent, AttributeAgent, StructuredAgent};
use crate::common::tools::RandomNumberGenerator;
use crate::helpers::{self, PROVIDER, body, fake_azure_response};

fn input(request: &Request) -> Vec<Value> {
    body(request)["input"].as_array().cloned().unwrap_or_default()
}

#[laravel::test(app = helpers::app)]
async fn request_includes_model_and_input(_app: Application) {
    let http = client::fake().with("*", fake_azure_response("Hello"));

    agent().prompt("Hi there").provider(PROVIDER).model("gpt-4o").await.unwrap();

    http.assert_sent(|request| {
        body(request)["model"] == "gpt-4o"
            && input(request)
                .iter()
                .any(|m| m["role"] == "user" && m["content"].as_array().is_some_and(|c| c.iter().any(|c| c["text"] == "Hi there")))
    });
}

#[laravel::test(app = helpers::app)]
async fn system_instructions_are_sent_as_system_message_in_input(_app: Application) {
    let http = client::fake().with("*", fake_azure_response("Hello"));

    AssistantAgent.prompt("Hello").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| {
        input(request).iter().find(|m| m["role"] == "system").is_some_and(|m| m["content"].as_str().unwrap_or_default().contains("helpful assistant"))
    });
}

#[laravel::test(app = helpers::app)]
async fn temperature_and_max_tokens_are_included_when_set_via_attributes(_app: Application) {
    let http = client::fake().with("*", fake_azure_response("Hello"));

    AttributeAgent.prompt("Hello").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["temperature"] == 0.7 && body["max_output_tokens"] == 4096
    });
}

#[laravel::test(app = helpers::app)]
async fn temperature_and_max_tokens_are_excluded_when_not_set(_app: Application) {
    let http = client::fake().with("*", fake_azure_response("Hello"));

    agent().prompt("Hello").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body.get("temperature").is_none() && body.get("max_output_tokens").is_none()
    });
}

#[laravel::test(app = helpers::app)]
async fn tools_include_tool_choice_auto(_app: Application) {
    let http = client::fake().with("*", fake_azure_response("42"));

    agent().with_tools([Arc::new(RandomNumberGenerator::default()) as _]).prompt("Give me a number").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["tool_choice"] == "auto" && body["tools"].as_array().is_some_and(|tools| !tools.is_empty())
    });
}

#[laravel::test(app = helpers::app)]
async fn request_without_tools_excludes_tool_fields(_app: Application) {
    let http = client::fake().with("*", fake_azure_response("Hello"));

    agent().prompt("Hello").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body.get("tools").is_none() && body.get("tool_choice").is_none()
    });
}

#[laravel::test(app = helpers::app)]
async fn structured_output_includes_json_schema_text_format(_app: Application) {
    let http = client::fake().with("*", fake_azure_response(r#"{"symbol": "Au"}"#));

    StructuredAgent.prompt("What is the symbol for Gold?").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| {
        let format = &body(request)["text"]["format"];
        format["type"] == "json_schema" && format.get("name").is_some() && format.get("schema").is_some() && format["strict"] == true
    });
}

#[laravel::test(app = helpers::app)]
async fn request_without_schema_excludes_text_format(_app: Application) {
    let http = client::fake().with("*", fake_azure_response("Hello"));

    agent().prompt("Hello").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| body(request).get("text").is_none());
}

#[laravel::test(app = helpers::app)]
async fn streaming_request_includes_stream_flag(_app: Application) {
    let sse = concat!(
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-4o\",\"status\":\"in_progress\",\"output\":[]}}\n\n",
        "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Hi\",\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0}\n\n",
        "data: {\"type\":\"response.output_text.done\",\"text\":\"Hi\",\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp_1\",\"model\":\"gpt-4o\",\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":\"Hi\"}]}],\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"input_tokens_details\":{\"cached_tokens\":0},\"output_tokens_details\":{\"reasoning_tokens\":0}}}}\n\n",
    );
    let http = client::fake().with("*", client::response().body(sse));

    let mut stream = agent().stream("Hello").provider(PROVIDER).await.unwrap();
    stream.collect_events().await.unwrap();

    http.assert_sent(|request| body(request)["stream"] == true);
}

#[laravel::test(app = helpers::app)]
async fn request_sends_api_key_header_authentication(_app: Application) {
    let http = client::fake().with("*", fake_azure_response("Hello"));

    agent().prompt("Hello").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| request.header("api-key") == Some("test-key"));
}

#[laravel::test(app = helpers::app)]
async fn request_does_not_include_api_version_query_parameter(_app: Application) {
    let http = client::fake().with("*", fake_azure_response("Hello"));

    agent().prompt("Hello").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| !request.url().contains("api-version"));
}

#[laravel::test(app = helpers::app)]
async fn response_text_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", fake_azure_response("Laravel is great"));

    let response = agent().prompt("Tell me about Laravel").provider(PROVIDER).await.unwrap();

    assert_eq!(response.text, "Laravel is great");
    assert_eq!(response.meta.provider.as_deref(), Some(PROVIDER));
}

#[laravel::test(app = helpers::app)]
async fn response_usage_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "id": "resp_azure_123",
            "status": "completed",
            "model": "gpt-4o",
            "output": [{"type": "message", "status": "completed", "content": [{"type": "output_text", "text": "Hello"}]}],
            "usage": {"input_tokens": 10, "output_tokens": 5},
        })),
    );

    let response = agent().prompt("Hello").provider(PROVIDER).await.unwrap();

    assert_eq!(response.usage.input_tokens, 10);
    assert_eq!(response.usage.output_tokens, 5);
}

#[laravel::test(app = helpers::app)]
async fn structured_response_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", fake_azure_response(r#"{"symbol": "Au"}"#));

    let response = StructuredAgent.prompt("What is the symbol for Gold?").provider(PROVIDER).await.unwrap();

    assert_eq!(response["symbol"], "Au");
}

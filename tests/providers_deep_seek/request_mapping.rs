//! Ported from tests/Feature/Providers/DeepSeek/RequestMappingTest.php.

use std::sync::Arc;

use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::files::Image;
use laravel_ai_rs::{Promptable, Tool, ToolChoice, agent};
use serde_json::{Value, json};

use crate::common::agents::{AssistantAgent, AttributeAgent, AttributeToolChoiceAgent, StructuredAgent, ToolChoiceAgent};
use crate::common::streaming::collect_stream_events;
use crate::common::tools::RandomNumberGenerator;
use crate::helpers::{self, body, fake_response};

fn fake(text: &str) -> client::HttpFake {
    client::fake().with("*", fake_response(text))
}

fn fake_json(data: Value) -> client::HttpFake {
    client::fake().with("*", client::response().json(data))
}

fn messages(request: &Request) -> Vec<Value> {
    body(request)["messages"].as_array().cloned().unwrap_or_default()
}

fn system_content(request: &Request) -> Option<String> {
    messages(request).into_iter().find(|m| m["role"] == "system").map(|m| m["content"].as_str().unwrap_or_default().to_string())
}

#[laravel::test(app = helpers::app)]
async fn request_includes_model_and_messages(_app: Application) {
    let http = fake("Hello");

    agent().prompt("Hi there").provider("deepseek").model("deepseek-chat").await.unwrap();

    http.assert_sent(|request| {
        let messages = messages(request);
        body(request)["model"] == "deepseek-chat"
            && !messages.is_empty()
            && messages.iter().any(|m| m["role"] == "user" && m["content"] == "Hi there")
    });
}

#[laravel::test(app = helpers::app)]
async fn system_instructions_are_sent_as_system_message(_app: Application) {
    let http = fake("Hello");

    AssistantAgent.prompt("Hello").provider("deepseek").await.unwrap();

    http.assert_sent(|request| system_content(request).is_some_and(|c| c.contains("helpful assistant")));
}

#[laravel::test(app = helpers::app)]
async fn temperature_and_max_tokens_are_included_when_set_via_attributes(_app: Application) {
    let http = fake("Hello");

    AttributeAgent.prompt("Hello").provider("deepseek").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["temperature"] == 0.7 && body["max_completion_tokens"] == 4096
    });
}

#[laravel::test(app = helpers::app)]
async fn temperature_and_max_tokens_are_excluded_when_not_set(_app: Application) {
    let http = fake("Hello");

    agent().prompt("Hello").provider("deepseek").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body.get("temperature").is_none() && body.get("max_completion_tokens").is_none()
    });
}

#[laravel::test(app = helpers::app)]
async fn tools_include_tool_choice_auto(_app: Application) {
    let http = fake("42");

    agent().with_tools([Arc::new(RandomNumberGenerator::default()) as Arc<dyn Tool>]).prompt("Give me a number").provider("deepseek").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["tool_choice"] == "auto" && body["tools"].as_array().is_some_and(|tools| !tools.is_empty())
    });
}

#[laravel::test(app = helpers::app)]
async fn request_without_tools_excludes_tool_fields(_app: Application) {
    let http = fake("Hello");

    agent().prompt("Hello").provider("deepseek").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body.get("tools").is_none() && body.get("tool_choice").is_none()
    });
}

#[laravel::test(app = helpers::app)]
async fn required_tool_choice_forces_the_model_to_call_a_tool(_app: Application) {
    let http = fake("42");

    ToolChoiceAgent::new(ToolChoice::required()).prompt("Give me a number").provider("deepseek").await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == "required");
}

#[laravel::test(app = helpers::app)]
async fn required_tool_choice_can_be_set_via_attribute(_app: Application) {
    let http = fake("42");

    AttributeToolChoiceAgent.prompt("Give me a number").provider("deepseek").await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == "required");
}

#[laravel::test(app = helpers::app)]
async fn named_tool_choice_forces_a_specific_function(_app: Application) {
    let http = fake("42");

    ToolChoiceAgent::new(ToolChoice::tool("custom_named_tool")).prompt("Give me a number").provider("deepseek").await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == json!({"type": "function", "function": {"name": "custom_named_tool"}}));
}

#[laravel::test(app = helpers::app)]
async fn none_tool_choice_prevents_tool_calls(_app: Application) {
    let http = fake("Sure");

    ToolChoiceAgent::new(ToolChoice::none()).prompt("Just talk").provider("deepseek").await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == "none");
}

#[laravel::test(app = helpers::app)]
async fn structured_output_uses_json_object_response_format(_app: Application) {
    let http = fake(r#"{"symbol": "Au"}"#);

    StructuredAgent.prompt("What is the symbol for Gold?").provider("deepseek").await.unwrap();

    http.assert_sent(|request| body(request)["response_format"] == json!({"type": "json_object"}));
}

#[laravel::test(app = helpers::app)]
async fn structured_output_appends_schema_instructions_to_system_message(_app: Application) {
    let http = fake(r#"{"symbol": "Au"}"#);

    StructuredAgent.prompt("What is the symbol for Gold?").provider("deepseek").await.unwrap();

    http.assert_sent(|request| system_content(request).is_some_and(|c| c.contains("JSON object that strictly adheres") && c.contains("\"symbol\"")));
}

#[laravel::test(app = helpers::app)]
async fn request_without_schema_excludes_response_format(_app: Application) {
    let http = fake("Hello");

    agent().prompt("Hello").provider("deepseek").await.unwrap();

    http.assert_sent(|request| body(request).get("response_format").is_none());
}

#[laravel::test(app = helpers::app)]
async fn streaming_request_includes_stream_options(_app: Application) {
    let http = client::fake().with(
        "*",
        client::response().body(concat!(
            "data: {\"id\":\"chatcmpl-123\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hi\"},\"finish_reason\":null}]}\n\n",
            "data: {\"id\":\"chatcmpl-123\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1,\"completion_tokens\":1}}\n\n",
            "data: [DONE]\n\n",
        )),
    );

    collect_stream_events(agent(), "deepseek").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["stream"] == true && body["stream_options"]["include_usage"] == true
    });
}

#[laravel::test(app = helpers::app)]
async fn request_sends_bearer_token_authorization(_app: Application) {
    let http = fake("Hello");

    agent().prompt("Hello").provider("deepseek").await.unwrap();

    http.assert_sent(|request| request.header("Authorization") == Some("Bearer test-key"));
}

#[laravel::test(app = helpers::app)]
async fn response_text_is_correctly_parsed(_app: Application) {
    let _http = fake("Laravel is great");

    let response = agent().prompt("Tell me about Laravel").provider("deepseek").await.unwrap();

    assert_eq!(response.text, "Laravel is great");
    assert_eq!(response.meta.provider.as_deref(), Some("deepseek"));
}

#[laravel::test(app = helpers::app)]
async fn response_usage_is_correctly_parsed(_app: Application) {
    let _http = fake_json(json!({
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "model": "deepseek-chat",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    }));

    let response = agent().prompt("Hello").provider("deepseek").await.unwrap();

    assert_eq!(response.usage.input_tokens, 10);
    assert_eq!(response.usage.output_tokens, 5);
}

#[laravel::test(app = helpers::app)]
async fn response_usage_includes_cache_hit_and_reasoning_tokens(_app: Application) {
    let _http = fake_json(json!({
        "id": "chatcmpl-reasoner-1",
        "object": "chat.completion",
        "model": "deepseek-reasoner",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "The answer is 4."}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "prompt_cache_hit_tokens": 20,
            "prompt_cache_miss_tokens": 80,
            "total_tokens": 150,
            "completion_tokens_details": {"reasoning_tokens": 15},
        },
    }));

    let response = agent().prompt("What is 2+2?").provider("deepseek").model("deepseek-reasoner").await.unwrap();

    assert_eq!(response.usage.input_tokens, 100);
    assert_eq!(response.usage.output_tokens, 50);
    assert_eq!(response.usage.cache_read_input_tokens, Some(20));
    assert_eq!(response.usage.cache_write_input_tokens, None);
    assert_eq!(response.usage.reasoning_tokens, Some(15));
}

#[laravel::test(app = helpers::app)]
async fn reasoning_content_from_deepseek_reasoner_is_kept_out_of_the_answer_text(_app: Application) {
    let _http = fake_json(json!({
        "id": "chatcmpl-reasoner-1",
        "object": "chat.completion",
        "model": "deepseek-reasoner",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "reasoning_content": "Let me think... 2+2 = 4", "content": "The answer is 4."},
            "finish_reason": "stop",
        }],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3},
    }));

    let response = agent().prompt("What is 2+2?").provider("deepseek").model("deepseek-reasoner").await.unwrap();

    assert_eq!(response.text, "The answer is 4.");
    assert_eq!(response.reasoning, "Let me think... 2+2 = 4");
}

const RED_PNG: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/images/red.png");

#[laravel::test(app = helpers::app)]
async fn local_image_attachment_without_explicit_mime_type_detects_mime_from_file(_app: Application) {
    let http = fake("I see an image");

    agent().with_instructions("You are helpful.").prompt("What is in this image?").attachments([Image::from_path(RED_PNG)]).provider("deepseek").await.unwrap();

    http.assert_sent(|request| {
        let user = messages(request).into_iter().find(|m| m["role"] == "user").unwrap_or_default();
        user["content"].as_array().into_iter().flatten().find(|part| part["type"] == "image_url").is_some_and(|part| {
            let url = part["image_url"]["url"].as_str().unwrap_or_default();
            url.starts_with("data:image/png;base64,") && !url.contains("data:;base64,")
        })
    });
}

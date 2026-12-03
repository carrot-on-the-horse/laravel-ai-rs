//! Port of tests/Feature/Providers/AzureOpenAi/AzureOpenAiHelpers.php, plus app setup and the
//! `fakeAzureResponse()` and `AzureAgent` fixtures.

#![allow(dead_code)]

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::agent::ProviderSelection;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::{Agent, Error};
use serde_json::{Map, Value, json};

pub const PROVIDER: &str = "azure";
pub const URL: &str = "https://my-resource.cognitiveservices.azure.com";

/// The app with an Azure key, resource URL and `gpt-4o` deployment (most files' `beforeEach`).
pub fn app() -> Application {
    app_with(|_| {})
}

/// The app with the usual Azure settings and further changes to them.
pub fn app_with(configure: impl FnOnce(&mut Map<String, Value>) + 'static) -> Application {
    crate::common::configure()
        .with_config(move |config, _| {
            let settings = config.section_mut::<AiConfig>().providers.get_mut("azure").expect("azure is configured");
            settings.insert("key".into(), "test-key".into());
            settings.insert("url".into(), URL.into());
            settings.insert("deployment".into(), "gpt-4o".into());
            configure(settings);
        })
        .create()
}

/// A request's JSON body.
pub fn body(request: &client::Request) -> Value {
    request.json().unwrap_or_default()
}

/// `fakeAzureResponse()`.
pub fn fake_azure_response(text: &str) -> FakeResponse {
    client::response().json(json!({
        "id": "resp_azure_123",
        "status": "completed",
        "model": "gpt-4o",
        "output": [{"type": "message", "status": "completed", "content": [{"type": "output_text", "text": text}]}],
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }))
}

/// `collectStreamEvents()`.
pub async fn collect_stream_events(agent: impl Agent) -> Result<Vec<StreamEvent>, Error> {
    crate::common::streaming::collect_stream_events(agent, PROVIDER).await
}

/// `ssePayload()`.
pub fn sse_payload(events: &[Value]) -> String {
    events.iter().map(|e| format!("data: {e}")).collect::<Vec<_>>().join("\n\n") + "\n\n"
}

/// A streamed response of the given events.
pub fn sse_response(events: &[Value]) -> FakeResponse {
    client::response().header("Content-Type", "text/event-stream").body(sse_payload(events))
}

pub fn response_created() -> Value {
    json!({
        "type": "response.created",
        "response": {"id": "resp_azure_1", "model": "gpt-4o", "status": "in_progress", "output": []},
    })
}

pub fn output_text_delta(text: &str) -> Value {
    json!({"type": "response.output_text.delta", "delta": text, "item_id": "msg_1", "output_index": 0, "content_index": 0})
}

pub fn output_text_done(text: &str) -> Value {
    json!({"type": "response.output_text.done", "text": text, "item_id": "msg_1", "output_index": 0, "content_index": 0})
}

pub fn output_item_added(id: &str, call_id: &str, name: &str) -> Value {
    json!({
        "type": "response.output_item.added",
        "output_index": 0,
        "item": {"type": "function_call", "id": id, "call_id": call_id, "name": name, "arguments": "", "status": "in_progress"},
    })
}

pub fn function_call_arguments_delta(item_id: &str, delta: &str) -> Value {
    json!({"type": "response.function_call_arguments.delta", "item_id": item_id, "delta": delta, "output_index": 0})
}

pub fn function_call_arguments_done(item_id: &str, arguments: &str) -> Value {
    json!({"type": "response.function_call_arguments.done", "item_id": item_id, "arguments": arguments, "output_index": 0})
}

pub fn response_completed(input_tokens: u64, output_tokens: u64, cached_tokens: u64, reasoning_tokens: u64, output: Option<Value>) -> Value {
    json!({
        "type": "response.completed",
        "response": {
            "id": "resp_azure_1",
            "model": "gpt-4o",
            "status": "completed",
            "output": output.unwrap_or_else(|| json!([{
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": ""}],
            }])),
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "input_tokens_details": {"cached_tokens": cached_tokens},
                "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
            },
        },
    })
}

/// `Tests\Fixtures\Agents\AzureAgent`: `#[Provider('azure')]`.
pub struct AzureAgent;

impl Agent for AzureAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn provider(&self) -> Option<ProviderSelection> {
        Some(PROVIDER.into())
    }
}

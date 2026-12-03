//! Ported from tests/Feature/Providers/Ollama, one module per PHP test file, with the
//! `OllamaHelpers` trait and the Ollama fixture agents below.

#[path = "../common/mod.rs"]
mod common;

mod agent_fake;
mod base_url;
mod embedding;
mod error_handling;
mod message_mapping;
mod provider_options;
mod raw_response;
mod reasoning;
mod request_mapping;
mod streaming;
mod tool_call_loop;
mod tool_mapping;

use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::agent::ProviderSelection;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::json_schema::{JsonSchema, Type};
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::{Agent, Error, Lab};
use serde_json::{Map, Value, json};

const MODEL: &str = "llama3.1:8b";

/// The app with the `ollama` provider unkeyed on the default local URL, and any other
/// settings applied.
pub fn app_with(configure: impl FnOnce(&mut Map<String, Value>) + 'static) -> Application {
    common::configure()
        .with_config(move |config, _| {
            let settings = config.section_mut::<AiConfig>().provider_mut("ollama");
            settings.insert("key".into(), "".into());
            settings.insert("url".into(), "http://localhost:11434".into());
            configure(settings);
        })
        .create()
}

pub fn app() -> Application {
    app_with(|_| {})
}

pub fn body(request: &Request) -> Value {
    request.json().unwrap_or_default()
}

pub fn base64(bytes: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// `Tests\Fixtures\Agents\OllamaAgent`: `#[Provider('ollama')]`.
pub struct OllamaAgent;

impl Agent for OllamaAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn provider(&self) -> Option<ProviderSelection> {
        Some("ollama".into())
    }
}

/// `Tests\Fixtures\Agents\OllamaTopLevelOptionsAgent`.
pub struct OllamaTopLevelOptionsAgent;

impl Agent for OllamaTopLevelOptionsAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn provider_options(&self, provider: &str) -> Option<Map<String, Value>> {
        match Lab::try_from_str(provider)? {
            Lab::Ollama => json!({"format": "json", "keep_alive": "10m", "logprobs": true, "num_ctx": 8192}).as_object().cloned(),
            _ => None,
        }
    }
}

/// `Tests\Fixtures\Agents\OllamaStructuredProviderOptionsAgent`: `#[Strict]`.
pub struct OllamaStructuredProviderOptionsAgent;

impl Agent for OllamaStructuredProviderOptionsAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that uses structured output and knows about periodic table element symbols.".into()
    }

    fn schema(&self) -> Option<Vec<(String, Type)>> {
        Some(vec![("symbol".into(), JsonSchema::string().required())])
    }

    fn strict(&self) -> bool {
        true
    }

    fn provider_options(&self, provider: &str) -> Option<Map<String, Value>> {
        match Lab::try_from_str(provider)? {
            Lab::Ollama => json!({"format": "json"}).as_object().cloned(),
            _ => None,
        }
    }
}

fn chat_response(message: Value, done_reason: &str, input: u64, output: u64) -> Value {
    json!({
        "model": MODEL,
        "message": message,
        "done_reason": done_reason,
        "done": true,
        "prompt_eval_count": input,
        "eval_count": output,
    })
}

/// `fakeTextResponse()`.
pub fn text_response(text: &str) -> FakeResponse {
    client::response().json(chat_response(json!({"role": "assistant", "content": text}), "stop", 1, 1))
}

/// `fakeToolCallResponse()`: a call with the given id, or none when `None`.
pub fn tool_call_response(tool_name: &str, call_id: Option<&str>, done_reason: &str) -> FakeResponse {
    let mut call = json!({"function": {"name": tool_name, "arguments": {}}});
    if let Some(id) = call_id {
        call["id"] = id.into();
    }
    client::response().json(chat_response(json!({"role": "assistant", "content": "", "tool_calls": [call]}), done_reason, 10, 5))
}

/// `fakeToolCallResponse()` with the default tool name and call id.
pub fn default_tool_call_response() -> FakeResponse {
    tool_call_response("FixedNumberGenerator", Some("call_123"), "tool_calls")
}

/// `fakeUniqueOllamaToolCallResponse()`.
pub fn unique_tool_call_response() -> FakeResponse {
    tool_call_response("FixedNumberGenerator", Some(&format!("call_{:013x}", rand::random::<u64>() >> 12)), "tool_calls")
}

/// `fakeStructuredResponse()`.
pub fn structured_response(json: &str) -> FakeResponse {
    client::response().json(chat_response(json!({"role": "assistant", "content": json}), "stop", 10, 5))
}

/// `ndjsonPayload()` as a response.
pub fn ndjson_response(chunks: &[Value]) -> FakeResponse {
    let payload: String = chunks.iter().map(|chunk| format!("{chunk}\n")).collect();
    client::response().body(payload)
}

/// `chatChunk()`.
pub fn chat_chunk(content: &str, done: bool, done_reason: Option<&str>, usage: Option<(u64, u64)>) -> Value {
    let mut chunk = json!({"model": MODEL, "message": {"role": "assistant", "content": content}, "done": done});
    if let Some(reason) = done_reason.filter(|_| done) {
        chunk["done_reason"] = reason.into();
    }
    if let Some((input, output)) = usage {
        chunk["prompt_eval_count"] = input.into();
        chunk["eval_count"] = output.into();
    }
    chunk
}

/// A text chunk that is not the last.
pub fn text_chunk(content: &str) -> Value {
    chat_chunk(content, false, None, None)
}

/// `chatChunkWithToolCalls()`.
pub fn chat_chunk_with_tool_calls(tool_calls: Vec<Value>, done: bool) -> Value {
    json!({
        "model": MODEL,
        "message": {"role": "assistant", "content": "", "tool_calls": tool_calls},
        "done_reason": "tool_calls",
        "done": done,
        "prompt_eval_count": 10,
        "eval_count": 5,
    })
}

/// `toolCallChunk()`.
pub fn tool_call_chunk(id: &str, name: &str, arguments: Value, index: Option<u64>) -> Value {
    let mut function = json!({"name": name, "arguments": arguments});
    if let Some(index) = index {
        function["index"] = index.into();
    }
    json!({"id": id, "function": function})
}

/// `collectStreamEvents()`.
pub async fn collect_stream_events(agent: impl Agent) -> Result<Vec<StreamEvent>, Error> {
    common::streaming::collect_stream_events(agent, "ollama").await
}

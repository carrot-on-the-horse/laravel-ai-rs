//! Port of tests/Feature/Providers/Bedrock/BedrockHelpers.php, plus app setup.
//!
//! PHP fakes the AWS SDK client with a `MockHandler`; here the Bedrock REST endpoints are faked
//! with `client::fake()`. A Converse result is the JSON body of the fake response, a stream is
//! an `application/vnd.amazon.eventstream` body, and the command PHP inspects is the request:
//! its JSON body, with the model ID taken from the URL.

#![allow(dead_code)]

use std::sync::Arc;

use laravel::http::client::{self, FakeResponse, Request};
use laravel::stream::TryStreamExt;
use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::gateway::bedrock::BedrockGateway;
use laravel_ai_rs::gateway::text_loop::{LoopInput, TextGenerationLoop};
use laravel_ai_rs::manager::AiManager;
use laravel_ai_rs::providers::Provider;
use laravel_ai_rs::responses::TextResponse;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::Error;
use serde_json::{Value, json};

pub const MODEL: &str = "anthropic.claude-opus-4-7-v1:0";

/// The app with the `bedrock` provider of `bedrockProvider()`: no credentials at all.
pub fn app() -> Application {
    crate::common::configure()
        .with_config(|config, _| {
            let settings = config.section_mut::<AiConfig>().provider_mut("bedrock");
            settings.insert("driver".into(), "bedrock".into());
            settings.insert("region".into(), "us-east-1".into());
            settings.insert("key".into(), Value::Null);
            settings.insert("use_default_credential_provider".into(), false.into());
        })
        .create()
}

/// `bedrockProvider()`.
pub fn provider() -> Arc<Provider> {
    AiManager::current().text_provider("bedrock").unwrap()
}

/// A loop input for `bedrockProvider()` and the model.
pub fn input(model: &str) -> LoopInput {
    LoopInput::new(provider(), model)
}

/// `(new TextGenerationLoop($gateway))->generate(...)`.
pub async fn generate(input: LoopInput) -> Result<TextResponse, Error> {
    TextGenerationLoop::new(Arc::new(BedrockGateway::new())).generate(input).await
}

/// `iterator_to_array((new TextGenerationLoop($gateway))->stream('inv-1', ...))`.
pub async fn stream(input: LoopInput) -> Result<Vec<StreamEvent>, Error> {
    TextGenerationLoop::new(Arc::new(BedrockGateway::new())).stream("inv-1".into(), input).try_collect().await
}

/// A request's JSON body (the command's parameters, minus the model ID).
pub fn body(request: &Request) -> Value {
    request.json().unwrap_or_default()
}

/// The `modelId` of a request: the URL's `/model/{modelId}/...` segment, decoded.
pub fn model_id(request: &Request) -> String {
    let url = request.url();
    let segment = url.split("/model/").nth(1).and_then(|rest| rest.split('/').next()).unwrap_or_default();
    let bytes = segment.as_bytes();
    let mut decoded = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            decoded.push(u8::from_str_radix(&segment[i + 1..i + 3], 16).unwrap());
            i += 3;
        } else {
            decoded.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(decoded).unwrap()
}

/// `fakeBedrockConverse()` / an `InvokeModel` body: a JSON response.
pub fn result(result: Value) -> FakeResponse {
    client::response().json(result)
}

/// A Converse result with a single text block.
pub fn text_result(text: &str, input_tokens: u64, output_tokens: u64) -> FakeResponse {
    result(json!({
        "output": {"message": {"content": [{"text": text}]}},
        "usage": {"inputTokens": input_tokens, "outputTokens": output_tokens},
        "stopReason": "end_turn",
    }))
}

/// CRC-32 (IEEE).
fn crc32(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    for byte in data {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = if crc & 1 == 1 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    !crc
}

fn string_header(name: &str, value: &str) -> Vec<u8> {
    let mut header = vec![name.len() as u8];
    header.extend_from_slice(name.as_bytes());
    header.push(7);
    header.extend_from_slice(&(value.len() as u16).to_be_bytes());
    header.extend_from_slice(value.as_bytes());
    header
}

/// One event stream message for an SDK-shaped event (`{"contentBlockDelta": {...}}`).
pub fn frame(event: &Value) -> Vec<u8> {
    let (kind, payload) = event.as_object().unwrap().iter().next().unwrap();
    let mut headers = string_header(":event-type", kind);
    headers.extend(string_header(":content-type", "application/json"));
    headers.extend(string_header(":message-type", "event"));
    let payload = serde_json::to_vec(payload).unwrap();

    let total = (16 + headers.len() + payload.len()) as u32;
    let mut message = total.to_be_bytes().to_vec();
    message.extend_from_slice(&(headers.len() as u32).to_be_bytes());
    message.extend_from_slice(&crc32(&message).to_be_bytes());
    message.extend(headers);
    message.extend(payload);
    message.extend_from_slice(&crc32(&message).to_be_bytes());
    message
}

/// `fakeBedrockStream()`: a ConverseStream response carrying the events.
pub fn stream_result(events: &[Value]) -> FakeResponse {
    client::response().header("Content-Type", "application/vnd.amazon.eventstream").body(events.iter().flat_map(frame).collect::<Vec<u8>>())
}

/// `contentBlockStart()`.
pub fn content_block_start(index: u64, start: Option<Value>) -> Value {
    let mut payload = json!({"contentBlockIndex": index});
    if let Some(start) = start {
        payload["start"] = start;
    }
    json!({"contentBlockStart": payload})
}

/// `contentBlockDelta()`.
pub fn content_block_delta(index: u64, delta: Value) -> Value {
    json!({"contentBlockDelta": {"contentBlockIndex": index, "delta": delta}})
}

/// `contentBlockStop()`.
pub fn content_block_stop(index: u64) -> Value {
    json!({"contentBlockStop": {"contentBlockIndex": index}})
}

/// `messageStop()`.
pub fn message_stop(stop_reason: &str) -> Value {
    json!({"messageStop": {"stopReason": stop_reason}})
}

/// `mockBedrockException()`: an AWS error response.
pub fn exception(code: &str, status: u16, message: &str) -> FakeResponse {
    client::response().status(status).header("x-amzn-ErrorType", &format!("{code}:http://internal.amazon.com/coral/com.amazon.bedrock/")).json(json!({"message": message}))
}

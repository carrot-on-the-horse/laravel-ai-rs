//! Streaming Converse steps (PHP's `BedrockTextGateway::processTextStream()`).

use std::collections::BTreeMap;

use laravel::stream::{BoxStream, StreamExt, TryStreamExt, try_stream};
use serde_json::{Map, Value, json};

use super::eventstream::Decoder;
use super::{STRUCTURED_OUTPUT_TOOL, extract_usage, finish_reason, model_request, send_streamed};
use crate::gateway::{StepRequest, StepResponse, decode_structured_output};
use crate::responses::data::{FinishReason, Meta, TextUsage, ToolCall};
use crate::streaming::events::{self, event_id, now};
use crate::streaming::{StepItem, StreamEvent};
use crate::Error;

pub(super) fn stream_step(invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
    try_stream! {
        let body = super::request::build_step_body(&request).await?;
        let provider = request.provider.clone();
        let http = model_request(&provider, &request.model, "converse-stream", &body, request.timeout, "application/vnd.amazon.eventstream").await?;
        let response = send_streamed(&provider, http).await?;

        let structured = request.schema.as_ref().is_some_and(|s| !s.is_empty());
        let mut processor = Processor::new(invocation_id, provider.name().to_string(), request.model.clone(), structured);
        yield StepItem::Event(processor.stream_start());

        let mut decoder = Decoder::default();
        let mut chunks = response.chunks();
        while let Some(chunk) = chunks.try_next().await.map_err(Error::Request)? {
            for event in decoder.push(&chunk, provider.name())? {
                for event in processor.handle(&event) {
                    yield StepItem::Event(event);
                }
            }
        }

        let (events, step) = processor.finish();
        for event in events {
            yield StepItem::Event(event);
        }
        yield StepItem::Finished(Some(step));
    }
    .boxed()
}

/// A tool call whose input is still arriving.
struct PendingCall {
    id: String,
    name: String,
    input: String,
}

struct Processor {
    invocation_id: String,
    provider: String,
    model: String,
    structured: bool,
    message_id: String,
    usage: TextUsage,
    assistant_text: String,
    pending_calls: BTreeMap<i64, PendingCall>,
    incomplete_calls: Vec<(StreamEvent, String)>,
    tool_calls: Vec<ToolCall>,
    structured_output: Option<String>,
    current_block_index: i64,
    current_block_type: &'static str,
    response_content: BTreeMap<i64, Value>,
    reasoning_id: String,
    text_id: String,
    current_text: String,
    current_reasoning_text: String,
    current_reasoning_signature: String,
    current_reasoning_redacted: String,
    has_reasoning_blocks: bool,
    stop_reason: String,
}

impl Processor {
    fn new(invocation_id: String, provider: String, model: String, structured: bool) -> Self {
        Self {
            invocation_id,
            provider,
            model,
            structured,
            message_id: event_id(),
            usage: TextUsage::default(),
            assistant_text: String::new(),
            pending_calls: BTreeMap::new(),
            incomplete_calls: Vec::new(),
            tool_calls: Vec::new(),
            structured_output: None,
            current_block_index: 0,
            current_block_type: "",
            response_content: BTreeMap::new(),
            reasoning_id: String::new(),
            text_id: String::new(),
            current_text: String::new(),
            current_reasoning_text: String::new(),
            current_reasoning_signature: String::new(),
            current_reasoning_redacted: String::new(),
            has_reasoning_blocks: false,
            stop_reason: "stop".into(),
        }
    }

    fn inv(&self) -> Option<String> {
        Some(self.invocation_id.clone())
    }

    fn stream_start(&self) -> StreamEvent {
        events::StreamStart {
            id: event_id(),
            invocation_id: self.inv(),
            provider: self.provider.clone(),
            model: self.model.clone(),
            metadata: None,
            timestamp: now(),
        }
        .into()
    }

    fn reasoning_start(&mut self, out: &mut Vec<StreamEvent>) {
        self.current_block_type = "reasoning";
        self.has_reasoning_blocks = true;
        if self.reasoning_id.is_empty() {
            self.reasoning_id = event_id();
            out.push(events::ReasoningStart { id: event_id(), invocation_id: self.inv(), reasoning_id: self.reasoning_id.clone(), timestamp: now() }.into());
        }
    }

    fn handle(&mut self, event: &Value) -> Vec<StreamEvent> {
        let mut out = Vec::new();
        let filled = |value: Option<&Value>| value.and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_string);

        if let Some(start) = event.get("contentBlockStart") {
            self.current_block_index = start.get("contentBlockIndex").and_then(Value::as_i64).unwrap_or(0);
            let tool_use = start.pointer("/start/toolUse");
            self.current_block_type = if tool_use.is_some() { "toolUse" } else { "" };
            if let Some(tool_use) = tool_use {
                let call = PendingCall {
                    id: tool_use.get("toolUseId").and_then(Value::as_str).unwrap_or_default().to_string(),
                    name: tool_use.get("name").and_then(Value::as_str).unwrap_or_default().to_string(),
                    input: String::new(),
                };
                if !call.id.is_empty() && !call.name.is_empty() {
                    out.push(
                        events::ToolInputStart { id: event_id(), invocation_id: self.inv(), tool_id: call.id.clone(), tool_name: call.name.clone(), timestamp: now() }
                            .into(),
                    );
                }
                self.pending_calls.insert(self.current_block_index, call);
            }
            return out;
        }

        if let Some(block) = event.get("contentBlockDelta") {
            let index = block.get("contentBlockIndex").and_then(Value::as_i64).unwrap_or(self.current_block_index);
            let delta = block.get("delta").cloned().unwrap_or_default();

            if let Some(text) = delta.get("text") {
                self.current_block_type = "text";
                let text = text.as_str().unwrap_or_default();
                if !text.is_empty() {
                    if self.text_id.is_empty() {
                        self.text_id = event_id();
                        out.push(events::TextStart { id: event_id(), invocation_id: self.inv(), message_id: self.text_id.clone(), timestamp: now() }.into());
                    }
                    self.assistant_text.push_str(text);
                    self.current_text.push_str(text);
                    out.push(
                        events::TextDelta { id: event_id(), invocation_id: self.inv(), message_id: self.text_id.clone(), delta: text.into(), timestamp: now() }
                            .into(),
                    );
                }
            } else if let Some(text) = filled(delta.pointer("/reasoningContent/text")) {
                self.reasoning_start(&mut out);
                self.current_reasoning_text.push_str(&text);
                out.push(
                    events::ReasoningDelta {
                        id: event_id(),
                        invocation_id: self.inv(),
                        reasoning_id: self.reasoning_id.clone(),
                        delta: text,
                        summary: None,
                        timestamp: now(),
                    }
                    .into(),
                );
            } else if let Some(signature) = filled(delta.pointer("/reasoningContent/signature")) {
                self.reasoning_start(&mut out);
                self.current_reasoning_signature.push_str(&signature);
            } else if let Some(redacted) = filled(delta.pointer("/reasoningContent/redactedContent")) {
                self.reasoning_start(&mut out);
                self.current_reasoning_redacted.push_str(&redacted);
            } else if let (Some(input), true) = (delta.pointer("/toolUse/input").and_then(Value::as_str), self.pending_calls.contains_key(&index)) {
                let invocation_id = self.inv();
                let call = self.pending_calls.get_mut(&index).unwrap();
                call.input.push_str(input);
                if !input.is_empty() && !call.id.is_empty() && !call.name.is_empty() {
                    out.push(events::ToolInputDelta { id: event_id(), invocation_id, tool_id: call.id.clone(), delta: input.into(), timestamp: now() }.into());
                }
            }
            return out;
        }

        if let Some(stop) = event.get("contentBlockStop") {
            let index = stop.get("contentBlockIndex").and_then(Value::as_i64).unwrap_or(self.current_block_index);

            match self.current_block_type {
                "reasoning" => {
                    let block = if !self.current_reasoning_redacted.is_empty() {
                        json!({"reasoningContent": {"redactedContent": std::mem::take(&mut self.current_reasoning_redacted)}})
                    } else {
                        let mut text = Map::new();
                        text.insert("text".into(), std::mem::take(&mut self.current_reasoning_text).into());
                        if !self.current_reasoning_signature.is_empty() {
                            text.insert("signature".into(), self.current_reasoning_signature.clone().into());
                        }
                        json!({"reasoningContent": {"reasoningText": text}})
                    };
                    self.response_content.insert(index, block);
                    out.push(
                        events::ReasoningEnd {
                            id: event_id(),
                            invocation_id: self.inv(),
                            reasoning_id: std::mem::take(&mut self.reasoning_id),
                            summary: None,
                            timestamp: now(),
                        }
                        .into(),
                    );
                    self.current_reasoning_text.clear();
                    self.current_reasoning_signature.clear();
                    self.current_reasoning_redacted.clear();
                }
                "text" => {
                    self.response_content.insert(index, json!({"text": std::mem::take(&mut self.current_text)}));
                    if !self.text_id.is_empty() {
                        out.push(events::TextEnd { id: event_id(), invocation_id: self.inv(), message_id: std::mem::take(&mut self.text_id), timestamp: now() }.into());
                    }
                }
                "toolUse" => {
                    if let Some(pending) = self.pending_calls.remove(&index) {
                        let arguments = serde_json::from_str::<Value>(if pending.input.is_empty() { "{}" } else { &pending.input })
                            .ok()
                            .and_then(|v| v.as_object().cloned())
                            .unwrap_or_default();

                        if self.structured && pending.name == STRUCTURED_OUTPUT_TOOL {
                            self.structured_output = Some(Value::Object(arguments).to_string());
                        } else {
                            let tool_call = ToolCall::new(pending.id.clone(), pending.name.clone(), arguments.clone());
                            self.tool_calls.push(tool_call.clone());
                            self.response_content
                                .insert(index, json!({"toolUse": {"toolUseId": tool_call.id, "name": tool_call.name, "input": Value::Object(arguments)}}));
                            let event: StreamEvent = events::ToolCall { id: event_id(), invocation_id: self.inv(), tool_call, timestamp: now() }.into();
                            if is_complete_tool_input(&pending.input) {
                                out.push(event);
                            } else {
                                self.incomplete_calls.push((event, pending.input));
                            }
                        }
                    }
                }
                _ => {}
            }

            self.current_block_type = "";
            return out;
        }

        if let Some(stop) = event.get("messageStop") {
            self.stop_reason = stop.get("stopReason").and_then(Value::as_str).unwrap_or("stop").to_string();
            return out;
        }

        if let Some(metadata) = event.get("metadata").filter(|m| m.get("usage").is_some()) {
            self.usage = self.usage.add(&extract_usage(metadata));
        }

        out
    }

    fn finish(mut self) -> (Vec<StreamEvent>, StepResponse) {
        let mut out = Vec::new();

        if let Some(output) = &self.structured_output {
            out.push(events::TextDelta { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), delta: output.clone(), timestamp: now() }.into());
        }

        let mut finish = finish_reason(&self.stop_reason);
        if self.tool_calls.is_empty() && self.structured && finish == FinishReason::ToolCalls {
            finish = FinishReason::Stop;
        }

        for (event, input) in std::mem::take(&mut self.incomplete_calls) {
            if !(finish == FinishReason::Length && !is_complete_tool_input(&input)) {
                out.push(event);
            }
        }

        let mut replay_blocks: Vec<Value> = std::mem::take(&mut self.response_content).into_values().collect();
        if !self.has_reasoning_blocks {
            replay_blocks.retain(|block| block.get("text").is_none_or(|text| text.as_str() != Some("")));
        }

        let step = StepResponse {
            structured: self.structured_output.as_deref().map(|output| decode_structured_output(Some(output))),
            replay_blocks,
            ..StepResponse::new(self.assistant_text, self.tool_calls, finish, self.usage, Meta::new(&self.provider, &self.model))
        };
        (out, step)
    }
}

/// PHP's `StreamsToolInput::isCompleteToolInput()`.
fn is_complete_tool_input(input: &str) -> bool {
    input.is_empty() || serde_json::from_str::<serde::de::IgnoredAny>(input).is_ok()
}

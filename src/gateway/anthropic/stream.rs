//! Streaming Messages API steps (PHP's Anthropic `HandlesTextStreaming::processTextStream()`).

use std::sync::Arc;

use laravel::stream::{BoxStream, StreamExt, TryStreamExt, try_stream};
use serde_json::{Map, Value};

use super::AnthropicGateway;
use super::request;
use super::response::{build_step_response, extract_finish_reason, extract_usage, is_provider_tool_result_block, is_tool_block, text_separator};
use crate::gateway::http::{FailoverErrors, with_error_handling_streamed};
use crate::gateway::{StepRequest, StepResponse};
use crate::messages::Message;
use crate::providers::Provider;
use crate::responses::data::{FinishReason, TextUsage, ToolCall, UrlCitation};
use crate::streaming::events::{self, event_id, now};
use crate::streaming::sse::json_events;
use crate::streaming::{StepItem, StreamEvent};
use crate::Error;

/// Stream one step, classifying failures with `gateway`'s hooks (Laravel Cloud reuses this).
pub(crate) fn stream_step<G: FailoverErrors + Clone + Send + Sync + 'static>(
    gateway: Arc<G>,
    invocation_id: String,
    request: StepRequest,
) -> BoxStream<'static, Result<StepItem, Error>> {
    try_stream! {
        let body = request::build_body(&request).await?;
        let mut body = request::with_eager_input_streaming(request::with_container(body, &request.context));
        body.insert("stream".into(), true.into());

        let provider = request.provider.clone();
        let http = AnthropicGateway::client(&provider, request.timeout).post("messages").json(&body);
        let response = with_error_handling_streamed(gateway.as_ref(), provider.name(), http).await?;

        let mut processor = Processor::new(invocation_id, provider, request.model.clone(), &paused_content(&request.messages));
        let mut data = json_events(response);
        while let Some(event) = data.try_next().await? {
            let (events, done) = processor.handle(&event);
            for event in events {
                yield StepItem::Event(event);
            }
            if done {
                break;
            }
        }
        let (events, step) = processor.finish();
        for event in events {
            yield StepItem::Event(event);
        }
        yield StepItem::Finished(step);
    }
    .boxed()
}

/// The replay blocks of the trailing assistant messages: a turn resumed after `pause_turn`.
fn paused_content(messages: &[Message]) -> Vec<Value> {
    let trailing: Vec<&Message> = messages.iter().rev().take_while(|m| matches!(m, Message::Assistant(_))).collect();
    trailing
        .into_iter()
        .rev()
        .flat_map(|m| match m {
            Message::Assistant(a) => a.replay_blocks.clone(),
            _ => Vec::new(),
        })
        .collect()
}

struct PendingCall {
    id: String,
    name: String,
    arguments: String,
}

struct Processor {
    invocation_id: String,
    provider: Arc<Provider>,
    model: String,
    message_id: String,
    reasoning_id: String,
    stream_start_emitted: bool,
    text_start_emitted: bool,
    reasoning_start_emitted: bool,
    current_block_type: String,
    current_block_index: i64,
    current_block_text: String,
    current_thinking_text: String,
    current_signature: String,
    current_server_tool_input: String,
    pending_calls: Vec<PendingCall>,
    incomplete_calls: Vec<(StreamEvent, String)>,
    response_content: Vec<(i64, Value)>,
    after_tool: bool,
    last_text_delta: String,
    message_usage: Map<String, Value>,
    usage: Option<TextUsage>,
    stop_reason: String,
    container: Option<String>,
    cited_urls: Vec<String>,
    failed: bool,
}

impl Processor {
    fn new(invocation_id: String, provider: Arc<Provider>, model: String, paused: &[Value]) -> Self {
        let mut processor = Self {
            invocation_id,
            provider,
            model,
            message_id: event_id(),
            reasoning_id: String::new(),
            stream_start_emitted: false,
            text_start_emitted: false,
            reasoning_start_emitted: false,
            current_block_type: String::new(),
            current_block_index: -1,
            current_block_text: String::new(),
            current_thinking_text: String::new(),
            current_signature: String::new(),
            current_server_tool_input: String::new(),
            pending_calls: Vec::new(),
            incomplete_calls: Vec::new(),
            response_content: Vec::new(),
            after_tool: false,
            last_text_delta: String::new(),
            message_usage: Map::new(),
            usage: None,
            stop_reason: String::new(),
            container: None,
            cited_urls: Vec::new(),
            failed: false,
        };
        // A turn resumed after pause_turn picks up where the paused content ended.
        for block in paused {
            let ty = block.get("type").and_then(Value::as_str).unwrap_or_default();
            let text = block.get("text").and_then(Value::as_str).unwrap_or_default();
            if ty == "text" && !text.is_empty() {
                processor.last_text_delta = text.to_string();
                processor.after_tool = false;
            } else if is_tool_block(ty) {
                processor.after_tool = true;
            }
        }
        processor
    }

    fn inv(&self) -> Option<String> {
        Some(self.invocation_id.clone())
    }

    fn content_index(&self, index: i64) -> Option<usize> {
        self.response_content.iter().position(|(i, _)| *i == index)
    }

    fn block_mut(&mut self, index: i64) -> Option<&mut Map<String, Value>> {
        let position = self.content_index(index)?;
        self.response_content[position].1.as_object_mut()
    }

    fn text_start(&mut self, out: &mut Vec<StreamEvent>) {
        if self.text_start_emitted {
            return;
        }
        self.text_start_emitted = true;
        out.push(events::TextStart { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), timestamp: now() }.into());
    }

    fn reasoning_start(&mut self, out: &mut Vec<StreamEvent>) {
        if self.reasoning_start_emitted {
            return;
        }
        self.reasoning_start_emitted = true;
        self.reasoning_id = event_id();
        out.push(
            events::ReasoningStart { id: event_id(), invocation_id: self.inv(), reasoning_id: self.reasoning_id.clone(), timestamp: now() }.into(),
        );
    }

    fn citation(&mut self, citation: UrlCitation, out: &mut Vec<StreamEvent>) {
        if self.cited_urls.contains(&citation.url) {
            return;
        }
        self.cited_urls.push(citation.url.clone());
        out.push(events::Citation { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), citation, timestamp: now() }.into());
    }

    fn provider_tool_event(&self, item_id: &str, kind: &str, data: Value, status: &str) -> StreamEvent {
        events::ProviderToolEvent {
            id: event_id(),
            invocation_id: self.inv(),
            item_id: item_id.to_string(),
            kind: kind.to_string(),
            data,
            status: status.to_string(),
            provider: self.provider.name().to_string(),
            timestamp: now(),
        }
        .into()
    }

    fn handle(&mut self, data: &Value) -> (Vec<StreamEvent>, bool) {
        let ty = data.get("type").and_then(Value::as_str).unwrap_or_default();
        let mut out = Vec::new();

        match ty {
            "error" => {
                let usage = self.usage.or_else(|| {
                    (!self.message_usage.is_empty()).then(|| extract_usage(Some(&Value::Object(self.message_usage.clone()))))
                });
                out.push(
                    events::Error {
                        id: event_id(),
                        invocation_id: self.inv(),
                        kind: data.pointer("/error/type").and_then(Value::as_str).unwrap_or("unknown_error").to_string(),
                        message: data.pointer("/error/message").and_then(Value::as_str).unwrap_or("Unknown error").to_string(),
                        recoverable: false,
                        metadata: None,
                        usage,
                        timestamp: now(),
                    }
                    .into(),
                );
                self.failed = true;
                return (out, true);
            }
            "message_start" if !self.stream_start_emitted => {
                self.stream_start_emitted = true;
                self.message_usage = data.pointer("/message/usage").and_then(Value::as_object).cloned().unwrap_or_default();
                out.push(
                    events::StreamStart {
                        id: event_id(),
                        invocation_id: self.inv(),
                        provider: self.provider.name().to_string(),
                        model: data.pointer("/message/model").and_then(Value::as_str).unwrap_or(&self.model).to_string(),
                        metadata: None,
                        timestamp: now(),
                    }
                    .into(),
                );
            }
            "content_block_start" => self.content_block_start(data, &mut out),
            "content_block_delta" => self.content_block_delta(data, &mut out),
            "content_block_stop" => self.content_block_stop(data, &mut out),
            "message_delta" => {
                self.stop_reason = data.pointer("/delta/stop_reason").and_then(Value::as_str).unwrap_or_default().to_string();
                if let Some(id) = data.pointer("/delta/container/id").and_then(Value::as_str) {
                    self.container = Some(id.to_string());
                }
                // Usage on message_delta is cumulative for the whole message.
                let mut usage = self.message_usage.clone();
                if let Some(Value::Object(delta)) = data.get("usage") {
                    usage.extend(delta.clone());
                }
                self.usage = Some(extract_usage(Some(&Value::Object(usage))));
            }
            _ => {}
        }

        (out, false)
    }

    fn content_block_start(&mut self, data: &Value, out: &mut Vec<StreamEvent>) {
        let block = data.get("content_block").cloned().unwrap_or_default();
        let block_type = block.get("type").and_then(Value::as_str).unwrap_or_default().to_string();
        let index = data.get("index").and_then(Value::as_i64).unwrap_or(self.response_content.len() as i64);
        self.current_block_type = block_type.clone();
        self.current_block_index = index;

        if is_tool_block(&block_type) {
            self.after_tool = true;
        }

        match block_type.as_str() {
            "text" => {
                self.current_block_text.clear();
                self.text_start(out);
            }
            "thinking" => {
                self.current_thinking_text.clear();
                self.current_signature.clear();
                self.reasoning_start(out);
            }
            "tool_use" => {
                let call = PendingCall {
                    id: block.get("id").and_then(Value::as_str).unwrap_or_default().to_string(),
                    name: block.get("name").and_then(Value::as_str).unwrap_or_default().to_string(),
                    arguments: String::new(),
                };
                if !call.id.is_empty() && !call.name.is_empty() {
                    out.push(
                        events::ToolInputStart {
                            id: event_id(),
                            invocation_id: self.inv(),
                            tool_id: call.id.clone(),
                            tool_name: call.name.clone(),
                            timestamp: now(),
                        }
                        .into(),
                    );
                }
                self.pending_calls.push(call);
            }
            "server_tool_use" => {
                self.current_server_tool_input.clear();
                let id = block.get("id").and_then(Value::as_str).unwrap_or_default().to_string();
                out.push(self.provider_tool_event(&id, &block_type, block.clone(), "started"));
            }
            ty if is_provider_tool_result_block(ty) => {
                let result = block.get("content").cloned().unwrap_or_default();
                if ty == "web_fetch_tool_result"
                    && result.get("type").and_then(Value::as_str) == Some("web_fetch_result")
                    && let Some(url) = result.get("url").and_then(Value::as_str).filter(|u| !u.is_empty())
                {
                    self.citation(UrlCitation::new(url, result.pointer("/content/title").and_then(Value::as_str)), out);
                }
                let id = block.get("tool_use_id").or_else(|| block.get("id")).and_then(Value::as_str).unwrap_or_default().to_string();
                out.push(self.provider_tool_event(&id, ty, block.clone(), "result_received"));
            }
            _ => {}
        }

        // Track content blocks for tool loop replay.
        if let Some(block) = data.get("content_block") {
            match self.content_index(index) {
                Some(position) => self.response_content[position].1 = block.clone(),
                None => self.response_content.push((index, block.clone())),
            }
        }
    }

    fn content_block_delta(&mut self, data: &Value, out: &mut Vec<StreamEvent>) {
        let delta = data.get("delta").cloned().unwrap_or_default();
        let string = |key: &str| match delta.get(key) {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Null) | None => String::new(),
            Some(other) => other.to_string(),
        };

        match delta.get("type").and_then(Value::as_str).unwrap_or_default() {
            "text_delta" => {
                let text = string("text");
                if text.is_empty() {
                    return;
                }
                let separator = if self.after_tool && !self.last_text_delta.is_empty() { text_separator(&self.last_text_delta, &text) } else { "" };
                self.after_tool = false;
                self.last_text_delta = text.clone();
                self.text_start(out);
                self.current_block_text.push_str(&text);
                out.push(
                    events::TextDelta {
                        id: event_id(),
                        invocation_id: self.inv(),
                        message_id: self.message_id.clone(),
                        delta: format!("{separator}{text}"),
                        timestamp: now(),
                    }
                    .into(),
                );
            }
            "thinking_delta" => {
                let thinking = string("thinking");
                if thinking.is_empty() {
                    return;
                }
                self.reasoning_start(out);
                self.current_thinking_text.push_str(&thinking);
                out.push(
                    events::ReasoningDelta {
                        id: event_id(),
                        invocation_id: self.inv(),
                        reasoning_id: self.reasoning_id.clone(),
                        delta: thinking,
                        summary: None,
                        timestamp: now(),
                    }
                    .into(),
                );
            }
            "signature_delta" => self.current_signature.push_str(&string("signature")),
            "citations_delta" if self.current_block_type == "text" => {
                if let Some(citation) = delta.get("citation").filter(|c| c.get("type").and_then(Value::as_str) == Some("web_search_result_location")) {
                    self.citation(
                        UrlCitation::new(
                            citation.get("url").and_then(Value::as_str).unwrap_or_default(),
                            citation.get("title").and_then(Value::as_str),
                        ),
                        out,
                    );
                }
            }
            "input_json_delta" => {
                let partial = string("partial_json");
                if self.current_block_type == "tool_use"
                    && let Some(call) = self.pending_calls.last_mut()
                {
                    call.arguments.push_str(&partial);
                    if !partial.is_empty() && !call.id.is_empty() && !call.name.is_empty() {
                        let tool_id = call.id.clone();
                        out.push(events::ToolInputDelta { id: event_id(), invocation_id: self.inv(), tool_id, delta: partial, timestamp: now() }.into());
                    }
                } else if self.current_block_type == "server_tool_use" {
                    self.current_server_tool_input.push_str(&partial);
                }
            }
            _ => {}
        }
    }

    fn content_block_stop(&mut self, data: &Value, out: &mut Vec<StreamEvent>) {
        match self.current_block_type.as_str() {
            "text" => {
                // The block closes, the message does not: Anthropic opens a text block per
                // citable span, so the replay content keeps them apart while the stream reports
                // the step as one message.
                let (index, text) = (self.current_block_index, self.current_block_text.clone());
                if let Some(block) = self.block_mut(index) {
                    block.insert("text".into(), text.into());
                }
            }
            "thinking" if self.reasoning_start_emitted => {
                let (index, thinking, signature) = (self.current_block_index, self.current_thinking_text.clone(), self.current_signature.clone());
                if let Some(block) = self.block_mut(index) {
                    block.insert("thinking".into(), thinking.into());
                    block.insert("signature".into(), signature.into());
                }
                out.push(
                    events::ReasoningEnd {
                        id: event_id(),
                        invocation_id: self.inv(),
                        reasoning_id: self.reasoning_id.clone(),
                        summary: None,
                        timestamp: now(),
                    }.into(),
                );
                self.reasoning_start_emitted = false;
                self.reasoning_id.clear();
            }
            "tool_use" if !self.pending_calls.is_empty() => {
                let tool_index = self.pending_calls.len() as i64 - 1;
                let call = self.pending_calls.last().expect("a pending call");
                let source = if call.arguments.is_empty() { "{}" } else { call.arguments.as_str() };
                let arguments = serde_json::from_str::<Value>(source).ok().and_then(|v| v.as_object().cloned()).unwrap_or_default();
                let (id, name, raw) = (call.id.clone(), call.name.clone(), call.arguments.clone());

                let index = data.get("index").and_then(Value::as_i64).unwrap_or(tool_index);
                if let Some(block) = self.block_mut(index) {
                    block.insert("input".into(), Value::Object(arguments.clone()));
                }

                let event: StreamEvent =
                    events::ToolCall { id: event_id(), invocation_id: self.inv(), tool_call: ToolCall::new(&id, name, arguments).with_result_id(&id), timestamp: now() }
                        .into();
                if is_complete_tool_input(&raw) {
                    out.push(event);
                } else {
                    self.incomplete_calls.push((event, raw));
                }
            }
            "server_tool_use" => {
                let index = data.get("index").and_then(Value::as_i64).unwrap_or(self.response_content.len() as i64 - 1);
                let input = self.current_server_tool_input.clone();
                if !input.is_empty()
                    && let Some(block) = self.block_mut(index)
                {
                    let parsed = serde_json::from_str::<Value>(&input).ok().filter(|v| !v.is_null()).unwrap_or_else(|| Value::Array(Vec::new()));
                    block.insert("input".into(), parsed);
                }
                let block = self.content_index(index).map(|p| self.response_content[p].1.clone()).unwrap_or_else(|| Value::Array(Vec::new()));
                let id = block.get("id").and_then(Value::as_str).unwrap_or_default().to_string();
                out.push(self.provider_tool_event(&id, "server_tool_use", block, "completed"));
            }
            _ => {}
        }
        self.current_block_type.clear();
    }

    /// The closing events and the step's response; `None` when the stream reported an error.
    fn finish(self) -> (Vec<StreamEvent>, Option<StepResponse>) {
        let mut out = Vec::new();
        if self.failed {
            return (out, None);
        }
        // Closed once the step is over rather than once per block, so the step is one message.
        if self.text_start_emitted {
            out.push(events::TextEnd { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), timestamp: now() }.into());
        }

        let finish_reason = extract_finish_reason(&self.stop_reason);
        for (event, input) in self.incomplete_calls {
            if !(finish_reason == FinishReason::Length && !is_complete_tool_input(&input)) {
                out.push(event);
            }
        }

        let step = build_step_response(
            self.response_content.into_iter().map(|(_, block)| block).collect(),
            &self.provider,
            &self.model,
            self.usage.unwrap_or_else(|| TextUsage::new(0, 0)),
            finish_reason,
            false,
            self.container,
        );
        (out, Some(step))
    }
}

/// PHP's `StreamsToolInput::isCompleteToolInput()`.
fn is_complete_tool_input(input: &str) -> bool {
    input.is_empty() || serde_json::from_str::<serde::de::IgnoredAny>(input).is_ok()
}

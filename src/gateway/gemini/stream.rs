//! Streaming interaction steps (PHP's Gemini `HandlesTextStreaming::processTextStream()`).

use std::sync::Arc;

use laravel::stream::{BoxStream, StreamExt, TryStreamExt, try_stream};
use serde_json::{Map, Value, json};

use super::response::{
    continuation_token, decode_arguments, extract_citations, extract_finish_reason, extract_provider_tool_calls, extract_reasoning,
    extract_text, extract_usage, function_call_steps, map_tool_calls, provider_tool_kind, replayable_steps, thought_signature,
};
use super::{GeminiGateway, request};
use crate::gateway::http::with_error_handling_streamed;
use crate::gateway::{StepRequest, StepResponse};
use crate::providers::Provider;
use crate::responses::data::{FinishReason, Meta, TextUsage};
use crate::streaming::events::{self, event_id, now};
use crate::streaming::sse::json_events;
use crate::streaming::{StepItem, StreamEvent};
use crate::Error;

pub(super) fn stream_step(gateway: Arc<GeminiGateway>, invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
    try_stream! {
        let mut body = request::build_step_body(&request).await?;
        let stored = request::stores_interaction(&body);
        body.insert("stream".into(), true.into());

        let provider = request.provider.clone();
        let http = GeminiGateway::client(&provider, request.timeout).post("interactions?alt=sse").json(&body);
        let response = with_error_handling_streamed(gateway.as_ref(), provider.name(), http).await?;

        let mut processor = Processor::new(invocation_id, provider, request.model.clone(), stored);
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

struct Processor {
    invocation_id: String,
    provider: Arc<Provider>,
    model: String,
    stored: bool,
    message_id: String,
    reasoning_id: String,
    stream_start_emitted: bool,
    text_start_emitted: bool,
    in_reasoning: bool,
    current_text: String,
    /// The steps by stream index, in the order they first appeared.
    steps: Vec<(i64, Map<String, Value>)>,
    partial_arguments: Vec<(i64, String)>,
    final_data: Value,
    failed: bool,
}

impl Processor {
    fn new(invocation_id: String, provider: Arc<Provider>, model: String, stored: bool) -> Self {
        Self {
            invocation_id,
            provider,
            model,
            stored,
            message_id: event_id(),
            reasoning_id: String::new(),
            stream_start_emitted: false,
            text_start_emitted: false,
            in_reasoning: false,
            current_text: String::new(),
            steps: Vec::new(),
            partial_arguments: Vec::new(),
            final_data: Value::Object(Map::new()),
            failed: false,
        }
    }

    fn inv(&self) -> Option<String> {
        Some(self.invocation_id.clone())
    }

    fn step(&mut self, index: i64) -> &mut Map<String, Value> {
        let position = match self.steps.iter().position(|(i, _)| *i == index) {
            Some(position) => position,
            None => {
                self.steps.push((index, Map::new()));
                self.steps.len() - 1
            }
        };
        &mut self.steps[position].1
    }

    fn step_str(&mut self, index: i64, key: &str) -> Option<String> {
        self.step(index).get(key).and_then(Value::as_str).map(str::to_string)
    }

    /// Append streamed text to the step at the given index.
    fn append_step_text(&mut self, index: i64, ty: &str, text: &str, key: &str) {
        let step = self.step(index);
        step.entry("type").or_insert_with(|| ty.into());
        let blocks = step.entry(key).or_insert_with(|| json!([{}]));
        if !blocks.is_array() || blocks.as_array().is_some_and(Vec::is_empty) {
            *blocks = json!([{}]);
        }
        let first = &mut blocks[0];
        if !first.is_object() {
            *first = json!({});
        }
        let block = first.as_object_mut().expect("an object");
        block.entry("type").or_insert_with(|| "text".into());
        let existing = block.get("text").and_then(Value::as_str).unwrap_or_default().to_string();
        block.insert("text".into(), format!("{existing}{text}").into());
    }

    fn handle(&mut self, data: &Value) -> (Vec<StreamEvent>, bool) {
        let mut out = Vec::new();
        let event = data.get("event_type").and_then(Value::as_str).unwrap_or_default();

        if event == "error" || data.get("error").is_some() {
            out.push(
                events::Error {
                    id: event_id(),
                    invocation_id: self.inv(),
                    kind: data.pointer("/error/code").map(scalar).unwrap_or_else(|| "unknown_error".into()),
                    message: data.pointer("/error/message").and_then(Value::as_str).unwrap_or("Unknown error").to_string(),
                    recoverable: false,
                    metadata: None,
                    usage: None,
                    timestamp: now(),
                }
                .into(),
            );
            self.failed = true;
            return (out, true);
        }

        if !self.stream_start_emitted {
            self.stream_start_emitted = true;
            let model = data
                .pointer("/interaction/model")
                .or_else(|| data.get("model"))
                .and_then(Value::as_str)
                .unwrap_or(&self.model)
                .to_string();
            out.push(
                events::StreamStart {
                    id: event_id(),
                    invocation_id: self.inv(),
                    provider: self.provider.name().to_string(),
                    model,
                    metadata: None,
                    timestamp: now(),
                }
                .into(),
            );
        }

        if event == "interaction.completed" {
            self.final_data = data.get("interaction").cloned().unwrap_or_else(|| data.clone());
            return (out, false);
        }

        let index = data.get("index").and_then(Value::as_i64).unwrap_or(0);

        if let Some(Value::Object(step)) = data.get("step") {
            let existing = self.step(index);
            existing.extend(step.clone());
        }

        if event == "step.start" && self.step_str(index, "type").as_deref() == Some("function_call") {
            let (id, name) = (self.step_str(index, "id"), self.step_str(index, "name"));
            if let (Some(id), Some(name)) = (id.filter(|s| !s.is_empty()), name.filter(|s| !s.is_empty())) {
                out.push(events::ToolInputStart { id: event_id(), invocation_id: self.inv(), tool_id: id, tool_name: name, timestamp: now() }.into());
            }
        }

        if let Some(Value::Object(delta)) = data.get("delta") {
            let delta_type = delta.get("type").and_then(Value::as_str).unwrap_or_default();

            // Thought signatures, provider tool arguments and their results all arrive as delta keys...
            for (key, value) in delta {
                if !matches!(key.as_str(), "type" | "text" | "content") {
                    self.step(index).insert(key.clone(), value.clone());
                }
            }

            match delta_type {
                "thought" | "thought_summary" => {
                    // A thought summary nests its text one level deeper than a plain text delta...
                    let text = delta.get("content").and_then(|c| c.get("text")).or_else(|| delta.get("text")).map(scalar).unwrap_or_default();
                    self.append_step_text(index, "thought", &text, "summary");
                    if !text.is_empty() {
                        if !self.in_reasoning {
                            self.in_reasoning = true;
                            self.reasoning_id = event_id();
                            out.push(
                                events::ReasoningStart { id: event_id(), invocation_id: self.inv(), reasoning_id: self.reasoning_id.clone(), timestamp: now() }
                                    .into(),
                            );
                        }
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
                    }
                }
                "text" => {
                    let text = delta.get("text").map(scalar).unwrap_or_default();
                    self.append_step_text(index, "model_output", &text, "content");
                    if self.in_reasoning {
                        self.in_reasoning = false;
                        out.push(self.reasoning_end());
                        self.reasoning_id.clear();
                    }
                    if !text.is_empty() {
                        if !self.text_start_emitted {
                            self.text_start_emitted = true;
                            out.push(
                                events::TextStart { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), timestamp: now() }.into(),
                            );
                        }
                        self.current_text.push_str(&text);
                        out.push(
                            events::TextDelta {
                                id: event_id(),
                                invocation_id: self.inv(),
                                message_id: self.message_id.clone(),
                                delta: text,
                                timestamp: now(),
                            }
                            .into(),
                        );
                    }
                }
                "arguments_delta" => {
                    // Gemini splits function call arguments across deltas as partial JSON strings...
                    let fragment = delta.get("arguments").map(scalar).unwrap_or_default();
                    let partial = match self.partial_arguments.iter_mut().find(|(i, _)| *i == index) {
                        Some((_, partial)) => {
                            partial.push_str(&fragment);
                            partial.clone()
                        }
                        None => {
                            self.partial_arguments.push((index, fragment.clone()));
                            fragment.clone()
                        }
                    };
                    let step = self.step(index);
                    step.entry("type").or_insert_with(|| "function_call".into());
                    step.insert("arguments".into(), Value::Object(decode_arguments(Some(&Value::String(partial)))));

                    let (id, name) = (self.step_str(index, "id"), self.step_str(index, "name"));
                    if let (false, Some(id), Some(_)) =
                        (fragment.is_empty(), id.filter(|s| !s.is_empty()), name.filter(|s| !s.is_empty()))
                    {
                        out.push(events::ToolInputDelta { id: event_id(), invocation_id: self.inv(), tool_id: id, delta: fragment, timestamp: now() }.into());
                    }
                }
                _ => {}
            }
        }

        if event == "step.stop" {
            let step = Value::Object(self.step(index).clone());
            if let Some(kind) = provider_tool_kind(&step) {
                let ty = step.get("type").and_then(Value::as_str).unwrap_or_default();
                out.push(
                    events::ProviderToolEvent {
                        id: event_id(),
                        invocation_id: self.inv(),
                        item_id: step.get("id").map(scalar).unwrap_or_default(),
                        kind,
                        status: if ty.ends_with("_result") { "result_received" } else { "completed" }.to_string(),
                        data: step.clone(),
                        provider: self.provider.name().to_string(),
                        timestamp: now(),
                    }
                    .into(),
                );
            }
        }

        (out, false)
    }

    fn reasoning_end(&self) -> StreamEvent {
        events::ReasoningEnd { id: event_id(), invocation_id: self.inv(), reasoning_id: self.reasoning_id.clone(), summary: None, timestamp: now() }
            .into()
    }

    fn finish(self) -> (Vec<StreamEvent>, Option<StepResponse>) {
        let mut out = Vec::new();
        if self.failed {
            return (out, None);
        }
        if self.in_reasoning {
            out.push(self.reasoning_end());
        }
        if self.text_start_emitted {
            out.push(events::TextEnd { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), timestamp: now() }.into());
        }

        let finish_reason = extract_finish_reason(&self.final_data, &[]);
        // A call the length limit cut off is left for the loop to report as failed.
        let cut_off: Vec<i64> = self
            .partial_arguments
            .iter()
            .filter(|(_, arguments)| finish_reason == FinishReason::Length && !is_complete_tool_input(arguments))
            .map(|(index, _)| *index)
            .collect();

        let steps: Vec<Value> = self.steps.iter().map(|(_, step)| Value::Object(step.clone())).collect();
        let kept: Vec<Value> =
            self.steps.iter().filter(|(index, _)| !cut_off.contains(index)).map(|(_, step)| Value::Object(step.clone())).collect();
        let function_calls = function_call_steps(&kept);
        let tool_calls = map_tool_calls(&function_calls, thought_signature(&steps));

        for tool_call in &tool_calls {
            out.push(events::ToolCall { id: event_id(), invocation_id: self.inv(), tool_call: tool_call.clone(), timestamp: now() }.into());
        }
        for citation in extract_citations(&steps) {
            out.push(events::Citation { id: event_id(), invocation_id: self.inv(), message_id: self.message_id.clone(), citation, timestamp: now() }.into());
        }

        let has_final = self.final_data.as_object().is_some_and(|m| !m.is_empty());
        let text = if self.current_text.is_empty() { extract_text(&steps) } else { self.current_text.clone() };
        let step = StepResponse {
            continuation_token: continuation_token(&self.final_data, self.stored),
            replay_blocks: replayable_steps(&steps),
            reasoning: extract_reasoning(&steps),
            provider_tool_calls: extract_provider_tool_calls(&steps),
            ..StepResponse::new(
                text,
                tool_calls,
                extract_finish_reason(&self.final_data, &function_calls),
                if has_final { extract_usage(&self.final_data) } else { TextUsage::new(0, 0) },
                Meta::new(self.provider.name(), self.model.clone()),
            )
        };
        (out, Some(step))
    }
}

fn is_complete_tool_input(input: &str) -> bool {
    input.is_empty() || serde_json::from_str::<Value>(input).is_ok()
}

fn scalar(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

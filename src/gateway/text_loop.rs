//! PHP's `TextGenerationLoop`: runs gateway steps, executes the tools the
//! model calls, and feeds their results back until the model stops.

use std::sync::Arc;

use indexmap::IndexMap;
use laravel::stream::{BoxStream, StreamExt, TryStreamExt, try_stream};
use serde_json::Value;

use super::{StepContext, StepRequest, StepResponse, TextGateway, TextGenerationOptions};
use crate::Error;
use crate::messages::{AssistantMessage, Message, ToolResultMessage};
use crate::providers::Provider;
use crate::responses::TextResponse;
use crate::responses::data::{FinishReason, Meta, Step, TextUsage, ToolCall, ToolResult};
use crate::streaming::events::{self, event_id, now};
use crate::streaming::{StepItem, StreamEvent};
use crate::tool::{Tool, ToolRequest};

const DEFAULT_MAX_STEPS: u32 = 25;

pub struct TextGenerationLoop {
    gateway: Arc<dyn TextGateway>,
}

pub struct LoopInput {
    pub provider: Arc<Provider>,
    pub model: String,
    pub instructions: Option<String>,
    pub messages: Vec<Message>,
    pub tools: Vec<Arc<dyn Tool>>,
    pub schema: Option<super::SchemaProperties>,
    pub options: Option<TextGenerationOptions>,
    pub timeout: Option<u64>,
}

impl TextGenerationLoop {
    pub fn new(gateway: Arc<dyn TextGateway>) -> Self {
        Self { gateway }
    }

    pub async fn generate(&self, input: LoopInput) -> Result<TextResponse, Error> {
        let LoopInput { provider, model, instructions, messages, tools, schema, options, timeout } = input;
        let max_steps = resolve_max_steps(options.as_ref(), &tools);
        let repairs = options.as_ref().and_then(|o| o.agent.as_ref()).is_some_and(|a| a.repair_tool_calls());

        let mut all_messages = settle_abandoned_tool_calls(messages);
        let mut new_messages: Vec<Message> = Vec::new();
        let mut steps: Vec<Step> = Vec::new();
        let mut last: Option<StepResponse> = None;
        let mut continuation_token: Option<String> = None;
        let mut previous_model: Option<String> = None;

        for step in 0..max_steps as usize {
            let is_final_step = step + 1 >= max_steps as usize;
            let unchanged = previous_model.as_deref() == Some(model.as_str());
            let request = StepRequest {
                provider: provider.clone(),
                model: model.clone(),
                instructions: instructions.clone(),
                messages: all_messages.clone(),
                tools: tools.clone(),
                schema: schema.clone(),
                options: options.as_ref().map(|o| o.for_step(step)),
                timeout,
                context: StepContext {
                    step_number: step,
                    is_final_step,
                    continuation_token: if unchanged { continuation_token.clone() } else { None },
                },
            };

            let result = self.gateway.generate_text_step(request).await?;
            steps.push(build_step(&result));

            let tool_results = step_tool_results(&result, &tools, is_final_step, repairs).await?;
            steps.last_mut().expect("step recorded").tool_results = tool_results.clone();

            let assistant = assistant_message(&result);
            all_messages.push(assistant.clone());
            new_messages.push(assistant);
            if !tool_results.is_empty() {
                let message = Message::ToolResult(ToolResultMessage { tool_results: tool_results.clone() });
                all_messages.push(message.clone());
                new_messages.push(message);
            }

            let finish_reason = result.finish_reason;
            continuation_token = result.continuation_token.clone();
            last = Some(result);
            previous_model = Some(model.clone());

            if tool_results.is_empty() && finish_reason != FinishReason::Continue {
                break;
            }
        }

        Ok(match last {
            None => TextResponse::new("", TextUsage::default(), Meta::new(provider.name(), &model)).with_messages(new_messages),
            Some(last) => build_final_response(steps, new_messages, last),
        })
    }

    /// PHP's `TextGenerationLoop::stream()`: the same loop, yielding each step's events as
    /// they arrive and a final `StreamEnd`.
    pub fn stream(&self, invocation_id: String, input: LoopInput) -> BoxStream<'static, Result<StreamEvent, Error>> {
        let gateway = self.gateway.clone();
        try_stream! {
            let LoopInput { provider, model, instructions, messages, tools, schema, options, timeout } = input;
            let max_steps = resolve_max_steps(options.as_ref(), &tools);
            let repairs = options.as_ref().and_then(|o| o.agent.as_ref()).is_some_and(|a| a.repair_tool_calls());

            let mut all_messages = settle_abandoned_tool_calls(messages);
            let mut steps: Vec<Step> = Vec::new();
            let mut usage = TextUsage::default();
            let mut final_reason: Option<FinishReason> = None;
            let mut continuation_token: Option<String> = None;
            let mut previous_model: Option<String> = None;

            for step in 0..max_steps as usize {
                let is_final_step = step + 1 >= max_steps as usize;
                let unchanged = previous_model.as_deref() == Some(model.as_str());
                let request = StepRequest {
                    provider: provider.clone(),
                    model: model.clone(),
                    instructions: instructions.clone(),
                    messages: all_messages.clone(),
                    tools: tools.clone(),
                    schema: schema.clone(),
                    options: options.as_ref().map(|o| o.for_step(step)),
                    timeout,
                    context: StepContext {
                        step_number: step,
                        is_final_step,
                        continuation_token: if unchanged { continuation_token.clone() } else { None },
                    },
                };

                let mut items = gateway.clone().generate_stream_step(invocation_id.clone(), request);
                let mut reasoning_deltas: Vec<StreamEvent> = Vec::new();
                let mut unfinished_inputs: IndexMap<String, (String, String)> = IndexMap::new();
                let mut last_error: Option<events::Error> = None;
                let mut response: Option<StepResponse> = None;
                let mut streamed = true;

                while let Some(item) = items.try_next().await? {
                    match item {
                        StepItem::Event(event) => {
                            track_tool_input(&mut unfinished_inputs, &event);
                            match &event {
                                StreamEvent::Error(error) => last_error = Some(error.clone()),
                                StreamEvent::ReasoningDelta(_) => reasoning_deltas.push(event.clone()),
                                _ => {}
                            }
                            yield event;
                        }
                        StepItem::Finished(result) => response = result,
                        StepItem::Unstreamed(result) => {
                            response = Some(result);
                            streamed = false;
                        }
                    }
                }

                // A provider may report an error in the stream itself rather than failing the request...
                let Some(mut result) = response else {
                    Err(Error::Stream(last_error.map(Box::new)))?;
                    unreachable!();
                };

                for (tool_id, (tool_name, input)) in unfinished_inputs {
                    yield events::ToolInputError {
                        id: event_id(),
                        invocation_id: Some(invocation_id.clone()),
                        tool_id,
                        tool_name,
                        input,
                        error: "This tool call was not executed because its input did not complete.".into(),
                        timestamp: now(),
                    }
                    .into();
                }

                if !streamed {
                    for event in events_for(&invocation_id, provider.name(), &model, &result) {
                        yield event;
                    }
                }

                if result.reasoning.is_empty() {
                    result.reasoning = events::combine_reasoning(&reasoning_deltas);
                }

                steps.push(build_step(&result));
                usage = usage.add(&result.usage);
                final_reason = Some(result.finish_reason);

                let tool_results = step_tool_results(&result, &tools, is_final_step, repairs).await?;
                steps.last_mut().expect("step recorded").tool_results = tool_results.clone();

                for tool_result in &tool_results {
                    yield events::ToolResult {
                        id: event_id(),
                        invocation_id: Some(invocation_id.clone()),
                        tool_result: tool_result.clone(),
                        successful: tool_result.successful(),
                        error: tool_result.error().map(str::to_string),
                        denied: false,
                        preliminary: false,
                        timestamp: now(),
                    }
                    .into();
                }

                all_messages.push(assistant_message(&result));
                if !tool_results.is_empty() {
                    all_messages.push(Message::ToolResult(ToolResultMessage { tool_results: tool_results.clone() }));
                }

                if tool_results.is_empty() && result.finish_reason != FinishReason::Continue {
                    break;
                }

                continuation_token = result.continuation_token.clone();
                previous_model = Some(model.clone());
            }

            yield events::StreamEnd {
                id: event_id(),
                invocation_id: Some(invocation_id.clone()),
                reason: final_reason.unwrap_or(FinishReason::Stop).as_str().to_string(),
                usage,
                steps,
                timestamp: now(),
            }
            .into();
        }
        .boxed()
    }
}

/// Follow the tool inputs a step has started streaming but not yet called.
fn track_tool_input(inputs: &mut IndexMap<String, (String, String)>, event: &StreamEvent) {
    match event {
        StreamEvent::ToolInputStart(e) => {
            inputs.insert(e.tool_id.clone(), (e.tool_name.clone(), String::new()));
        }
        StreamEvent::ToolInputDelta(e) => {
            if let Some((_, input)) = inputs.get_mut(&e.tool_id) {
                input.push_str(&e.delta);
            }
        }
        StreamEvent::ToolCall(e) => {
            inputs.shift_remove(&e.tool_call.id);
        }
        _ => {}
    }
}

/// The events describing a step that was produced without streaming.
fn events_for(invocation_id: &str, provider: &str, model: &str, response: &StepResponse) -> Vec<StreamEvent> {
    let invocation_id = Some(invocation_id.to_string());
    let mut events: Vec<StreamEvent> = vec![
        events::StreamStart {
            id: event_id(),
            invocation_id: invocation_id.clone(),
            provider: provider.into(),
            model: model.into(),
            metadata: None,
            timestamp: now(),
        }
        .into(),
    ];
    if !response.text.trim().is_empty() {
        let message_id = event_id();
        events.push(events::TextStart { id: event_id(), invocation_id: invocation_id.clone(), message_id: message_id.clone(), timestamp: now() }.into());
        events.push(
            events::TextDelta {
                id: event_id(),
                invocation_id: invocation_id.clone(),
                message_id: message_id.clone(),
                delta: response.text.clone(),
                timestamp: now(),
            }
            .into(),
        );
        events.push(events::TextEnd { id: event_id(), invocation_id: invocation_id.clone(), message_id, timestamp: now() }.into());
    }
    for call in &response.tool_calls {
        events.push(events::ToolCall { id: event_id(), invocation_id: invocation_id.clone(), tool_call: call.clone(), timestamp: now() }.into());
    }
    events
}

/// Run the tools a step called, unless it ended for another reason.
async fn step_tool_results(result: &StepResponse, tools: &[Arc<dyn Tool>], is_final_step: bool, repairs: bool) -> Result<Vec<ToolResult>, Error> {
    if result.finish_reason != FinishReason::ToolCalls || result.tool_calls.is_empty() {
        return Ok(Vec::new());
    }
    let mut results = Vec::new();
    for call in &result.tool_calls {
        results.push(tool_result_for(call, tools, is_final_step, repairs).await?);
    }
    Ok(results)
}

fn assistant_message(result: &StepResponse) -> Message {
    Message::Assistant(AssistantMessage {
        content: result.text.clone(),
        tool_calls: result.tool_calls.clone(),
        replay_blocks: result.replay_blocks.clone(),
        replay_blocks_provider: None,
    })
}

fn resolve_max_steps(options: Option<&TextGenerationOptions>, tools: &[Arc<dyn Tool>]) -> u32 {
    if let Some(max) = options.and_then(|o| o.max_steps) {
        return max.max(1);
    }
    let count = crate::provider_tools::ToolSearch::budget(tools) as u32;
    let max = if count > 0 { ((count as f64 * 1.5).round() as u32).min(DEFAULT_MAX_STEPS) } else { 5 };
    let repairs = options.and_then(|o| o.agent.as_ref()).is_some_and(|a| a.repair_tool_calls());
    max + repairs as u32
}

use crate::provider_tools::find_tool;

fn available_tool_names(tools: &[Arc<dyn Tool>]) -> String {
    let names: Vec<String> = tools.iter().filter(|t| t.provider_tool().is_none()).map(|t| t.name()).collect();
    if names.is_empty() { "none".into() } else { names.join(", ") }
}

async fn tool_result_for(call: &ToolCall, tools: &[Arc<dyn Tool>], is_final_step: bool, repairs: bool) -> Result<ToolResult, Error> {
    let tool = find_tool(&call.name, tools);
    let Some(tool) = tool else {
        if repairs {
            return Ok(failed(call, format!("Tool '{}' does not exist. Available tools: {}.", call.name, available_tool_names(tools))));
        }
        if is_final_step {
            return Ok(failed(call, "The agent reached its maximum number of steps without running this tool call.".into()));
        }
        return Err(Error::NoSuchTool(call.name.clone()));
    };
    if is_final_step {
        return Ok(failed(call, "The agent reached its maximum number of steps without running this tool call.".into()));
    }
    let request = ToolRequest::new(call.arguments.clone()).with_ids(Some(call.id.clone()), Some(crate::support::uuid()));
    Ok(match tool.handle(request).await {
        Ok(output) => result(call, Value::String(output), false),
        Err(error) => failed(call, format!("The tool call failed: {}", error.0)),
    })
}

fn result(call: &ToolCall, value: Value, failed: bool) -> ToolResult {
    ToolResult {
        id: call.id.clone(),
        name: call.name.clone(),
        arguments: call.arguments.clone(),
        result: value,
        result_id: call.result_id.clone(),
        denied: false,
        failed,
    }
}

fn failed(call: &ToolCall, message: String) -> ToolResult {
    result(call, Value::String(message), true)
}

fn build_step(result: &StepResponse) -> Step {
    Step {
        text: result.text.clone(),
        tool_calls: result.tool_calls.clone(),
        tool_results: Vec::new(),
        finish_reason: result.finish_reason,
        usage: result.usage,
        meta: result.meta.clone(),
        reasoning: result.reasoning.clone(),
        replay_blocks: result.replay_blocks.clone(),
        provider_tool_calls: result.provider_tool_calls.clone(),
        raw: result.raw.clone(),
    }
}

pub(crate) fn join_reasoning<'a>(blocks: impl IntoIterator<Item = &'a str>) -> String {
    blocks.into_iter().filter(|b| !b.trim().is_empty()).collect::<Vec<_>>().join("\n\n")
}

fn build_final_response(steps: Vec<Step>, new_messages: Vec<Message>, last: StepResponse) -> TextResponse {
    let final_step = steps.last().expect("at least one step").clone();
    let reasoning = join_reasoning(steps.iter().map(|s| s.reasoning.as_str()));
    let usage = steps.iter().fold(TextUsage::default(), |acc, s| acc.add(&s.usage));
    let response = match last.structured {
        Some(structured) => {
            let tool_calls = steps.iter().flat_map(|s| s.tool_calls.clone()).collect();
            let tool_results = new_messages
                .iter()
                .filter_map(|m| match m {
                    Message::ToolResult(r) => Some(r.tool_results.clone()),
                    _ => None,
                })
                .flatten()
                .collect();
            TextResponse::structured(structured, final_step.text, usage, final_step.meta)
                .with_messages(new_messages)
                .with_tool_calls_and_results(tool_calls, tool_results)
        }
        None => TextResponse::new(final_step.text, usage, final_step.meta).with_messages(new_messages),
    };
    response.with_steps(steps).with_reasoning(reasoning).with_raw_response(last.raw)
}

/// Tool calls left without results (an approval abandoned mid-conversation) get denied placeholders.
pub(crate) fn settle_abandoned_tool_calls(messages: Vec<Message>) -> Vec<Message> {
    let resolved: Vec<String> = messages
        .iter()
        .filter_map(|m| match m {
            Message::ToolResult(r) => Some(r.tool_results.iter().map(|t| t.id.clone()).collect::<Vec<_>>()),
            _ => None,
        })
        .flatten()
        .collect();
    let mut output = Vec::with_capacity(messages.len());
    let mut iter = messages.into_iter().peekable();
    while let Some(message) = iter.next() {
        let dangling: Vec<ToolCall> = match &message {
            Message::Assistant(a) => a.tool_calls.iter().filter(|c| !resolved.contains(&c.id)).cloned().collect(),
            _ => Vec::new(),
        };
        output.push(message);
        if dangling.is_empty() {
            continue;
        }
        let placeholders: Vec<ToolResult> = dangling
            .iter()
            .map(|c| ToolResult {
                denied: true,
                ..result(c, Value::String("This tool call was not executed because it was not approved before the conversation continued.".into()), false)
            })
            .collect();
        let mut tool_results = match iter.peek() {
            Some(Message::ToolResult(_)) => match iter.next() {
                Some(Message::ToolResult(next)) => next.tool_results,
                _ => unreachable!(),
            },
            _ => Vec::new(),
        };
        tool_results.extend(placeholders);
        output.push(Message::ToolResult(ToolResultMessage { tool_results }));
    }
    output
}

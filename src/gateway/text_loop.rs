//! PHP's `TextGenerationLoop`: runs gateway steps, executes the tools the
//! model calls, and feeds their results back until the model stops.

use std::sync::Arc;

use serde_json::{Map, Value};

use super::{StepContext, StepRequest, StepResponse, TextGateway, TextGenerationOptions};
use crate::Error;
use crate::messages::{AssistantMessage, Message, ToolResultMessage};
use crate::providers::Provider;
use crate::responses::TextResponse;
use crate::responses::data::{FinishReason, Meta, Step, TextUsage, ToolCall, ToolResult};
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
    pub schema: Option<Map<String, Value>>,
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

            let tool_results = if result.finish_reason != FinishReason::ToolCalls || result.tool_calls.is_empty() {
                Vec::new()
            } else {
                let mut results = Vec::new();
                for call in &result.tool_calls {
                    results.push(tool_result_for(call, &tools, is_final_step, repairs).await?);
                }
                results
            };
            steps.last_mut().expect("step recorded").tool_results = tool_results.clone();

            let assistant = Message::Assistant(AssistantMessage {
                content: result.text.clone(),
                tool_calls: result.tool_calls.clone(),
                replay_blocks: result.replay_blocks.clone(),
                replay_blocks_provider: None,
            });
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
}

fn resolve_max_steps(options: Option<&TextGenerationOptions>, tools: &[Arc<dyn Tool>]) -> u32 {
    if let Some(max) = options.and_then(|o| o.max_steps) {
        return max.max(1);
    }
    let count = tools.len() as u32;
    let max = if count > 0 { ((count as f64 * 1.5).round() as u32).min(DEFAULT_MAX_STEPS) } else { 5 };
    let repairs = options.and_then(|o| o.agent.as_ref()).is_some_and(|a| a.repair_tool_calls());
    max + repairs as u32
}

fn find_tool<'a>(name: &str, tools: &'a [Arc<dyn Tool>]) -> Option<&'a Arc<dyn Tool>> {
    tools.iter().find(|t| t.name() == name)
}

fn available_tool_names(tools: &[Arc<dyn Tool>]) -> String {
    let names: Vec<String> = tools.iter().map(|t| t.name()).collect();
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

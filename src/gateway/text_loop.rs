//! PHP's `TextGenerationLoop`: runs gateway steps, executes the tools the
//! model calls, and feeds their results back until the model stops. Each step
//! passes through the agent's middleware and reports its progress as events.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use indexmap::IndexMap;
use laravel::stream::{BoxStream, StreamExt, TryStreamExt, try_stream};
use serde_json::{Map, Value};

use super::{StepContext, StepRequest, StepResponse, TextGateway, TextGenerationOptions};
use crate::events::{RunContext, elapsed_ms};
use crate::messages::{AssistantMessage, Message, ToolResultMessage};
use crate::middleware::{Next, PendingStep, StepMiddleware, StepResult, pipeline};
use crate::providers::Provider;
use crate::responses::TextResponse;
use crate::responses::data::{FinishReason, Meta, Step, TextUsage, ToolCall, ToolResult};
use crate::streaming::events::{self, event_id, now};
use crate::streaming::{StepItem, StreamEvent};
use crate::tool::{Tool, ToolRequest};
use crate::Error;
use crate::approvals::{Approval, PendingApproval};

pub use super::approvals::{ApprovalRecorder, Resume};
use super::approvals::resume_from_approval;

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
    /// Who the run is for, so it can dispatch step and tool events. `None` dispatches none.
    pub context: Option<RunContext>,
}

impl LoopInput {
    pub fn new(provider: Arc<Provider>, model: impl Into<String>) -> Self {
        Self {
            provider,
            model: model.into(),
            instructions: None,
            messages: Vec::new(),
            tools: Vec::new(),
            schema: None,
            options: None,
            timeout: None,
            context: None,
        }
    }
}

/// The step actually sent to the model, once a middleware let it through.
#[derive(Clone)]
struct Attempt {
    step: PendingStep,
    started: Instant,
}

type AttemptSlot = Arc<Mutex<Option<Attempt>>>;

/// What a step needs beyond the pending step itself to reach the gateway.
#[derive(Clone)]
struct StepEnvironment {
    provider: Arc<Provider>,
    history: Vec<Message>,
    previous: Option<PendingStep>,
    continuation_token: Option<String>,
    context: Option<RunContext>,
    attempt: AttemptSlot,
}

impl StepEnvironment {
    /// A continuation replays only unchanged history, model and instructions.
    fn step_context(&self, step: &PendingStep) -> StepContext {
        let unchanged = step.messages == self.history
            && self.previous.as_ref().is_some_and(|p| p.model == step.model && p.instructions == step.instructions);
        StepContext {
            step_number: step.number,
            is_final_step: step.is_final_step,
            continuation_token: if unchanged { self.continuation_token.clone() } else { None },
        }
    }

    /// Report the step's start, remember it as attempted, and build its request.
    async fn attempt(&self, step: PendingStep) -> Result<StepRequest, Error> {
        let step_context = self.step_context(&step);
        if let Some(context) = &self.context {
            context.starting_step(step.number, step.is_final_step, &step.messages, step.options.as_ref(), &step.model).await?;
        }
        *self.attempt.lock().unwrap() = Some(Attempt { step: step.clone(), started: Instant::now() });
        Ok(StepRequest {
            provider: self.provider.clone(),
            model: step.model,
            instructions: step.instructions,
            messages: step.messages,
            tools: step.tools,
            schema: step.schema,
            options: step.options,
            timeout: step.timeout,
            context: step_context,
        })
    }
}

fn middleware_for(options: Option<&TextGenerationOptions>) -> Vec<Arc<dyn StepMiddleware>> {
    options.and_then(|o| o.agent.as_ref()).map(|a| a.middleware()).unwrap_or_default()
}

fn attempted(slot: &AttemptSlot) -> Option<Attempt> {
    slot.lock().unwrap().clone()
}

/// Report a failed step, when it was attempted. A failure to report it is dropped, so the
/// step's own error reaches the caller.
async fn report_step_failure(context: Option<&RunContext>, slot: &AttemptSlot, error: &Error) {
    if let (Some(context), Some(attempt)) = (context, attempted(slot)) {
        let _ = context
            .step_failed(attempt.step.number, attempt.step.is_final_step, error, elapsed_ms(attempt.started), &attempt.step.model)
            .await;
    }
}

/// Report a completed step, unless a middleware answered it without attempting it.
async fn report_step_completed(context: Option<&RunContext>, attempt: Option<&Attempt>, response: &StepResponse) -> Result<(), Error> {
    if let (Some(context), Some(attempt)) = (context, attempt) {
        context
            .step_completed(attempt.step.number, attempt.step.is_final_step, response, elapsed_ms(attempt.started), &attempt.step.model)
            .await?;
    }
    Ok(())
}

struct RunState {
    max_steps: usize,
    steps: Vec<Step>,
    usage: TextUsage,
}

impl RunState {
    #[allow(clippy::too_many_arguments)]
    fn pending(
        &self,
        number: usize,
        provider: &Provider,
        model: &str,
        instructions: &Option<String>,
        messages: &[Message],
        tools: &[Arc<dyn Tool>],
        schema: &Option<super::SchemaProperties>,
        options: Option<&TextGenerationOptions>,
        timeout: Option<u64>,
        context: Option<&RunContext>,
    ) -> PendingStep {
        PendingStep {
            number,
            is_final_step: number + 1 >= self.max_steps,
            provider: provider.name().to_string(),
            model: model.to_string(),
            instructions: instructions.clone(),
            messages: messages.to_vec(),
            tools: tools.to_vec(),
            schema: schema.clone(),
            options: options.map(|o| o.for_step(number)),
            steps: self.steps.clone(),
            usage: self.usage,
            timeout,
            invocation_id: context.map(|c| c.invocation_id.clone()),
        }
    }
}

impl TextGenerationLoop {
    pub fn new(gateway: Arc<dyn TextGateway>) -> Self {
        Self { gateway }
    }

    pub async fn generate(&self, input: LoopInput) -> Result<TextResponse, Error> {
        self.generate_resuming(input, None).await
    }

    /// [`Self::generate`], first resuming a run paused for tool approvals when `resume` is given.
    pub async fn generate_resuming(&self, input: LoopInput, resume: Option<Resume>) -> Result<TextResponse, Error> {
        let LoopInput { provider, model, instructions, messages, tools, schema, options, timeout, context } = input;
        let tools = tools_supported_by(&provider, tools)?;
        let max_steps = resolve_max_steps(options.as_ref(), &tools);
        let repairs = options.as_ref().and_then(|o| o.agent.as_ref()).is_some_and(|a| a.repair_tool_calls());
        let middleware = middleware_for(options.as_ref());

        let (mut all_messages, mut new_messages) = match resume {
            Some(resume) => {
                let resumption = resume_from_approval(resume.decisions, messages, &tools, resume.validated, context.as_ref()).await?;
                if let Some(recorder) = resume.recorder {
                    recorder(resumption.results.clone()).await?;
                }
                if !resumption.should_continue {
                    return Ok(TextResponse::new("", TextUsage::default(), Meta::new(provider.name(), &model)).with_messages(resumption.new_messages));
                }
                (resumption.messages, resumption.new_messages)
            }
            None => (settle_abandoned_tool_calls(messages), Vec::new()),
        };
        let mut state = RunState { max_steps: max_steps as usize, steps: Vec::new(), usage: TextUsage::default() };
        let mut last: Option<StepResponse> = None;
        let mut continuation_token: Option<String> = None;
        let mut previous: Option<PendingStep> = None;

        for number in 0..state.max_steps {
            let pending = state.pending(
                number, &provider, &model, &instructions, &all_messages, &tools, &schema, options.as_ref(), timeout, context.as_ref(),
            );
            let environment = StepEnvironment {
                provider: provider.clone(),
                history: all_messages.clone(),
                previous: previous.clone(),
                continuation_token: continuation_token.clone(),
                context: context.clone(),
                attempt: AttemptSlot::default(),
            };
            let slot = environment.attempt.clone();
            let gateway = self.gateway.clone();
            let run: Next = Arc::new(move |step: PendingStep| {
                let environment = environment.clone();
                let gateway = gateway.clone();
                Box::pin(async move {
                    let request = environment.attempt(step).await?;
                    Ok(StepResult::from(gateway.generate_text_step(request).await?))
                })
            });

            let outcome = async {
                let result = pipeline(&middleware, run)(pending.clone()).await?;
                if result.stopped() {
                    return Ok(None);
                }
                result.into_response().await
            }
            .await;
            let result = match outcome {
                Ok(Some(result)) => result,
                Ok(None) => break,
                Err(error) => {
                    report_step_failure(context.as_ref(), &slot, &error).await;
                    return Err(error);
                }
            };

            let attempt = attempted(&slot);
            let prepared = attempt.as_ref().map_or(pending, |a| a.step.clone());

            // Recorded before the tools run, so a step that fails partway is kept as far as it got.
            state.steps.push(build_step(&result));
            if let Some(context) = &context {
                context.record_step(build_step(&result));
            }
            report_step_completed(context.as_ref(), attempt.as_ref(), &result).await?;
            state.usage = state.usage.add(&result.usage);

            let (tool_results, pending_approvals) =
                step_tool_results(&result, &prepared.tools, prepared.is_final_step, repairs, context.as_ref()).await?;
            state.steps.last_mut().expect("step recorded").tool_results = tool_results.clone();

            let assistant = assistant_message(&result);
            all_messages.push(assistant.clone());
            new_messages.push(assistant);
            if !tool_results.is_empty() {
                let message = Message::ToolResult(ToolResultMessage { tool_results: tool_results.clone() });
                all_messages.push(message.clone());
                new_messages.push(message);
            }

            if !pending_approvals.is_empty() {
                return Ok(build_final_response(state.steps, new_messages, result).with_pending_approvals(pending_approvals));
            }

            let finish_reason = result.finish_reason;
            continuation_token = result.continuation_token.clone();
            last = Some(result);
            previous = Some(prepared);

            if tool_results.is_empty() && finish_reason != FinishReason::Continue {
                break;
            }
        }

        Ok(match last {
            None => TextResponse::new("", TextUsage::default(), Meta::new(provider.name(), &model)).with_messages(new_messages),
            Some(last) => build_final_response(state.steps, new_messages, last),
        })
    }

    /// PHP's `TextGenerationLoop::stream()`: the same loop, yielding each step's events as
    /// they arrive and a final `StreamEnd`.
    pub fn stream(&self, invocation_id: String, input: LoopInput) -> BoxStream<'static, Result<StreamEvent, Error>> {
        self.stream_resuming(invocation_id, input, None)
    }

    /// [`Self::stream`], first resuming a run paused for tool approvals when `resume` is given.
    pub fn stream_resuming(&self, invocation_id: String, input: LoopInput, resume: Option<Resume>) -> BoxStream<'static, Result<StreamEvent, Error>> {
        let gateway = self.gateway.clone();
        try_stream! {
            let LoopInput { provider, model, instructions, messages, tools, schema, options, timeout, context } = input;
            let tools = tools_supported_by(&provider, tools)?;
            let max_steps = resolve_max_steps(options.as_ref(), &tools);
            let repairs = options.as_ref().and_then(|o| o.agent.as_ref()).is_some_and(|a| a.repair_tool_calls());
            let middleware = middleware_for(options.as_ref());

            let mut all_messages = match resume {
                Some(resume) => {
                    let resumption = resume_from_approval(resume.decisions, messages, &tools, resume.validated, context.as_ref()).await?;
                    if let Some(recorder) = resume.recorder {
                        recorder(resumption.results.clone()).await?;
                    }
                    for tool_result in &resumption.results {
                        yield events::ToolResult {
                            id: event_id(),
                            invocation_id: Some(invocation_id.clone()),
                            tool_result: tool_result.clone(),
                            successful: tool_result.successful(),
                            error: tool_result.error().map(str::to_string),
                            denied: tool_result.denied,
                            preliminary: false,
                            timestamp: now(),
                        }
                        .into();
                    }
                    if !resumption.should_continue {
                        yield events::StreamEnd {
                            id: event_id(),
                            invocation_id: Some(invocation_id.clone()),
                            reason: FinishReason::Stop.as_str().to_string(),
                            usage: TextUsage::default(),
                            steps: Vec::new(),
                            timestamp: now(),
                        }
                        .into();
                        return;
                    }
                    resumption.messages
                }
                None => settle_abandoned_tool_calls(messages),
            };
            let mut state = RunState { max_steps: max_steps as usize, steps: Vec::new(), usage: TextUsage::default() };
            let mut final_reason: Option<FinishReason> = None;
            let mut continuation_token: Option<String> = None;
            let mut previous: Option<PendingStep> = None;

            for number in 0..state.max_steps {
                let pending = state.pending(
                    number, &provider, &model, &instructions, &all_messages, &tools, &schema, options.as_ref(), timeout, context.as_ref(),
                );
                let environment = StepEnvironment {
                    provider: provider.clone(),
                    history: all_messages.clone(),
                    previous: previous.clone(),
                    continuation_token: continuation_token.clone(),
                    context: context.clone(),
                    attempt: AttemptSlot::default(),
                };
                let slot = environment.attempt.clone();
                let run: Next = {
                    let gateway = gateway.clone();
                    let invocation_id = invocation_id.clone();
                    Arc::new(move |step: PendingStep| {
                        let environment = environment.clone();
                        let gateway = gateway.clone();
                        let invocation_id = invocation_id.clone();
                        Box::pin(async move {
                            let request = environment.attempt(step).await?;
                            Ok(StepResult::streamed(gateway.generate_stream_step(invocation_id, request)))
                        })
                    })
                };

                let step_result = match pipeline(&middleware, run)(pending.clone()).await {
                    Ok(result) => result,
                    Err(error) => {
                        report_step_failure(context.as_ref(), &slot, &error).await;
                        Err(error)?;
                        unreachable!();
                    }
                };
                if step_result.stopped() {
                    final_reason = Some(FinishReason::Cancelled);
                    break;
                }

                let (mut items, mut step_result) = step_result.into_items();
                let mut reasoning_deltas: Vec<StreamEvent> = Vec::new();
                let mut unfinished_inputs: IndexMap<String, (String, String)> = IndexMap::new();
                let mut last_error: Option<events::Error> = None;
                let mut response: Option<StepResponse> = None;
                let mut streamed = true;

                loop {
                    let item = match items.try_next().await {
                        Ok(Some(item)) => item,
                        Ok(None) => break,
                        Err(error) => {
                            report_step_failure(context.as_ref(), &slot, &error).await;
                            Err(error)?;
                            unreachable!();
                        }
                    };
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

                if !step_result.is_resolved() {
                    step_result.resolve(response.clone());
                }

                // A provider may report an error in the stream itself rather than failing the request...
                let Some(mut result) = response else {
                    let error = Error::Stream(last_error.map(Box::new));
                    report_step_failure(context.as_ref(), &slot, &error).await;
                    Err(error)?;
                    unreachable!();
                };

                let attempt = attempted(&slot);
                let prepared = attempt.as_ref().map_or(pending, |a| a.step.clone());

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
                    for event in events_for(&invocation_id, provider.name(), &prepared.model, &result) {
                        yield event;
                    }
                }

                if result.reasoning.is_empty() {
                    result.reasoning = events::combine_reasoning(&reasoning_deltas);
                }

                state.steps.push(build_step(&result));
                if let Some(context) = &context {
                    context.record_step(build_step(&result));
                }
                report_step_completed(context.as_ref(), attempt.as_ref(), &result).await?;
                state.usage = state.usage.add(&result.usage);
                final_reason = Some(result.finish_reason);

                // Sub-agents stream their output as preliminary results while they run...
                let (tool_results, pending_approvals) = match early_step_tool_results(&result) {
                    Some(outcome) => outcome,
                    None => {
                        let (resolved, pending) = resolve_tool_calls(&result.tool_calls, &prepared.tools, prepared.is_final_step, repairs)?;
                        let mut results = Vec::new();
                        for call in resolved {
                            let tool = find_tool(&call.name, &prepared.tools).cloned();
                            let sub_agent = tool
                                .as_ref()
                                .filter(|_| !prepared.is_final_step)
                                .and_then(|tool| tool.sub_agent())
                                .filter(|agent| agent.schema().is_none());
                            match (tool, sub_agent) {
                                (Some(tool), Some(agent)) => {
                                    let mut run = stream_sub_agent(call.clone(), tool, agent, invocation_id.clone(), context.clone());
                                    while let Some(item) = run.try_next().await? {
                                        match item {
                                            SubAgentItem::Preliminary(event) => yield event,
                                            SubAgentItem::Settled(tool_result) => results.push(recorded_tool_result(tool_result, context.as_ref())),
                                        }
                                    }
                                }
                                _ => results.push(recorded_tool_result(
                                    tool_result_for(call, &prepared.tools, prepared.is_final_step, repairs, context.as_ref()).await?,
                                    context.as_ref(),
                                )),
                            }
                        }
                        (results, pending)
                    }
                };
                state.steps.last_mut().expect("step recorded").tool_results = tool_results.clone();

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

                if !pending_approvals.is_empty() {
                    yield events::ToolApprovalRequest {
                        id: event_id(),
                        invocation_id: Some(invocation_id.clone()),
                        pending_approvals,
                        steps: state.steps.clone(),
                        timestamp: now(),
                    }
                    .into();
                    break;
                }

                if tool_results.is_empty() && result.finish_reason != FinishReason::Continue {
                    break;
                }

                continuation_token = result.continuation_token.clone();
                previous = Some(prepared);
            }

            yield events::StreamEnd {
                id: event_id(),
                invocation_id: Some(invocation_id.clone()),
                reason: final_reason.unwrap_or(FinishReason::Stop).as_str().to_string(),
                usage: state.usage,
                steps: state.steps,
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
/// The results to continue with, and the calls that wait for approval and so pause the run.
async fn step_tool_results(
    result: &StepResponse,
    tools: &[Arc<dyn Tool>],
    is_final_step: bool,
    repairs: bool,
    context: Option<&RunContext>,
) -> Result<(Vec<ToolResult>, Vec<PendingApproval>), Error> {
    if let Some(outcome) = early_step_tool_results(result) {
        return Ok(outcome);
    }
    let (resolved, pending) = resolve_tool_calls(&result.tool_calls, tools, is_final_step, repairs)?;
    let mut results = Vec::new();
    for call in resolved {
        results.push(recorded_tool_result(tool_result_for(call, tools, is_final_step, repairs, context).await?, context));
    }
    Ok((results, pending))
}

/// PHP's `earlyStepToolResults()`: the outcome of a step whose tools need not run, if it is one.
fn early_step_tool_results(result: &StepResponse) -> Option<(Vec<ToolResult>, Vec<PendingApproval>)> {
    if !result.pending_approvals.is_empty() {
        return Some((Vec::new(), result.pending_approvals.clone()));
    }
    if result.finish_reason != FinishReason::ToolCalls || result.tool_calls.is_empty() {
        return Some((Vec::new(), Vec::new()));
    }
    None
}

/// How much more of a sub-agent's output must be written before it is reported again: each
/// report restates the whole output, so one per delta would grow the stream quadratically.
const PRELIMINARY_OUTPUT_BYTES: usize = 240;

enum SubAgentItem {
    /// The output a still running sub-agent has written so far.
    Preliminary(StreamEvent),
    /// The result the sub-agent's tool call settled on.
    Settled(ToolResult),
}

/// Await `future` as tool call `parent.1` of run `parent.0`, when there is a run.
async fn within_parent<F: std::future::Future>(parent: &Option<(String, String)>, future: F) -> F::Output {
    match parent {
        Some((invocation_id, tool_invocation_id)) => {
            crate::support::within_parent_invocation(invocation_id.clone(), Some(tool_invocation_id.clone()), future).await
        }
        None => future.await,
    }
}

/// PHP's `executeAgentToolStreaming()` and `preliminaryToolResults()`: stream a sub-agent,
/// reporting its output as preliminary results, then settle its tool call. Every resumption of
/// the sub-agent's run, not only the first, sees this tool call as its parent. Only the
/// sub-agent itself can fail the call; a listener's error fails the run.
fn stream_sub_agent(
    call: ToolCall,
    tool: Arc<dyn Tool>,
    agent: Arc<dyn crate::Agent>,
    invocation_id: String,
    context: Option<RunContext>,
) -> BoxStream<'static, Result<SubAgentItem, Error>> {
    try_stream! {
        let tool_invocation_id = crate::support::uuid();
        if let Some(context) = &context {
            context.invoking_tool(&tool, &call.arguments, &tool_invocation_id).await?;
        }
        let parent = context.as_ref().map(|context| (context.invocation_id.clone(), tool_invocation_id.clone()));
        let started = Instant::now();
        let prompt = crate::promptable::PendingAgentPrompt::new(agent, crate::tool::agent_task(&call.arguments));

        let mut deltas: Vec<StreamEvent> = Vec::new();
        let (mut written, mut reported_at) = (0, 0);
        let outcome: Result<String, Error> = match within_parent(&parent, crate::promptable::PendingAgentStream::from(prompt).start()).await {
            Err(error) => Err(error),
            Ok(mut stream) => loop {
                match within_parent(&parent, stream.next()).await {
                    None => break Ok(stream.text.clone().unwrap_or_default()),
                    Some(Err(error)) => break Err(error),
                    // A sub-agent writing a tool's input has not changed its output...
                    Some(Ok(StreamEvent::ToolInputStart(_) | StreamEvent::ToolInputDelta(_) | StreamEvent::ToolInputError(_))) => {}
                    Some(Ok(event)) => {
                        if let StreamEvent::TextDelta(delta) = &event {
                            written += delta.delta.len();
                            deltas.push(event.clone());
                            if written - reported_at < PRELIMINARY_OUTPUT_BYTES {
                                continue;
                            }
                        }
                        reported_at = written;
                        let output = result(&call, Value::String(events::combine_text(&deltas)), false);
                        yield SubAgentItem::Preliminary(
                            events::ToolResult {
                                id: event_id(),
                                invocation_id: Some(invocation_id.clone()),
                                successful: output.successful(),
                                error: output.error().map(str::to_string),
                                tool_result: output,
                                denied: false,
                                preliminary: true,
                                timestamp: now(),
                            }
                            .into(),
                        );
                    }
                }
            },
        };

        match outcome {
            Ok(text) => {
                let output = Value::String(text);
                if let Some(context) = &context {
                    context.tool_invoked(&tool, &call.arguments, &output, &tool_invocation_id, elapsed_ms(started)).await?;
                }
                yield SubAgentItem::Settled(result(&call, output, false));
            }
            Err(error) => {
                let message = error.to_string();
                if let Some(context) = &context {
                    context.tool_failed(&tool, &call.arguments, &message, &tool_invocation_id, elapsed_ms(started)).await?;
                }
                yield SubAgentItem::Settled(failed(&call, format!("The tool call failed: {message}")));
            }
        }
    }
    .boxed()
}

/// PHP's `resolveToolCalls()`: the calls to run now, and the approvals the others wait for.
fn resolve_tool_calls<'a>(
    calls: &'a [ToolCall],
    tools: &[Arc<dyn Tool>],
    is_final_step: bool,
    repairs: bool,
) -> Result<(Vec<&'a ToolCall>, Vec<PendingApproval>), Error> {
    let mut resolved = Vec::new();
    let mut pending = Vec::new();
    for call in calls {
        let tool = find_tool(&call.name, tools);
        if let Some(approval) = tool.as_ref().and_then(|tool| approval_for_call(tool.as_ref(), call)) {
            pending.push(PendingApproval { id: call.id.clone(), tool: call.name.clone(), arguments: call.arguments.clone(), reason: approval.reason });
            continue;
        }
        if tool.is_none() && !is_final_step && !repairs {
            return Err(Error::NoSuchTool(call.name.clone()));
        }
        resolved.push(call);
    }
    Ok((resolved, pending))
}

fn approval_for_call(tool: &dyn Tool, call: &ToolCall) -> Option<Approval> {
    crate::tool::approval_for(tool, &ToolRequest::new(call.arguments.clone()).with_ids(Some(call.id.clone()), None))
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

use crate::provider_tools::{ProviderTool, find_tool};

/// PHP's `ensureSingleToolSearch()` and `toolsSupportedBy()`: at most one tool search wrapper,
/// then only the provider tools the provider runs, a tool search it cannot run unwrapped into
/// its deferred tools.
fn tools_supported_by(provider: &Provider, tools: Vec<Arc<dyn Tool>>) -> Result<Vec<Arc<dyn Tool>>, Error> {
    if tools.iter().filter(|tool| matches!(tool.provider_tool(), Some(ProviderTool::ToolSearch(_)))).count() > 1 {
        return Err(Error::Logic("Only a single tool search wrapper may be registered per request.".into()));
    }
    let mut supported = Vec::new();
    for tool in tools {
        match tool.provider_tool() {
            None => supported.push(tool.clone()),
            Some(provider_tool) if provider.supports_provider_tool(provider_tool) => supported.push(tool.clone()),
            Some(ProviderTool::ToolSearch(search)) => supported.extend(search.tools.iter().cloned()),
            Some(_) => {}
        }
    }
    Ok(supported)
}

fn available_tool_names(tools: &[Arc<dyn Tool>]) -> String {
    let names: Vec<String> = tools.iter().filter(|t| t.provider_tool().is_none()).map(|t| t.name()).collect();
    if names.is_empty() { "none".into() } else { names.join(", ") }
}

async fn tool_result_for(
    call: &ToolCall,
    tools: &[Arc<dyn Tool>],
    is_final_step: bool,
    repairs: bool,
    context: Option<&RunContext>,
) -> Result<ToolResult, Error> {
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
    execute_tool(call, tool, &call.arguments, context).await
}

/// PHP's `recordedToolResult()`: answer the recorded step with the result its tool produced.
fn recorded_tool_result(result: ToolResult, context: Option<&RunContext>) -> ToolResult {
    if let Some(context) = context {
        context.record_tool_result(result.clone());
    }
    result
}

/// Run `tool` for `call` with `arguments`, reporting its events. A tool error becomes a failed
/// result for the model; an error from an event listener fails the run.
async fn execute_tool(
    call: &ToolCall,
    tool: &Arc<dyn Tool>,
    arguments: &Map<String, Value>,
    context: Option<&RunContext>,
) -> Result<ToolResult, Error> {
    let call = &ToolCall { arguments: arguments.clone(), ..call.clone() };
    match invoke_tool(tool, &call.arguments, Some(&call.id), context).await {
        Ok(output) => Ok(result(call, Value::String(output), false)),
        Err(Error::ToolExecution(message)) => Ok(failed(call, format!("The tool call failed: {message}"))),
        Err(error) => Err(error),
    }
}

/// PHP's `InvokesTools::executeTool()`: run `tool` with `arguments`, reporting `InvokingTool`
/// and then `ToolInvoked` or `ToolFailed` through `context`, with no events when there is none.
/// Any agent prompted while the tool runs is a child of this tool call. Only the handler can
/// fail the call: its error is reported and returned as [`Error::ToolExecution`], while an error
/// from a listener is returned as it is and never reported as a tool failure.
pub async fn invoke_tool(
    tool: &Arc<dyn Tool>,
    arguments: &Map<String, Value>,
    tool_call_id: Option<&str>,
    context: Option<&RunContext>,
) -> Result<String, Error> {
    let tool_invocation_id = crate::support::uuid();
    if let Some(context) = context {
        context.invoking_tool(tool, arguments, &tool_invocation_id).await?;
    }
    let started = Instant::now();
    let request = ToolRequest::new(arguments.clone()).with_ids(tool_call_id.map(str::to_string), Some(tool_invocation_id.clone()));
    let handled = match context {
        Some(context) => {
            crate::support::within_parent_invocation(context.invocation_id.clone(), Some(tool_invocation_id.clone()), tool.handle(request)).await
        }
        None => tool.handle(request).await,
    };
    // Validation failures are returned to the model so it can correct the arguments and retry...
    let handled = match handled {
        Err(error) if error.is_validation() => Ok(error.message().to_string()),
        other => other,
    };
    match handled {
        Ok(output) => {
            if let Some(context) = context {
                context.tool_invoked(tool, arguments, &Value::String(output.clone()), &tool_invocation_id, elapsed_ms(started)).await?;
            }
            Ok(output)
        }
        Err(error) => {
            if let Some(context) = context {
                context.tool_failed(tool, arguments, error.message(), &tool_invocation_id, elapsed_ms(started)).await?;
            }
            Err(Error::ToolExecution(error.message().to_string()))
        }
    }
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
    super::approvals::settle_abandoned_tool_calls(messages, false)
}

/// Run a tool a person approved on resume.
pub(crate) async fn run_approved_tool(
    call: &ToolCall,
    tool: &Arc<dyn Tool>,
    arguments: &Map<String, Value>,
    context: Option<&RunContext>,
) -> Result<ToolResult, Error> {
    execute_tool(call, tool, arguments, context).await
}

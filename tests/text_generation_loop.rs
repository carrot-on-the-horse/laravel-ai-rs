//! Ported from tests/Unit/Gateway/TextGenerationLoopTest.php.
//!
//! PHP's `TextGenerationLoopFakeGateway` is [`FakeGateway`], which also answers which provider
//! tools its provider runs (PHP mocks a provider implementing the `Supports*` contracts). PHP's
//! loop arguments are a `LoopInput`, its approval decisions a `Resume`. Tool calls name the
//! tools' Rust names. PHP's `Double` sub-agents are [`SubAgent`]s on a `subagent` driver
//! registered with `AiManager::extend`, scripted with the events their steps stream. A RunContext
//! reports through the application's dispatcher, recorded with `event::fake()`.
//!
//! A Rust sub-agent's stream always ends with its own `StreamEnd`, which reports the output once
//! more, so "a sub-agent reports its output again once it has written enough of it" sees the
//! output at 300, 600 and then 600 bytes where PHP's scripted stream stops at 600.
//!
//! Skipped:
//! - "it preserves the generation loop protected extension signatures": PHP subclasses the loop
//!   to override its protected methods; a Rust struct has no subclasses.
//! - The `negative` case of "it clamps non-positive maxSteps to at least one turn": `max_steps`
//!   is unsigned, so only the `zero` case exists.

mod common;

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use laravel::event;
use laravel::stream::{BoxStream, StreamExt};
use laravel::testing::prelude::*;
use laravel_ai_rs::approvals::{Approval, Decision, Decisions};
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::events::{InvokingTool, RunContext, ToolInvoked};
use laravel_ai_rs::gateway::approvals::validate_approval;
use laravel_ai_rs::gateway::text_loop::{LoopInput, Resume, TextGenerationLoop};
use laravel_ai_rs::gateway::{StepContext, StepRequest, StepResponse, TextGateway, TextGenerationOptions};
use laravel_ai_rs::manager::AiManager;
use laravel_ai_rs::messages::{Message, ToolResultMessage};
use laravel_ai_rs::provider_tools::{CodeExecution, ProviderTool, ToolSearch, WebFetch, WebSearch};
use laravel_ai_rs::providers::Provider;
use laravel_ai_rs::responses::TextResponse;
use laravel_ai_rs::responses::data::{FinishReason, Meta, TextUsage, ToolCall, ToolResult};
use laravel_ai_rs::streaming::StepItem;
use laravel_ai_rs::streaming::events::{self as stream_events, StreamEvent};
use laravel_ai_rs::{Agent, AgentTool, Error, Tool, ToolApprovalExt, ToolError, ToolRequest};
use serde_json::{Map, Value, json};

// --- Fixtures --------------------------------------------------------------------------------

type ScriptedStream = (Vec<StreamEvent>, Option<StepResponse>);

/// `TextGenerationLoopFakeGateway`.
#[derive(Default)]
struct FakeGateway {
    steps: Mutex<VecDeque<StepResponse>>,
    streams: Mutex<VecDeque<ScriptedStream>>,
    generate_calls: AtomicUsize,
    stream_calls: AtomicUsize,
    contexts: Mutex<Vec<StepContext>>,
    messages: Mutex<Vec<Vec<Message>>>,
    tools: Mutex<Vec<Vec<Arc<dyn Tool>>>>,
    /// The provider tools its provider runs, by name.
    supports: Vec<&'static str>,
}

impl FakeGateway {
    fn new(steps: Vec<StepResponse>) -> Arc<Self> {
        Arc::new(Self { steps: Mutex::new(steps.into()), ..Self::default() })
    }

    fn streaming(streams: Vec<ScriptedStream>) -> Arc<Self> {
        Arc::new(Self { streams: Mutex::new(streams.into()), ..Self::default() })
    }

    fn generate_calls(&self) -> usize {
        self.generate_calls.load(Ordering::SeqCst)
    }

    fn stream_calls(&self) -> usize {
        self.stream_calls.load(Ordering::SeqCst)
    }

    fn record(&self, request: &StepRequest) {
        self.contexts.lock().unwrap().push(request.context.clone());
        self.messages.lock().unwrap().push(request.messages.clone());
        self.tools.lock().unwrap().push(request.tools.clone());
    }
}

#[async_trait::async_trait]
impl TextGateway for FakeGateway {
    async fn generate_text_step(&self, request: StepRequest) -> Result<StepResponse, Error> {
        self.generate_calls.fetch_add(1, Ordering::SeqCst);
        self.record(&request);
        Ok(self.steps.lock().unwrap().pop_front().expect("a scripted step"))
    }

    fn generate_stream_step(self: Arc<Self>, _invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
        self.stream_calls.fetch_add(1, Ordering::SeqCst);
        self.record(&request);
        let (events, result) = self.streams.lock().unwrap().pop_front().expect("a scripted stream");
        let items: Vec<Result<StepItem, Error>> =
            events.into_iter().map(|event| Ok(StepItem::Event(event))).chain([Ok(StepItem::Finished(result))]).collect();
        laravel::stream::iter(items).boxed()
    }

    fn supports_provider_tool(&self, tool: ProviderTool<'_>) -> bool {
        self.supports.contains(&tool.name())
    }
}

/// `textGenerationLoopProvider()`: a provider named `fake` that runs no provider tools.
fn provider(gateway: &Arc<FakeGateway>) -> Arc<Provider> {
    let Value::Object(config) = json!({"name": "fake", "driver": "fake"}) else { unreachable!() };
    Arc::new(Provider::new(config, gateway.clone()))
}

fn text_loop(gateway: &Arc<FakeGateway>) -> TextGenerationLoop {
    TextGenerationLoop::new(gateway.clone())
}

fn input(gateway: &Arc<FakeGateway>, messages: Vec<Message>, tools: Vec<Arc<dyn Tool>>, options: Option<TextGenerationOptions>) -> LoopInput {
    let mut input = LoopInput::new(provider(gateway), "model");
    input.messages = messages;
    input.tools = tools;
    input.options = options;
    input
}

fn max_steps(steps: u32) -> Option<TextGenerationOptions> {
    Some(TextGenerationOptions { max_steps: Some(steps), ..Default::default() })
}

fn meta() -> Meta {
    Meta::new("fake", "model")
}

fn step(text: &str, tool_calls: Vec<ToolCall>, finish_reason: FinishReason) -> StepResponse {
    StepResponse::new(text, tool_calls, finish_reason, TextUsage::default(), meta())
}

fn done() -> StepResponse {
    step("done", vec![], FinishReason::Stop)
}

fn call(id: &str, name: &str, arguments: Value) -> ToolCall {
    let Value::Object(arguments) = arguments else { panic!("arguments must be an object") };
    ToolCall::new(id, name, arguments).with_result_id(id)
}

fn value(value: &str) -> Value {
    json!({"value": value})
}

fn tool_result(id: &str, name: &str, result: &str) -> ToolResult {
    ToolResult::new(id, name, Map::new(), result).with_result_id(id)
}

fn decisions<D: Into<Decision>>(pairs: impl IntoIterator<Item = (&'static str, D)>) -> Resume {
    Resume::new(Decisions::new(pairs).unwrap())
}

fn tool_call_event(tool_call: &ToolCall) -> StreamEvent {
    stream_events::ToolCall { id: "tool-call-event".into(), invocation_id: None, tool_call: tool_call.clone(), timestamp: 0 }.into()
}

fn text_delta(message_id: &str, delta: &str) -> StreamEvent {
    stream_events::TextDelta { id: "text-delta".into(), invocation_id: None, message_id: message_id.into(), delta: delta.into(), timestamp: 0 }.into()
}

fn tool_input_start(tool_id: &str, tool_name: &str) -> StreamEvent {
    stream_events::ToolInputStart { id: "input-start".into(), invocation_id: None, tool_id: tool_id.into(), tool_name: tool_name.into(), timestamp: 0 }.into()
}

fn tool_input_delta(tool_id: &str, delta: &str) -> StreamEvent {
    stream_events::ToolInputDelta { id: "input-delta".into(), invocation_id: None, tool_id: tool_id.into(), delta: delta.into(), timestamp: 0 }.into()
}

fn error_event() -> stream_events::Error {
    stream_events::Error {
        id: "error-1".into(),
        invocation_id: None,
        kind: "server_error".into(),
        message: "Server overloaded".into(),
        recoverable: false,
        metadata: None,
        usage: None,
        timestamp: 0,
    }
}

/// `TextGenerationLoopCountingTool`.
#[derive(Default)]
struct CountingTool {
    calls: AtomicUsize,
}

impl CountingTool {
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

#[async_trait::async_trait]
impl Tool for CountingTool {
    fn name(&self) -> String {
        "TextGenerationLoopCountingTool".into()
    }

    fn description(&self) -> String {
        "Counts invocations.".into()
    }

    async fn handle(&self, _request: ToolRequest) -> Result<String, ToolError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Ok("counted".into())
    }
}

const COUNTING: &str = "TextGenerationLoopCountingTool";
const APPROVABLE: &str = "TextGenerationLoopApprovableTool";

/// `TextGenerationLoopApprovableTool`.
#[derive(Default)]
struct ApprovableTool {
    calls: AtomicUsize,
    handled_arguments: Mutex<Vec<Value>>,
    approval_tool_call_id: Mutex<Option<String>>,
}

impl ApprovableTool {
    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn handled_arguments(&self) -> Vec<Value> {
        self.handled_arguments.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl Tool for ApprovableTool {
    fn name(&self) -> String {
        APPROVABLE.into()
    }

    fn description(&self) -> String {
        "Counts invocations.".into()
    }

    fn approvable(&self) -> bool {
        true
    }

    fn needs_approval(&self, request: &ToolRequest) -> Option<Approval> {
        *self.approval_tool_call_id.lock().unwrap() = request.tool_call_id().map(str::to_string);
        Some(Approval::required(Some("Needs a human")))
    }

    async fn handle(&self, request: ToolRequest) -> Result<String, ToolError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        self.handled_arguments.lock().unwrap().push(Value::Object(request.all().clone()));
        Ok(format!("handled {}", request.get("value").and_then(Value::as_str).unwrap_or_default()))
    }
}

/// `TextGenerationLoopRepairingAgent` (`#[RepairToolCalls]`).
struct RepairingAgent;

impl Agent for RepairingAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn repair_tool_calls(&self) -> bool {
        true
    }
}

/// `TextGenerationLoopAgent`.
struct PlainAgent;

impl Agent for PlainAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }
}

fn with_agent(agent: impl Agent, steps: Option<u32>) -> Option<TextGenerationOptions> {
    Some(TextGenerationOptions { max_steps: steps, agent: Some(Arc::new(agent)), ..Default::default() })
}

fn dyn_tool<T: Tool>(tool: &Arc<T>) -> Arc<dyn Tool> {
    tool.clone()
}

/// Run a stream to its end, keeping the events it yielded before any error.
async fn drain(mut stream: BoxStream<'static, Result<StreamEvent, Error>>) -> (Vec<StreamEvent>, Option<Error>) {
    let mut events = Vec::new();
    loop {
        match stream.next().await {
            Some(Ok(event)) => events.push(event),
            Some(Err(error)) => return (events, Some(error)),
            None => return (events, None),
        }
    }
}

async fn stream_events(stream: BoxStream<'static, Result<StreamEvent, Error>>) -> Vec<StreamEvent> {
    let (events, error) = drain(stream).await;
    if let Some(error) = error {
        panic!("the stream failed: {error}");
    }
    events
}

fn tool_results(events: &[StreamEvent]) -> Vec<&stream_events::ToolResult> {
    events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::ToolResult(result) => Some(result),
            _ => None,
        })
        .collect()
}

fn count(events: &[StreamEvent], kind: &str) -> usize {
    events.iter().filter(|event| event.kind() == kind).count()
}

fn kinds(events: &[StreamEvent]) -> Vec<&str> {
    events.iter().map(StreamEvent::kind).collect()
}

fn stream_end(events: &[StreamEvent]) -> &stream_events::StreamEnd {
    events
        .iter()
        .find_map(|event| match event {
            StreamEvent::StreamEnd(end) => Some(end),
            _ => None,
        })
        .expect("a stream end")
}

fn result_for<'a>(response: &'a TextResponse, id: &str) -> &'a ToolResult {
    response.tool_results.iter().find(|result| result.id == id).unwrap_or_else(|| panic!("no tool result {id}"))
}

fn tool_result_message(message: &Message) -> &ToolResultMessage {
    match message {
        Message::ToolResult(message) => message,
        other => panic!("expected a tool result message, got {other:?}"),
    }
}

fn user_content(message: &Message) -> &str {
    match message {
        Message::User(message) => &message.content,
        other => panic!("expected a user message, got {other:?}"),
    }
}

fn app() -> Application {
    common::configure()
        .with_config(|config, _| {
            config.section_mut::<AiConfig>().provider_mut("subagent").insert("driver".into(), "subagent".into());
        })
        .create()
}

// --- Approvals -------------------------------------------------------------------------------

#[laravel::test(app = app)]
async fn it_pauses_gated_tool_calls_without_executing_them_while_running_ungated_calls_immediately(_app: Application) {
    let gated = Arc::new(ApprovableTool::default());
    let ungated = Arc::new(CountingTool::default());
    let gateway = FakeGateway::new(vec![step(
        "",
        vec![call("call-gated", APPROVABLE, value("danger")), call("call-ungated", COUNTING, json!({}))],
        FinishReason::ToolCalls,
    )]);

    let response = text_loop(&gateway).generate(input(&gateway, vec![], vec![dyn_tool(&gated), dyn_tool(&ungated)], max_steps(2))).await.unwrap();

    assert_eq!(gated.calls(), 0);
    assert_eq!(ungated.calls(), 1);
    assert_eq!(gateway.generate_calls(), 1);
    assert!(response.has_pending_approvals());
    assert_eq!(response.pending_approvals.len(), 1);
    assert_eq!(response.pending_approvals[0].id, "call-gated");
    assert_eq!(response.tool_calls.len(), 2);
    assert_eq!(response.tool_results.len(), 1);
    assert_eq!(response.tool_results[0].id, "call-ungated");
    assert_eq!(response.tool_results[0].result, "counted");
    assert_eq!(gated.approval_tool_call_id.lock().unwrap().as_deref(), Some("call-gated"));
}

#[laravel::test(app = app)]
async fn it_resumes_a_mixed_batch_of_approved_edited_and_rejected_calls(_app: Application) {
    let tool = Arc::new(ApprovableTool::default());
    let calls = vec![
        call("call-1", APPROVABLE, value("approved")),
        call("call-2", APPROVABLE, value("original")),
        call("call-3", APPROVABLE, value("blocked")),
    ];
    let gateway = FakeGateway::new(vec![done()]);
    let Value::Object(edited) = value("edited") else { unreachable!() };

    let response = text_loop(&gateway)
        .generate_resuming(
            input(&gateway, vec![Message::assistant_with_tool_calls("", calls)], vec![dyn_tool(&tool)], max_steps(2)),
            Some(decisions([
                ("call-1", Decision::approve()),
                ("call-2", Decision::edit(edited)),
                ("call-3", Decision::reject(Some("Not that file"))),
            ])),
        )
        .await
        .unwrap();

    assert_eq!(tool.calls(), 2);
    assert_eq!(tool.handled_arguments(), [value("approved"), value("edited")]);
    assert_eq!(gateway.generate_calls(), 1);
    assert!(!response.has_pending_approvals());
    assert_eq!(response.tool_results.len(), 3);
    assert_eq!(result_for(&response, "call-1").result, "handled approved");
    assert_eq!(result_for(&response, "call-2").result, "handled edited");
    assert_eq!(result_for(&response, "call-3").result, "Not that file");
    assert_eq!(response.text, "done");
}

#[laravel::test(app = app)]
async fn mismatched_or_stale_approval_decisions_are_rejected(_app: Application) {
    let tool = Arc::new(ApprovableTool::default());
    let gateway = FakeGateway::new(vec![]);

    // A decision naming an id that is not pending does not match.
    let error = text_loop(&gateway)
        .generate_resuming(
            input(&gateway, vec![Message::assistant_with_tool_calls("", vec![call("call-1", APPROVABLE, value("pending"))])], vec![dyn_tool(&tool)], max_steps(2)),
            Some(decisions([("call-2", Decision::approve())])),
        )
        .await
        .unwrap_err();
    assert!(matches!(error, Error::ApprovalMismatch { .. }), "{error:?}");

    // An approval arriving after the gated call already has a result is stale.
    let settled = call("call-1", APPROVABLE, value("approved"));
    let mut result = tool_result("call-1", APPROVABLE, "handled approved");
    result.arguments = settled.arguments.clone();
    let error = text_loop(&gateway)
        .generate_resuming(
            input(
                &gateway,
                vec![Message::assistant_with_tool_calls("", vec![settled]), Message::ToolResult(ToolResultMessage { tool_results: vec![result] })],
                vec![dyn_tool(&tool)],
                max_steps(2),
            ),
            Some(decisions([("*", Decision::approve())])),
        )
        .await
        .unwrap_err();
    assert!(matches!(&error, Error::ApprovalMismatch { message, .. } if message == "There are no tool calls pending approval."), "{error:?}");
}

#[laravel::test(app = app)]
async fn it_emits_streamed_approval_requests_without_executing_gated_tools(_app: Application) {
    let tool = Arc::new(ApprovableTool::default());
    let tool_call = call("call-1", APPROVABLE, value("danger"));
    let gateway = FakeGateway::streaming(vec![(
        vec![tool_call_event(&tool_call)],
        Some(step("", vec![tool_call.clone()], FinishReason::ToolCalls)),
    )]);

    let events = stream_events(text_loop(&gateway).stream("invocation-1".into(), input(&gateway, vec![], vec![dyn_tool(&tool)], max_steps(2)))).await;

    let approvals: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::ToolApprovalRequest(request) => Some(request),
            _ => None,
        })
        .collect();
    assert_eq!(tool.calls(), 0);
    assert_eq!(approvals.len(), 1);
    assert_eq!(approvals[0].pending_approvals[0].id, "call-1");
    assert_eq!(count(&events, "tool_result"), 0);
    assert_eq!(count(&events, "stream_end"), 1);
}

#[laravel::test(app = app)]
async fn it_fails_a_streamed_tool_input_that_the_step_never_called(_app: Application) {
    let tool_call = call("call-done", "search", json!({"q": "a"}));
    let gateway = FakeGateway::streaming(vec![(
        vec![
            tool_input_start("call-done", "search"),
            tool_input_delta("call-done", r#"{"q":"a"}"#),
            tool_call_event(&tool_call),
            tool_input_start("call-cut", "search"),
            tool_input_delta("call-cut", r#"{"q":"#),
        ],
        Some(step("", vec![], FinishReason::Length)),
    )]);

    let events = stream_events(text_loop(&gateway).stream("invocation-1".into(), input(&gateway, vec![], vec![], None))).await;

    assert_eq!(
        kinds(&events),
        ["tool_input_start", "tool_input_delta", "tool_call", "tool_input_start", "tool_input_delta", "tool_input_error", "stream_end"]
    );
    let StreamEvent::ToolInputError(error) = &events[5] else { unreachable!() };
    assert_eq!(error.tool_id, "call-cut");
    assert_eq!(error.tool_name, "search");
    assert_eq!(error.input, r#"{"q":"#);
    assert_eq!(error.error, "This tool call was not executed because its input did not complete.");
}

#[laravel::test(app = app)]
async fn it_fails_an_unfinished_tool_input_once_in_the_step_that_started_it(_app: Application) {
    let tool = Arc::new(CountingTool::default());
    let tool_call = call("call-done", COUNTING, json!({}));
    let gateway = FakeGateway::streaming(vec![
        (vec![tool_input_start("call-cut", "search"), tool_call_event(&tool_call)], Some(step("", vec![tool_call.clone()], FinishReason::ToolCalls))),
        (vec![text_delta("message-2", "done")], Some(done())),
    ]);

    let events = stream_events(text_loop(&gateway).stream("invocation-1".into(), input(&gateway, vec![], vec![dyn_tool(&tool)], max_steps(2)))).await;

    assert_eq!(kinds(&events), ["tool_input_start", "tool_call", "tool_input_error", "tool_result", "text_delta", "stream_end"]);
}

#[laravel::test(app = app)]
async fn it_does_not_fail_a_streamed_tool_input_when_the_step_errors(_app: Application) {
    let gateway = FakeGateway::streaming(vec![(vec![tool_input_start("call-cut", "search"), error_event().into()], None)]);

    let (events, error) = drain(text_loop(&gateway).stream("invocation-1".into(), input(&gateway, vec![], vec![], None))).await;

    assert!(matches!(error, Some(Error::Stream(_))), "{error:?}");
    assert_eq!(count(&events, "tool_input_error"), 0);
}

#[laravel::test(app = app)]
async fn it_resumes_a_paused_step_running_only_the_still_pending_gated_call(_app: Application) {
    let gated = Arc::new(ApprovableTool::default());
    let ungated = Arc::new(CountingTool::default());
    let gateway = FakeGateway::new(vec![done()]);

    let response = text_loop(&gateway)
        .generate_resuming(
            input(
                &gateway,
                vec![
                    Message::assistant_with_tool_calls("", vec![call("call-gated", APPROVABLE, value("approved")), call("call-ungated", COUNTING, json!({}))]),
                    Message::ToolResult(ToolResultMessage { tool_results: vec![tool_result("call-ungated", COUNTING, "counted")] }),
                ],
                vec![dyn_tool(&gated), dyn_tool(&ungated)],
                max_steps(2),
            ),
            Some(decisions([("call-gated", Decision::approve())])),
        )
        .await
        .unwrap();

    let sent = gateway.messages.lock().unwrap()[0].clone();
    let answered = sent.iter().find_map(|message| match message {
        Message::ToolResult(message) => Some(message.tool_results.iter().map(|r| r.id.clone()).collect::<Vec<_>>()),
        _ => None,
    });
    assert_eq!(gated.calls(), 1);
    assert_eq!(ungated.calls(), 0);
    assert!(!response.has_pending_approvals());
    assert_eq!(response.tool_results.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(), ["call-gated", "call-ungated"]);
    assert_eq!(answered.unwrap(), ["call-gated", "call-ungated"]);
    assert_eq!(response.text, "done");
}

#[laravel::test(app = app)]
async fn a_bare_rejection_stops_the_loop_without_another_model_call(_app: Application) {
    let tool = Arc::new(ApprovableTool::default());
    let gateway = FakeGateway::new(vec![]);

    let response = text_loop(&gateway)
        .generate_resuming(
            input(&gateway, vec![Message::assistant_with_tool_calls("", vec![call("call-1", APPROVABLE, value("blocked"))])], vec![dyn_tool(&tool)], max_steps(2)),
            Some(decisions([("call-1", Decision::reject(None))])),
        )
        .await
        .unwrap();

    assert_eq!(tool.calls(), 0);
    assert_eq!(gateway.generate_calls(), 0);
    assert_eq!(response.tool_results.len(), 1);
    assert_eq!(response.tool_results[0].result, "The user rejected this tool call.");
}

#[laravel::test(app = app)]
async fn a_gated_tool_with_approval_disabled_executes_without_pausing(_app: Application) {
    let tool = Arc::new(ApprovableTool::default());
    let gateway = FakeGateway::new(vec![step("", vec![call("call-1", APPROVABLE, value("safe"))], FinishReason::ToolCalls), done()]);

    let response =
        text_loop(&gateway).generate(input(&gateway, vec![], vec![dyn_tool(&tool).without_approval()], max_steps(2))).await.unwrap();

    assert_eq!(tool.calls(), 1);
    assert!(!response.has_pending_approvals());
    assert_eq!(response.text, "done");
}

#[laravel::test(app = app)]
async fn a_bare_rejection_beside_an_approved_call_records_the_executed_result_and_stops_the_loop(_app: Application) {
    let tool = Arc::new(ApprovableTool::default());
    let gateway = FakeGateway::new(vec![]);
    let recorded: Arc<Mutex<Option<Vec<ToolResult>>>> = Arc::default();
    let slot = recorded.clone();
    let mut resume = decisions([("call-1", Decision::approve()), ("call-2", Decision::reject(None))]);
    resume.recorder = Some(Arc::new(move |results: Vec<ToolResult>| {
        *slot.lock().unwrap() = Some(results);
        Box::pin(async { Ok(()) })
    }));

    let response = text_loop(&gateway)
        .generate_resuming(
            input(
                &gateway,
                vec![Message::assistant_with_tool_calls("", vec![call("call-1", APPROVABLE, value("approved")), call("call-2", APPROVABLE, value("blocked"))])],
                vec![dyn_tool(&tool)],
                max_steps(2),
            ),
            Some(resume),
        )
        .await
        .unwrap();

    assert_eq!(tool.calls(), 1);
    assert_eq!(gateway.generate_calls(), 0);
    assert_eq!(response.tool_results.len(), 2);
    assert_eq!(response.tool_results[0].result, "handled approved");
    assert_eq!(response.tool_results[1].result, "The user rejected this tool call.");
    let recorded = recorded.lock().unwrap().clone().expect("the results were recorded");
    assert_eq!(recorded.iter().find(|r| r.id == "call-1").unwrap().result, "handled approved");
}

#[laravel::test(app = app)]
async fn a_streamed_bare_rejection_stops_the_loop_even_beside_an_approved_call(_app: Application) {
    let tool = Arc::new(ApprovableTool::default());
    let gateway = FakeGateway::streaming(vec![]);

    let events = stream_events(text_loop(&gateway).stream_resuming(
        "invocation-1".into(),
        input(
            &gateway,
            vec![Message::assistant_with_tool_calls("", vec![call("call-1", APPROVABLE, value("approved")), call("call-2", APPROVABLE, value("blocked"))])],
            vec![dyn_tool(&tool)],
            max_steps(2),
        ),
        Some(decisions([("call-1", Decision::approve()), ("call-2", Decision::reject(None))])),
    ))
    .await;

    let results = tool_results(&events);
    assert_eq!(tool.calls(), 1);
    assert_eq!(gateway.stream_calls(), 0);
    assert_eq!(results.len(), 2);
    assert!(results.iter().find(|r| r.tool_result.id == "call-1").unwrap().successful);
    assert!(results.iter().find(|r| r.tool_result.id == "call-2").unwrap().denied);
    assert_eq!(count(&events, "stream_end"), 1);
}

#[laravel::test(app = app)]
async fn a_gate_that_has_relaxed_since_the_pause_can_still_be_resumed(_app: Application) {
    let tool = Arc::new(ApprovableTool::default());
    let gateway = FakeGateway::new(vec![done()]);

    let response = text_loop(&gateway)
        .generate_resuming(
            input(
                &gateway,
                vec![Message::assistant_with_tool_calls("", vec![call("call-1", APPROVABLE, value("approved"))])],
                vec![dyn_tool(&tool).without_approval()],
                max_steps(2),
            ),
            Some(decisions([("call-1", Decision::approve())])),
        )
        .await
        .unwrap();

    assert_eq!(tool.calls(), 1);
    assert!(!response.has_pending_approvals());
    assert_eq!(response.text, "done");
}

#[laravel::test(app = app)]
async fn a_relaxed_gate_with_no_decision_fails_closed_instead_of_auto_running_the_tool(_app: Application) {
    let tool = Arc::new(ApprovableTool::default());
    let gateway = FakeGateway::new(vec![done()]);

    let response = text_loop(&gateway)
        .generate_resuming(
            input(
                &gateway,
                vec![Message::assistant_with_tool_calls("", vec![call("call-1", APPROVABLE, value("approved"))])],
                vec![dyn_tool(&tool).without_approval()],
                max_steps(2),
            ),
            Some(Resume::new(Decisions::default())),
        )
        .await
        .unwrap();

    assert_eq!(tool.calls(), 0);
    assert_eq!(result_for(&response, "call-1").result, "The user rejected this tool call.");
}

#[laravel::test(app = app)]
async fn a_resumed_mixed_batch_merges_its_results_into_the_pause_turn_answering_message(_app: Application) {
    let gated = Arc::new(ApprovableTool::default());
    let ungated = Arc::new(CountingTool::default());
    let gateway = FakeGateway::new(vec![done()]);

    let response = text_loop(&gateway)
        .generate_resuming(
            input(
                &gateway,
                vec![
                    Message::assistant_with_tool_calls("", vec![call("call-ungated", COUNTING, json!({})), call("call-gated", APPROVABLE, value("approved"))]),
                    Message::ToolResult(ToolResultMessage { tool_results: vec![tool_result("call-ungated", COUNTING, "counted")] }),
                ],
                vec![dyn_tool(&gated), dyn_tool(&ungated)],
                max_steps(2),
            ),
            Some(decisions([("call-gated", Decision::approve())])),
        )
        .await
        .unwrap();

    let answers: Vec<_> = response.messages.iter().filter(|m| matches!(m, Message::ToolResult(_))).collect();
    assert_eq!(gated.calls(), 1);
    assert_eq!(ungated.calls(), 0);
    assert_eq!(answers.len(), 1);
    assert_eq!(tool_result_message(answers[0]).tool_results.len(), 2);
    assert_eq!(response.text, "done");
}

#[laravel::test(app = app)]
async fn a_plain_generation_settles_abandoned_pauses_before_calling_the_model_each_keeping_its_own_placeholder(_app: Application) {
    let tool = Arc::new(ApprovableTool::default());
    let gateway = FakeGateway::new(vec![step("Sure, moving on.", vec![], FinishReason::Stop)]);

    let response = text_loop(&gateway)
        .generate(input(
            &gateway,
            vec![
                Message::assistant_with_tool_calls("", vec![call("call-1", APPROVABLE, value("danger"))]),
                Message::user("Never mind, do something else."),
                Message::assistant_with_tool_calls("", vec![call("call-2", APPROVABLE, value("also danger"))]),
                Message::user("Never mind that either, just say hi."),
            ],
            vec![dyn_tool(&tool)],
            max_steps(2),
        ))
        .await
        .unwrap();

    let settled = gateway.messages.lock().unwrap()[0].clone();
    assert_eq!(tool.calls(), 0);
    assert_eq!(settled.len(), 6);
    let first = &tool_result_message(&settled[1]).tool_results[0];
    assert_eq!(first.id, "call-1");
    assert!(first.result.as_str().unwrap().contains("not approved"));
    assert_eq!(user_content(&settled[2]), "Never mind, do something else.");
    let second = &tool_result_message(&settled[4]).tool_results[0];
    assert_eq!(second.id, "call-2");
    assert!(second.result.as_str().unwrap().contains("not approved"));
    assert_eq!(user_content(&settled[5]), "Never mind that either, just say hi.");
    assert_eq!(response.text, "Sure, moving on.");
}

#[laravel::test(app = app)]
async fn a_default_decision_approves_every_gated_call_while_an_explicit_decision_overrides_it(_app: Application) {
    let gated = Arc::new(ApprovableTool::default());
    let ungated = Arc::new(CountingTool::default());
    let gateway = FakeGateway::new(vec![done()]);

    let response = text_loop(&gateway)
        .generate_resuming(
            input(
                &gateway,
                vec![Message::assistant_with_tool_calls(
                    "",
                    vec![call("call-1", APPROVABLE, value("approved")), call("call-2", APPROVABLE, value("blocked")), call("call-ungated", COUNTING, json!({}))],
                )],
                vec![dyn_tool(&gated), dyn_tool(&ungated)],
                max_steps(2),
            ),
            Some(decisions([("call-2", Decision::reject(Some("Wrong file"))), ("*", Decision::approve())])),
        )
        .await
        .unwrap();

    assert_eq!(gated.calls(), 1);
    assert_eq!(gated.handled_arguments(), [value("approved")]);
    assert_eq!(ungated.calls(), 0);
    assert!(!response.has_pending_approvals());
    assert_eq!(response.tool_results.len(), 3);
    assert_eq!(result_for(&response, "call-2").result, "Wrong file");
    assert_eq!(result_for(&response, "call-ungated").result, "This tool call was not executed because it was not pending approval.");
    assert_eq!(response.text, "done");
}

#[laravel::test(app = app)]
async fn a_default_decision_does_not_excuse_decisions_for_unknown_tool_calls(_app: Application) {
    let tool = Arc::new(ApprovableTool::default());
    let gateway = FakeGateway::new(vec![]);

    let error = text_loop(&gateway)
        .generate_resuming(
            input(&gateway, vec![Message::assistant_with_tool_calls("", vec![call("call-1", APPROVABLE, value("pending"))])], vec![dyn_tool(&tool)], max_steps(2)),
            Some(decisions([("call-2", Decision::approve()), ("*", Decision::approve())])),
        )
        .await
        .unwrap_err();

    assert!(matches!(error, Error::ApprovalMismatch { .. }), "{error:?}");
}

#[laravel::test(app = app)]
async fn a_streamed_default_rejection_marks_the_tool_results_as_unsuccessful(_app: Application) {
    let tool = Arc::new(ApprovableTool::default());
    let gateway = FakeGateway::streaming(vec![(vec![text_delta("message-1", "Understood.")], Some(step("Understood.", vec![], FinishReason::Stop)))]);

    let events = stream_events(text_loop(&gateway).stream_resuming(
        "invocation-1".into(),
        input(&gateway, vec![Message::assistant_with_tool_calls("", vec![call("call-1", APPROVABLE, value("blocked"))])], vec![dyn_tool(&tool)], max_steps(2)),
        Some(decisions([("*", Decision::reject(Some("Not now")))])),
    ))
    .await;

    let results = tool_results(&events);
    assert_eq!(tool.calls(), 0);
    assert_eq!(results.len(), 1);
    assert!(!results[0].successful);
    assert!(results[0].denied);
    assert_eq!(results[0].error.as_deref(), Some("Not now"));
    assert_eq!(count(&events, "stream_end"), 1);
}

// --- Steps -----------------------------------------------------------------------------------

const EXHAUSTED: &str = "The agent reached its maximum number of steps without running this tool call.";

#[laravel::test(app = app)]
async fn it_does_not_execute_tool_calls_on_the_final_generation_step(_app: Application) {
    let tool = Arc::new(CountingTool::default());
    let mut first = step("", vec![call("call-1", COUNTING, json!({}))], FinishReason::ToolCalls);
    first.continuation_token = Some("response-1".into());
    let gateway = FakeGateway::new(vec![first]);

    let response = text_loop(&gateway).generate(input(&gateway, vec![], vec![dyn_tool(&tool)], max_steps(1))).await.unwrap();

    assert_eq!(tool.calls(), 0);
    assert_eq!(gateway.generate_calls(), 1);
    assert!(gateway.contexts.lock().unwrap()[0].is_final_step);
    assert_eq!(response.tool_calls.len(), 1);
    assert_eq!(response.tool_results.len(), 1);
    assert_eq!(response.tool_results[0].result, EXHAUSTED);
    assert!(!response.tool_results[0].successful());
    assert_eq!(response.tool_results[0].error(), Some(EXHAUSTED));
    assert_eq!(response.steps.len(), 1);
    assert_eq!(response.steps[0].tool_results.len(), 1);
}

#[laravel::test(app = app)]
async fn it_preserves_the_exhausted_result_for_unknown_tools_without_the_repair_attribute(_app: Application) {
    let gateway = FakeGateway::new(vec![step("", vec![call("call-1", "MissingTool", json!({}))], FinishReason::ToolCalls)]);

    let response =
        text_loop(&gateway).generate(input(&gateway, vec![], vec![Arc::new(CountingTool::default())], max_steps(1))).await.unwrap();

    assert_eq!(gateway.generate_calls(), 1);
    assert!(gateway.contexts.lock().unwrap()[0].is_final_step);
    assert_eq!(response.tool_results.len(), 1);
    assert_eq!(response.tool_results[0].result, EXHAUSTED);
}

#[laravel::test(app = app)]
async fn it_holds_stream_end_until_the_streamed_tool_loop_is_complete(_app: Application) {
    let tool = Arc::new(CountingTool::default());
    let tool_call = call("call-1", COUNTING, json!({}));
    let mut first = StepResponse::new("", vec![tool_call.clone()], FinishReason::ToolCalls, TextUsage::new(10, 1), meta());
    first.continuation_token = Some("response-1".into());
    let mut second = StepResponse::new("Done", vec![], FinishReason::Stop, TextUsage::new(5, 2), meta());
    second.continuation_token = Some("response-2".into());
    let gateway = FakeGateway::streaming(vec![(vec![tool_call_event(&tool_call)], Some(first)), (vec![text_delta("message-1", "Done")], Some(second))]);

    let events = stream_events(text_loop(&gateway).stream("invocation-1".into(), input(&gateway, vec![], vec![dyn_tool(&tool)], max_steps(2)))).await;

    assert_eq!(tool.calls(), 1);
    assert_eq!(gateway.stream_calls(), 2);
    assert_eq!(count(&events, "stream_end"), 1);
    assert_eq!(count(&events, "tool_result"), 1);
    let end = stream_end(&events);
    assert_eq!(end.reason, FinishReason::Stop.as_str());
    assert_eq!(end.usage.input_tokens, 15);
    assert_eq!(end.usage.output_tokens, 3);
}

#[laravel::test(app = app)]
async fn it_does_not_execute_streamed_tool_calls_on_the_final_step(_app: Application) {
    let tool = Arc::new(CountingTool::default());
    let tool_call = call("call-1", COUNTING, json!({}));
    let mut first = StepResponse::new("", vec![tool_call.clone()], FinishReason::ToolCalls, TextUsage::new(10, 1), meta());
    first.continuation_token = Some("response-1".into());
    let gateway = FakeGateway::streaming(vec![(vec![tool_call_event(&tool_call)], Some(first))]);

    let events = stream_events(text_loop(&gateway).stream("invocation-1".into(), input(&gateway, vec![], vec![dyn_tool(&tool)], max_steps(1)))).await;

    let results = tool_results(&events);
    assert_eq!(tool.calls(), 0);
    assert_eq!(gateway.stream_calls(), 1);
    assert_eq!(results.len(), 1);
    assert!(!results[0].successful);
    assert_eq!(results[0].error.as_deref(), Some(EXHAUSTED));
    assert_eq!(count(&events, "stream_end"), 1);
}

#[laravel::test(app = app)]
async fn it_clamps_non_positive_maxsteps_to_at_least_one_turn(_app: Application) {
    let gateway = FakeGateway::new(vec![StepResponse::new("hi", vec![], FinishReason::Stop, TextUsage::new(1, 1), meta())]);

    let response = text_loop(&gateway).generate(input(&gateway, vec![], vec![], max_steps(0))).await.unwrap();

    assert_eq!(gateway.generate_calls(), 1);
    assert_eq!(response.text, "hi");
}

#[laravel::test(app = app)]
async fn it_accumulates_streamed_usage_across_multi_step_turns(_app: Application) {
    let tool = Arc::new(CountingTool::default());
    let tool_call = call("call-1", COUNTING, json!({}));
    let gateway = FakeGateway::streaming(vec![
        (vec![tool_call_event(&tool_call)], Some(StepResponse::new("", vec![tool_call.clone()], FinishReason::ToolCalls, TextUsage::new(10, 1), meta()))),
        (vec![text_delta("msg-1", "done")], Some(StepResponse::new("done", vec![], FinishReason::Stop, TextUsage::new(5, 2), meta()))),
    ]);

    let events = stream_events(text_loop(&gateway).stream("invocation-1".into(), input(&gateway, vec![], vec![dyn_tool(&tool)], max_steps(2)))).await;

    let end = stream_end(&events);
    assert_eq!(end.usage.input_tokens, 15);
    assert_eq!(end.usage.output_tokens, 3);
    assert_eq!(end.reason, FinishReason::Stop.as_str());
}

// --- Unknown tools and repairs ---------------------------------------------------------------

#[laravel::test(app = app)]
async fn it_throws_when_generation_tool_calls_do_not_match_local_tools(_app: Application) {
    let mut first = StepResponse::new("", vec![call("call-1", "MissingTool", json!({}))], FinishReason::ToolCalls, TextUsage::new(10, 1), meta());
    first.continuation_token = Some("response-1".into());
    let gateway = FakeGateway::new(vec![first]);

    let error = text_loop(&gateway).generate(input(&gateway, vec![], vec![], with_agent(PlainAgent, None))).await.unwrap_err();

    assert!(matches!(error, Error::NoSuchTool(_)), "{error:?}");
    assert_eq!(error.to_string(), "Model tried to call unavailable tool 'MissingTool'.");
}

#[laravel::test(app = app)]
async fn it_throws_when_streaming_tool_calls_do_not_match_local_tools(_app: Application) {
    let tool_call = call("call-1", "MissingTool", json!({}));
    let gateway = FakeGateway::streaming(vec![(
        vec![tool_call_event(&tool_call)],
        Some(StepResponse::new("", vec![tool_call.clone()], FinishReason::ToolCalls, TextUsage::new(10, 1), meta())),
    )]);

    let (_, error) = drain(text_loop(&gateway).stream("invocation-1".into(), input(&gateway, vec![], vec![], None))).await;

    assert!(matches!(error, Some(Error::NoSuchTool(_))), "{error:?}");
}

#[laravel::test(app = app)]
async fn it_repairs_missing_generation_tool_calls_for_agents_with_the_repair_attribute(_app: Application) {
    let tool = Arc::new(CountingTool::default());
    let gateway = FakeGateway::new(vec![
        step("", vec![call("call-1", "MissingTool", json!({}))], FinishReason::ToolCalls),
        step("Done", vec![], FinishReason::Stop),
    ]);

    let response = text_loop(&gateway)
        .generate(input(&gateway, vec![], vec![dyn_tool(&tool), Arc::new(WebSearch::new())], with_agent(RepairingAgent, Some(2))))
        .await
        .unwrap();

    assert_eq!(gateway.generate_calls(), 2);
    assert_eq!(response.text, "Done");
    assert_eq!(response.tool_results.len(), 1);
    assert_eq!(response.tool_results[0].result, "Tool 'MissingTool' does not exist. Available tools: TextGenerationLoopCountingTool.");
}

#[laravel::test(app = app)]
async fn it_budgets_an_implicit_step_for_a_repaired_tool_call(_app: Application) {
    let tool = Arc::new(CountingTool::default());
    let gateway = FakeGateway::new(vec![
        step("", vec![call("call-1", "MissingTool", json!({}))], FinishReason::ToolCalls),
        step("", vec![call("call-2", COUNTING, json!({}))], FinishReason::ToolCalls),
        step("Done", vec![], FinishReason::Stop),
    ]);

    let response = text_loop(&gateway).generate(input(&gateway, vec![], vec![dyn_tool(&tool)], with_agent(RepairingAgent, None))).await.unwrap();

    let contexts = gateway.contexts.lock().unwrap().clone();
    assert_eq!(gateway.generate_calls(), 3);
    assert!(!contexts[1].is_final_step);
    assert!(contexts[2].is_final_step);
    assert_eq!(tool.calls(), 1);
    assert_eq!(response.text, "Done");
}

#[laravel::test(app = app)]
async fn it_executes_local_tools_when_provider_hosted_tools_are_also_registered(_app: Application) {
    let tool = Arc::new(CountingTool::default());
    let gateway = FakeGateway::new(vec![step("", vec![call("call-1", COUNTING, json!({}))], FinishReason::ToolCalls), step("Done", vec![], FinishReason::Stop)]);

    let response =
        text_loop(&gateway).generate(input(&gateway, vec![], vec![Arc::new(WebSearch::new()), dyn_tool(&tool)], max_steps(2))).await.unwrap();

    assert_eq!(tool.calls(), 1);
    assert_eq!(gateway.generate_calls(), 2);
    assert_eq!(response.text, "Done");
}

#[laravel::test(app = app)]
async fn it_repairs_missing_streamed_tool_calls_for_agents_with_the_repair_attribute(_app: Application) {
    let tool = Arc::new(CountingTool::default());
    let missing = call("call-1", "MissingTool", json!({}));
    let tool_call = call("call-2", COUNTING, json!({}));
    let gateway = FakeGateway::streaming(vec![
        (vec![tool_call_event(&missing)], Some(step("", vec![missing.clone()], FinishReason::ToolCalls))),
        (vec![tool_call_event(&tool_call)], Some(step("", vec![tool_call.clone()], FinishReason::ToolCalls))),
        (vec![text_delta("message-1", "Done")], Some(step("Done", vec![], FinishReason::Stop))),
    ]);

    let events = stream_events(
        text_loop(&gateway).stream("invocation-1".into(), input(&gateway, vec![], vec![dyn_tool(&tool)], with_agent(RepairingAgent, None))),
    )
    .await;

    let results = tool_results(&events);
    assert_eq!(gateway.stream_calls(), 3);
    assert_eq!(tool.calls(), 1);
    assert_eq!(results.len(), 2);
    assert_eq!(results[0].tool_result.result, "Tool 'MissingTool' does not exist. Available tools: TextGenerationLoopCountingTool.");
    assert!(!results[0].successful);
    assert_eq!(results[0].error.as_deref(), results[0].tool_result.result.as_str());
    assert!(results[1].successful);
}

#[laravel::test(app = app)]
async fn it_reports_no_available_tools_while_repairing_missing_tool_calls(_app: Application) {
    let gateway = FakeGateway::new(vec![step("", vec![call("call-1", "MissingTool", json!({}))], FinishReason::ToolCalls), step("Done", vec![], FinishReason::Stop)]);

    let response = text_loop(&gateway).generate(input(&gateway, vec![], vec![], with_agent(RepairingAgent, Some(2)))).await.unwrap();

    assert_eq!(response.tool_results[0].result, "Tool 'MissingTool' does not exist. Available tools: none.");
}

#[laravel::test(app = app)]
async fn it_throws_when_an_approved_tool_is_unavailable_despite_the_repair_attribute(_app: Application) {
    let gateway = FakeGateway::new(vec![]);

    let error = text_loop(&gateway)
        .generate_resuming(
            input(&gateway, vec![Message::assistant_with_tool_calls("", vec![call("call-1", "MissingTool", json!({}))])], vec![], with_agent(RepairingAgent, None)),
            Some(decisions([("call-1", Decision::approve())])),
        )
        .await
        .unwrap_err();

    assert!(matches!(error, Error::NoSuchTool(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn it_throws_when_a_turn_completes_without_a_step_response(_app: Application) {
    let gateway = FakeGateway::streaming(vec![(vec![text_delta("message-1", "partial")], None)]);

    let (_, error) = drain(text_loop(&gateway).stream("invocation-1".into(), input(&gateway, vec![], vec![], None))).await;

    let error = error.expect("the stream failed");
    assert!(matches!(error, Error::Stream(None)), "{error:?}");
    assert_eq!(error.to_string(), "The provider ended the stream without completing the step.");
}

#[laravel::test(app = app)]
async fn it_yields_the_error_and_then_throws_it_when_a_turn_errors_without_a_stream_end(_app: Application) {
    let gateway = FakeGateway::streaming(vec![(vec![error_event().into()], None)]);

    let (events, error) = drain(text_loop(&gateway).stream("invocation-1".into(), input(&gateway, vec![], vec![], None))).await;

    // The consumer still sees the provider's own error event before the step fails...
    assert_eq!(count(&events, "stream_end"), 0);
    assert_eq!(events.iter().filter(|event| matches!(event, StreamEvent::Error(_))).count(), 1);
    let error = error.expect("the stream failed");
    assert!(matches!(&error, Error::Stream(Some(event)) if **event == error_event()), "{error:?}");
    assert_eq!(error.to_string(), "Server overloaded");
}

// --- Provider tools --------------------------------------------------------------------------

fn same_tools(sent: &[Arc<dyn Tool>], expected: &[Arc<dyn Tool>]) -> bool {
    sent.len() == expected.len() && sent.iter().zip(expected).all(|(a, b)| Arc::ptr_eq(a, b))
}

#[laravel::test(app = app)]
async fn it_sends_the_deferred_tools_as_regular_tools_when_the_provider_does_not_support_tool_search(_app: Application) {
    let gateway = FakeGateway::new(vec![done()]);
    let regular: Arc<dyn Tool> = Arc::new(CountingTool::default());
    let deferred: Arc<dyn Tool> = Arc::new(CountingTool::default());

    text_loop(&gateway)
        .generate(input(&gateway, vec![], vec![regular.clone(), Arc::new(ToolSearch::new([deferred.clone()]))], None))
        .await
        .unwrap();

    let sent = gateway.tools.lock().unwrap().clone();
    assert_eq!(sent.len(), 1);
    assert!(same_tools(&sent[0], &[regular, deferred]));
}

#[laravel::test(app = app)]
async fn it_sends_the_deferred_tools_as_regular_tools_on_a_streamed_generation_when_the_provider_does_not_support_tool_search(_app: Application) {
    let gateway = FakeGateway::streaming(vec![(vec![], Some(done()))]);
    let regular: Arc<dyn Tool> = Arc::new(CountingTool::default());
    let deferred: Arc<dyn Tool> = Arc::new(CountingTool::default());

    stream_events(text_loop(&gateway).stream(
        "invocation-1".into(),
        input(&gateway, vec![], vec![regular.clone(), Arc::new(ToolSearch::new([deferred.clone()]))], None),
    ))
    .await;

    let sent = gateway.tools.lock().unwrap().clone();
    assert_eq!(sent.len(), 1);
    assert!(same_tools(&sent[0], &[regular, deferred]));
}

#[laravel::test(app = app)]
async fn it_drops_provider_tools_the_provider_does_not_support_before_calling_the_gateway(_app: Application) {
    let gateway = Arc::new(FakeGateway { steps: Mutex::new([done()].into()), supports: vec!["WebSearch"], ..FakeGateway::default() });
    let regular: Arc<dyn Tool> = Arc::new(CountingTool::default());
    let web_search: Arc<dyn Tool> = Arc::new(WebSearch::new());

    text_loop(&gateway)
        .generate(input(
            &gateway,
            vec![],
            vec![regular.clone(), Arc::new(WebFetch::new()), web_search.clone(), Arc::new(CodeExecution::new())],
            None,
        ))
        .await
        .unwrap();

    let sent = gateway.tools.lock().unwrap().clone();
    assert!(same_tools(&sent[0], &[regular, web_search]));
}

fn tool_search_gateway(steps: Vec<StepResponse>) -> Arc<FakeGateway> {
    Arc::new(FakeGateway { steps: Mutex::new(steps.into()), supports: vec!["ToolSearch"], ..FakeGateway::default() })
}

#[laravel::test(app = app)]
async fn it_rejects_more_than_one_tool_search_wrapper_on_a_supporting_provider(_app: Application) {
    let gateway = tool_search_gateway(vec![]);
    let tools: Vec<Arc<dyn Tool>> = vec![
        Arc::new(CountingTool::default()),
        Arc::new(ToolSearch::new([Arc::new(CountingTool::default()) as Arc<dyn Tool>])),
        Arc::new(ToolSearch::new([Arc::new(CountingTool::default()) as Arc<dyn Tool>])),
    ];

    let error = text_loop(&gateway).generate(input(&gateway, vec![], tools, None)).await.unwrap_err();

    assert!(matches!(&error, Error::Logic(message) if message.contains("single tool search wrapper")), "{error:?}");
    assert_eq!(gateway.generate_calls(), 0);
}

#[laravel::test(app = app)]
async fn it_allows_a_single_tool_search_wrapper_on_a_supporting_provider(_app: Application) {
    let gateway = tool_search_gateway(vec![done()]);
    let tools: Vec<Arc<dyn Tool>> =
        vec![Arc::new(CountingTool::default()), Arc::new(ToolSearch::new([Arc::new(CountingTool::default()) as Arc<dyn Tool>]))];

    let response = text_loop(&gateway).generate(input(&gateway, vec![], tools, None)).await.unwrap();

    assert_eq!(gateway.generate_calls(), 1);
    assert_eq!(response.text, "done");
}

// --- Abandoned pauses and final steps --------------------------------------------------------

#[laravel::test(app = app)]
async fn an_approval_resume_settles_an_earlier_abandoned_pause(_app: Application) {
    let tool = Arc::new(ApprovableTool::default());
    let gateway = FakeGateway::new(vec![done()]);

    let response = text_loop(&gateway)
        .generate_resuming(
            input(
                &gateway,
                vec![
                    Message::assistant_with_tool_calls("", vec![call("call-old", APPROVABLE, value("abandoned"))]),
                    Message::user("Never mind, use the other file."),
                    Message::assistant_with_tool_calls("", vec![call("call-new", APPROVABLE, value("approved"))]),
                ],
                vec![dyn_tool(&tool)],
                max_steps(2),
            ),
            Some(decisions([("call-new", Decision::approve())])),
        )
        .await
        .unwrap();

    let sent = gateway.messages.lock().unwrap()[0].clone();
    let settled = &tool_result_message(&sent[1]).tool_results[0];
    assert_eq!(tool.handled_arguments(), [value("approved")]);
    assert_eq!(settled.id, "call-old");
    assert!(settled.result.as_str().unwrap().contains("not approved"));
    assert_eq!(response.text, "done");
}

#[laravel::test(app = app)]
async fn a_gated_tool_call_on_the_final_step_pauses_instead_of_being_exhausted(_app: Application) {
    let gated = Arc::new(ApprovableTool::default());
    let ungated = Arc::new(CountingTool::default());
    let gateway = FakeGateway::new(vec![step(
        "",
        vec![call("call-gated", APPROVABLE, value("danger")), call("call-ungated", COUNTING, json!({}))],
        FinishReason::ToolCalls,
    )]);

    let response = text_loop(&gateway).generate(input(&gateway, vec![], vec![dyn_tool(&gated), dyn_tool(&ungated)], max_steps(1))).await.unwrap();

    assert_eq!(gated.calls(), 0);
    assert_eq!(ungated.calls(), 0);
    assert!(response.has_pending_approvals());
    assert_eq!(response.pending_approvals.len(), 1);
    assert_eq!(response.pending_approvals[0].id, "call-gated");
    assert_eq!(response.tool_results.len(), 1);
    assert_eq!(response.tool_results[0].id, "call-ungated");
    assert!(response.tool_results[0].result.as_str().unwrap().contains("maximum number of steps"));
}

#[laravel::test(app = app)]
async fn a_pre_validated_streamed_resume_executes_the_approved_tool_exactly_once(_app: Application) {
    let tool = Arc::new(ApprovableTool::default());
    let gateway = FakeGateway::streaming(vec![(vec![text_delta("message-1", "done")], Some(done()))]);
    let messages = vec![Message::assistant_with_tool_calls("", vec![call("call-1", APPROVABLE, value("approved"))])];
    let decided = Decisions::new([("call-1", Decision::approve())]).unwrap();

    let validated = validate_approval(&decided, &messages, &[dyn_tool(&tool)]).unwrap();
    let mut resume = Resume::new(decided);
    resume.validated = Some(validated);

    stream_events(text_loop(&gateway).stream_resuming("invocation-1".into(), input(&gateway, messages, vec![dyn_tool(&tool)], max_steps(2)), Some(resume)))
        .await;

    assert_eq!(tool.calls(), 1);
}

// --- Sub-agents ------------------------------------------------------------------------------

type Parent = (Option<String>, Option<String>);

/// A sub-agent's scripted steps: the events its stream yields, the response its prompt answers
/// with, and how it was run.
#[derive(Default)]
struct SubAgentScript {
    events: Vec<StreamEvent>,
    response: Option<StepResponse>,
    prompts: AtomicUsize,
    streams: AtomicUsize,
    /// The parent invocation seen as each streamed event, and each prompt, was produced.
    parents: Mutex<Vec<Parent>>,
}

struct SubAgentGateway(Arc<SubAgentScript>);

#[async_trait::async_trait]
impl TextGateway for SubAgentGateway {
    async fn generate_text_step(&self, _request: StepRequest) -> Result<StepResponse, Error> {
        self.0.prompts.fetch_add(1, Ordering::SeqCst);
        self.0.parents.lock().unwrap().push(laravel_ai_rs::support::parent_invocation());
        Ok(self.0.response.clone().expect("a scripted response"))
    }

    fn generate_stream_step(self: Arc<Self>, _invocation_id: String, _request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
        self.0.streams.fetch_add(1, Ordering::SeqCst);
        let script = self.0.clone();
        let text = stream_events::combine_text(&script.events);
        laravel::stream::try_stream! {
            for event in script.events.clone() {
                script.parents.lock().unwrap().push(laravel_ai_rs::support::parent_invocation());
                yield StepItem::Event(event);
            }
            yield StepItem::Finished(Some(StepResponse::new(text, vec![], FinishReason::Stop, TextUsage::new(3, 4), Meta::new("fake", "sub-model"))));
        }
        .boxed()
    }
}

/// PHP's `Double::for(Agent::class, CanActAsTool::class)` named `research_agent`.
struct SubAgent {
    structured: bool,
}

impl Agent for SubAgent {
    fn instructions(&self) -> String {
        String::new()
    }

    fn name(&self) -> String {
        "research_agent".into()
    }

    fn provider(&self) -> Option<laravel_ai_rs::agent::ProviderSelection> {
        Some("subagent".into())
    }

    fn model(&self) -> Option<String> {
        Some("sub-model".into())
    }

    fn schema(&self) -> Option<Vec<(String, laravel_ai_rs::json_schema::Type)>> {
        self.structured.then(|| vec![("answer".into(), laravel_ai_rs::json_schema::JsonSchema::integer().required())])
    }
}

/// Run sub-agents on `script`.
fn script_sub_agents(script: SubAgentScript) -> Arc<SubAgentScript> {
    let script = Arc::new(script);
    let shared = script.clone();
    AiManager::current().extend("subagent", move |_: &Map<String, Value>| Arc::new(SubAgentGateway(shared.clone())) as Arc<dyn TextGateway>);
    script
}

/// `textGenerationLoopAgentTool()`: a sub-agent streaming `events`.
fn agent_tool(events: Vec<StreamEvent>) -> (Arc<dyn Tool>, Arc<SubAgentScript>) {
    let script = script_sub_agents(SubAgentScript { events, ..SubAgentScript::default() });
    (AgentTool::of(SubAgent { structured: false }), script)
}

fn default_agent_tool() -> (Arc<dyn Tool>, Arc<SubAgentScript>) {
    agent_tool(vec![text_delta("sub-message", "sub-agent result")])
}

fn sub_agent_call(id: &str, task: &str) -> ToolCall {
    call(id, "research_agent", json!({"task": task}))
}

/// `textGenerationLoopSubAgentStream()`.
async fn sub_agent_stream(tools: Vec<Arc<dyn Tool>>, tool_calls: Vec<ToolCall>, steps: u32, context: Option<RunContext>) -> Vec<StreamEvent> {
    let mut streams = vec![(vec![], Some(step("", tool_calls, FinishReason::ToolCalls)))];
    if steps > 1 {
        streams.push((vec![text_delta("message-2", "done")], Some(done())));
    }
    let gateway = FakeGateway::streaming(streams);
    let mut input = input(&gateway, vec![], tools, max_steps(steps));
    input.context = context;
    stream_events(text_loop(&gateway).stream("invocation-1".into(), input)).await
}

fn preliminary(events: &[StreamEvent]) -> Vec<&stream_events::ToolResult> {
    tool_results(events).into_iter().filter(|result| result.preliminary).collect()
}

fn settled(events: &[StreamEvent]) -> Vec<&stream_events::ToolResult> {
    tool_results(events).into_iter().filter(|result| !result.preliminary).collect()
}

fn run_context() -> RunContext {
    RunContext::new("invocation-1", Arc::new(PlainAgent), AiManager::current().text_provider("groq").unwrap(), "model")
}

#[laravel::test(app = app)]
async fn a_sub_agent_reports_its_output_before_the_tool_result_it_settles_on(_app: Application) {
    let (tool, script) = default_agent_tool();

    let events = sub_agent_stream(vec![tool], vec![sub_agent_call("call-sub-agent", "Research")], 2, None).await;

    let (preliminary, settled) = (preliminary(&events), settled(&events));
    assert_eq!(script.prompts.load(Ordering::SeqCst), 0);
    assert_eq!(preliminary.len(), 1);
    assert_eq!(preliminary[0].invocation_id.as_deref(), Some("invocation-1"));
    assert_eq!(preliminary[0].tool_result.id, "call-sub-agent");
    assert_eq!(preliminary[0].tool_result.name, "research_agent");
    assert_eq!(preliminary[0].tool_result.result, "sub-agent result");
    let position = |result: &stream_events::ToolResult| events.iter().position(|e| matches!(e, StreamEvent::ToolResult(r) if r == result)).unwrap();
    assert!(position(preliminary[0]) < position(settled[0]));
    assert_eq!(settled[0].tool_result.result, "sub-agent result");
}

#[laravel::test(app = app)]
async fn a_sub_agent_reports_its_output_again_once_it_has_written_enough_of_it(_app: Application) {
    let (tool, _) = agent_tool((1..=6).map(|_| text_delta("sub-message", &"a".repeat(100))).collect());

    let events = sub_agent_stream(vec![tool], vec![sub_agent_call("call-sub-agent", "Research")], 2, None).await;

    // Six 100 character deltas cross the 240 byte threshold twice, at 300 and at 600; the
    // sub-agent's stream end then reports the whole output once more...
    let lengths: Vec<usize> = preliminary(&events).iter().map(|r| r.tool_result.result.as_str().unwrap().len()).collect();
    assert_eq!(lengths, [300, 600, 600]);
}

#[laravel::test(app = app)]
async fn a_sub_agent_writing_a_tool_input_does_not_report_its_unchanged_output_again(_app: Application) {
    let mut script = vec![text_delta("sub-message", "Looking it up."), tool_input_start("sub-call", "search")];
    script.extend((1..=20).map(|_| tool_input_delta("sub-call", r#""a","#)));
    let (tool, _) = agent_tool(script);

    let events = sub_agent_stream(vec![tool], vec![sub_agent_call("call-sub-agent", "Research")], 2, None).await;

    assert_eq!(preliminary(&events).len(), 1);
}

#[laravel::test(app = app)]
async fn preliminary_output_joins_the_text_of_separate_sub_agent_steps_the_way_the_final_result_does(_app: Application) {
    let script = vec![text_delta("sub-message-1", "First step."), text_delta("sub-message-2", "Second step.")];
    let combined = stream_events::combine_text(&script);
    let (tool, _) = agent_tool(script);

    let events = sub_agent_stream(vec![tool], vec![sub_agent_call("call-sub-agent", "Research")], 2, None).await;

    let last = preliminary(&events).last().unwrap().tool_result.result.clone();
    assert_eq!(last, combined.as_str());
    assert_eq!(last, settled(&events)[0].tool_result.result);
}

#[laravel::test(app = app)]
async fn a_sub_agent_runs_synchronously_through_the_non_streaming_loop(_app: Application) {
    let script = script_sub_agents(SubAgentScript {
        response: Some(StepResponse::new("synchronous result", vec![], FinishReason::Stop, TextUsage::new(3, 4), Meta::new("fake", "sub-model"))),
        ..SubAgentScript::default()
    });
    let gateway = FakeGateway::new(vec![step("", vec![sub_agent_call("call-sub-agent", "Research")], FinishReason::ToolCalls), done()]);

    let response =
        text_loop(&gateway).generate(input(&gateway, vec![], vec![AgentTool::of(SubAgent { structured: false })], max_steps(2))).await.unwrap();

    assert_eq!(response.text, "done");
    assert_eq!(response.tool_results[0].result, "synchronous result");
    assert_eq!(script.streams.load(Ordering::SeqCst), 0);
}

#[laravel::test(app = app)]
async fn a_structured_sub_agent_answers_through_a_regular_prompt_in_the_streamed_loop(_app: Application) {
    let events = event::fake();
    let mut response = StepResponse::new(r#"{"answer":42}"#, vec![], FinishReason::Stop, TextUsage::new(3, 4), Meta::new("fake", "sub-model"));
    response.structured = Some(json!({"answer": 42}));
    let script = script_sub_agents(SubAgentScript { response: Some(response), ..SubAgentScript::default() });

    sub_agent_stream(vec![AgentTool::of(SubAgent { structured: true })], vec![sub_agent_call("call-sub-agent", "Research")], 2, Some(run_context())).await;

    let parents = script.parents.lock().unwrap().clone();
    assert_eq!(script.streams.load(Ordering::SeqCst), 0);
    assert_eq!(parents[0].0.as_deref(), Some("invocation-1"));
    assert!(parents[0].1.is_some());
    let invoked: Vec<Value> =
        events.dispatched::<ToolInvoked>().into_iter().filter(|e| e.invocation_id == "invocation-1").map(|e| e.result.clone()).collect();
    assert_eq!(invoked, [json!(r#"{"answer":42}"#)]);
}

#[laravel::test(app = app)]
async fn a_sub_agent_is_not_executed_on_the_final_streamed_step(_app: Application) {
    let (tool, script) = default_agent_tool();

    let events = sub_agent_stream(vec![tool], vec![sub_agent_call("call-sub-agent", "Research")], 1, None).await;

    assert_eq!(script.prompts.load(Ordering::SeqCst) + script.streams.load(Ordering::SeqCst), 0);
    assert!(preliminary(&events).is_empty());
    assert!(tool_results(&events)[0].tool_result.result.as_str().unwrap().contains("maximum number of steps"));
}

#[laravel::test(app = app)]
async fn multiple_sub_agent_calls_report_their_output_under_their_own_tool_call_ids(_app: Application) {
    let (tool, _) = default_agent_tool();

    let events = sub_agent_stream(vec![tool], vec![sub_agent_call("call-first", "First"), sub_agent_call("call-second", "Second")], 2, None).await;

    let ids: Vec<&str> = preliminary(&events).iter().map(|r| r.tool_result.id.as_str()).collect();
    assert_eq!(ids, ["call-first", "call-second"]);
}

#[laravel::test(app = app)]
async fn tool_invocation_events_fire_around_a_sub_agent_in_the_streamed_loop(_app: Application) {
    let events = event::fake();
    let (tool, _) = default_agent_tool();

    sub_agent_stream(vec![tool], vec![sub_agent_call("call-sub-agent", "Research")], 2, Some(run_context())).await;

    let invoking: Vec<bool> =
        events.dispatched::<InvokingTool>().into_iter().filter(|e| e.invocation_id == "invocation-1").map(|e| e.tool.sub_agent().is_some()).collect();
    let invoked: Vec<Value> =
        events.dispatched::<ToolInvoked>().into_iter().filter(|e| e.invocation_id == "invocation-1").map(|e| e.result.clone()).collect();
    assert_eq!(invoking, [true]);
    assert_eq!(invoked, [json!("sub-agent result")]);
}

#[laravel::test(app = app)]
async fn a_sub_agent_names_the_tool_call_it_was_delegated_from_for_the_whole_of_its_run(_app: Application) {
    let (tool, script) = agent_tool((1..=3).map(|_| text_delta("sub-message", "chunk")).collect());

    sub_agent_stream(vec![tool], vec![sub_agent_call("call-sub-agent", "Research")], 2, Some(run_context())).await;

    let parents = script.parents.lock().unwrap().clone();
    assert_eq!(parents.len(), 3);
    assert!(parents.iter().all(|(invocation, _)| invocation.as_deref() == Some("invocation-1")));
    let tool_calls: std::collections::HashSet<_> = parents.iter().map(|(_, tool)| tool.clone()).collect();
    assert_eq!(tool_calls.len(), 1);
    assert!(tool_calls.iter().all(Option::is_some));
}

#[laravel::test(app = app)]
async fn a_gated_tool_pauses_the_streamed_loop_while_a_sub_agent_still_reports_its_output(_app: Application) {
    let gated = Arc::new(ApprovableTool::default());
    let (tool, _) = default_agent_tool();

    let events = sub_agent_stream(
        vec![dyn_tool(&gated), tool],
        vec![call("call-gated", APPROVABLE, value("danger")), sub_agent_call("call-sub-agent", "Research")],
        2,
        None,
    )
    .await;

    let approvals: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::ToolApprovalRequest(request) => Some(request),
            _ => None,
        })
        .collect();
    assert_eq!(gated.calls(), 0);
    assert_eq!(preliminary(&events).len(), 1);
    assert_eq!(approvals.len(), 1);
    assert_eq!(approvals[0].pending_approvals[0].id, "call-gated");
}

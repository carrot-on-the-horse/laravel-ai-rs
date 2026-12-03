//! Ported from tests/Feature/AgentMiddlewareTest.php.
//!
//! PHP middleware are closures or classes with `handle($step, $next)`; here they are
//! `middleware(|step, next| async move { .. })` or a `StepMiddleware`, and `withMiddleware()` /
//! `withTools()` come from `AgentExt`. Not ported: "must return the next step result or a step
//! response", which the types enforce. PHP's `then()` callbacks on a stream take the completed
//! response mutably here, so one may place it in a conversation.

mod common;

use std::sync::{Arc, Mutex};

use common::agents::{AssistantAgent, RememberingAssistantAgent, StructuredAgent};
use common::tools::{FixedNumberGenerator, NamedTool};
use laravel::event::{self, Event};
use laravel::testing::prelude::*;
use laravel_ai_rs::events::{AgentFailed, InvokingTool, StartingStep, StepCompleted, StepFailed};
use laravel_ai_rs::gateway::fake::FakeResponse;
use laravel_ai_rs::gateway::text_loop::{LoopInput, TextGenerationLoop};
use laravel_ai_rs::gateway::{StepContext, StepRequest, StepResponse, TextGateway, TextGenerationOptions};
use laravel_ai_rs::manager::AiManager;
use laravel_ai_rs::messages::{Message, UserMessage};
use laravel_ai_rs::middleware::{Next, PendingStep, StepMiddleware, StepResult, Stop, middleware};
use laravel_ai_rs::provider_tools::WebSearch;
use laravel_ai_rs::responses::data::{FinishReason, Meta, TextUsage, ToolCall};
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::conversations::{ConversationStore, DatabaseConversationStore, Participant, ParticipantKey, RemembersConversations, use_store};
use laravel_ai_rs::prompt::AgentPrompt;
use laravel_ai_rs::responses::AgentResponse;
use laravel_ai_rs::responses::data::ToolResult;
use laravel_ai_rs::{Agent, AgentExt, Error, Promptable, Tool, ToolChoice};
use serde_json::{Map, Value, json};

fn tool_call(id: &str) -> FakeResponse {
    ToolCall::new(id, "FixedNumberGenerator", Map::new()).into()
}

fn fixed() -> Vec<Arc<dyn Tool>> {
    vec![Arc::new(FixedNumberGenerator::default())]
}

fn short_circuiting() -> Arc<dyn StepMiddleware> {
    middleware(|_step: PendingStep, _next: Next| async move {
        Ok(StepResponse::new("Short-circuited response", vec![], FinishReason::Stop, TextUsage::default(), Meta::default()))
    })
}

fn options(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}

/// PHP's `CapturingStepGateway`: records each step, answers a tool call then text.
#[derive(Default)]
struct CapturingStepGateway {
    calls: Mutex<Vec<StepRequest>>,
}

impl CapturingStepGateway {
    fn contexts(&self) -> Vec<StepContext> {
        self.calls.lock().unwrap().iter().map(|r| r.context.clone()).collect()
    }
}

#[async_trait::async_trait]
impl TextGateway for CapturingStepGateway {
    async fn generate_text_step(&self, request: StepRequest) -> Result<StepResponse, Error> {
        let mut calls = self.calls.lock().unwrap();
        calls.push(request);
        Ok(if calls.len() == 1 {
            StepResponse {
                continuation_token: Some("resp_1".into()),
                ..StepResponse::new(
                    "",
                    vec![ToolCall::new("call_1", "FixedNumberGenerator", Map::new())],
                    FinishReason::ToolCalls,
                    TextUsage { input_tokens: 10, output_tokens: 5, ..Default::default() },
                    Meta::default(),
                )
            }
        } else {
            StepResponse::new("Done.", vec![], FinishReason::Stop, TextUsage::default(), Meta::default())
        })
    }
}

async fn run_through_gateway(middleware: Vec<Arc<dyn StepMiddleware>>, tools: Vec<Arc<dyn Tool>>) -> Arc<CapturingStepGateway> {
    let gateway = Arc::new(CapturingStepGateway::default());
    let agent: Arc<dyn Agent> = Arc::new(AssistantAgent.with_middleware(middleware));
    TextGenerationLoop::new(gateway.clone())
        .generate(LoopInput {
            instructions: Some("Be helpful.".into()),
            messages: vec![Message::User(UserMessage { content: "Hi".into(), attachments: vec![] })],
            tools,
            options: Some(TextGenerationOptions::for_agent(agent)),
            ..LoopInput::new(AiManager::current().text_provider("openai").unwrap(), "gpt-test")
        })
        .await
        .unwrap();
    gateway
}

fn text_deltas(events: &[StreamEvent]) -> Vec<String> {
    events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::TextDelta(delta) => Some(delta.delta.clone()),
            _ => None,
        })
        .collect()
}

#[laravel::test(app = common::create)]
async fn agent_middleware_wraps_every_generation_step(_app: Application) {
    AssistantAgent::fake([tool_call("call_1"), "Fake response".into()]);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let recorder = seen.clone();

    let response = AssistantAgent
        .with_tools(fixed())
        .with_middleware([middleware(move |step: PendingStep, next: Next| {
            let last_call = step.steps.last().and_then(|s| s.tool_calls.first()).map(|c| c.id.clone());
            recorder.lock().unwrap().push((step.number, step.messages.len(), step.steps.len(), last_call));
            next(step)
        })])
        .prompt("Test prompt")
        .await
        .unwrap();

    assert_eq!(response.text, "Fake response");
    assert_eq!(*seen.lock().unwrap(), [(0, 1, 0, None), (1, 3, 1, Some("call_1".to_string()))]);
}

#[laravel::test(app = common::create)]
async fn agent_middleware_wraps_every_generation_step_when_streaming(_app: Application) {
    AssistantAgent::fake([tool_call("call_1"), "Fake response".into()]);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let recorder = seen.clone();

    let mut response = AssistantAgent
        .with_tools(fixed())
        .with_middleware([middleware(move |step: PendingStep, next: Next| {
            recorder.lock().unwrap().push(step.number);
            next(step)
        })])
        .stream("Test prompt")
        .await
        .unwrap();
    response.each(|_| true).await.unwrap();

    assert_eq!(response.text.as_deref(), Some("Fake response"));
    assert_eq!(*seen.lock().unwrap(), [0, 1]);
}

#[laravel::test(app = common::create)]
async fn agent_middleware_sees_the_provider_accumulated_usage_and_final_step_flag(_app: Application) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let recorder = seen.clone();
    let gateway = Arc::new(CapturingStepGateway::default());
    let agent: Arc<dyn Agent> = Arc::new(AssistantAgent.with_middleware([middleware(move |step: PendingStep, next: Next| {
        recorder.lock().unwrap().push((step.provider.clone(), step.is_final_step, step.usage.input_tokens, step.usage.output_tokens));
        next(step)
    })]));

    TextGenerationLoop::new(gateway)
        .generate(LoopInput {
            instructions: Some("Be helpful.".into()),
            messages: vec![Message::User(UserMessage { content: "Hi".into(), attachments: vec![] })],
            tools: fixed(),
            options: Some(TextGenerationOptions { max_steps: Some(2), ..TextGenerationOptions::for_agent(agent) }),
            ..LoopInput::new(AiManager::current().text_provider("openai").unwrap(), "gpt-test")
        })
        .await
        .unwrap();

    assert_eq!(*seen.lock().unwrap(), [("openai".to_string(), false, 0, 0), ("openai".to_string(), true, 10, 5)]);
}

static ORDER: Mutex<Vec<String>> = Mutex::new(Vec::new());

fn app_recording_tools() -> Application {
    common::configure()
        .with_events(|events, _| {
            events.listen(|_: Event<InvokingTool>| async {
                ORDER.lock().unwrap().push("tool".into());
            });
        })
        .create()
}

#[laravel::test(app = app_recording_tools)]
async fn agent_middleware_then_callback_receives_the_step_response_before_its_tools_run(_app: Application) {
    AssistantAgent::fake([tool_call("call_1"), "Fake response".into()]);

    AssistantAgent
        .with_tools(fixed())
        .with_middleware([middleware(|step: PendingStep, next: Next| async move {
            Ok(next(step).await?.then(|response| ORDER.lock().unwrap().push(response.finish_reason.as_str().to_string())))
        })])
        .prompt("Test prompt")
        .await
        .unwrap();

    assert_eq!(*ORDER.lock().unwrap(), ["tool_calls", "tool", "stop"]);
}

#[laravel::test(app = common::create)]
async fn an_outer_middleware_receives_a_step_result_when_an_inner_middleware_short_circuits(_app: Application) {
    AssistantAgent::fake(["Fake response"]);
    let seen = Arc::new(Mutex::new(Vec::<String>::new()));
    let observer = {
        let seen = seen.clone();
        middleware(move |step: PendingStep, next: Next| {
            let seen = seen.clone();
            async move { Ok(next(step).await?.then(move |response| seen.lock().unwrap().push(response.text.clone()))) }
        })
    };

    let response = AssistantAgent.with_middleware([observer.clone(), short_circuiting()]).prompt("Test prompt").await.unwrap();

    assert_eq!(response.text, "Short-circuited response");
    assert_eq!(*seen.lock().unwrap(), ["Short-circuited response"]);

    let mut streamed = AssistantAgent.with_middleware([observer, short_circuiting()]).stream("Test prompt").await.unwrap();
    streamed.collect_events().await.unwrap();

    assert_eq!(streamed.text.as_deref(), Some("Short-circuited response"));
    assert_eq!(*seen.lock().unwrap(), ["Short-circuited response", "Short-circuited response"]);
}

#[laravel::test(app = common::create)]
async fn a_failed_step_reports_the_model_the_middleware_chose(_app: Application) {
    let events = event::fake().only::<StepFailed>();
    AssistantAgent::fake([FakeResponse::fail(|| Error::Runtime("Provider down.".into()))]);

    let error = AssistantAgent
        .with_middleware([middleware(|step: PendingStep, next: Next| next(step.with_model("other-model")))])
        .prompt("Test prompt")
        .await
        .unwrap_err();

    assert!(matches!(&error, Error::Runtime(m) if m == "Provider down."), "{error:?}");
    events.assert_dispatched_where::<StepFailed>(|event| event.model == "other-model");
}

#[laravel::test(app = common::create)]
async fn agent_middleware_then_callback_runs_once_a_streamed_step_has_drained(_app: Application) {
    AssistantAgent::fake(["Fake response"]);
    let seen = Arc::new(Mutex::new(Vec::<String>::new()));
    let recorder = seen.clone();

    let mut response = AssistantAgent
        .with_middleware([middleware(move |step: PendingStep, next: Next| {
            let recorder = recorder.clone();
            async move { Ok(next(step).await?.then(move |response| recorder.lock().unwrap().push(response.text.clone()))) }
        })])
        .stream("Test prompt")
        .await
        .unwrap();

    assert!(seen.lock().unwrap().is_empty());
    response.collect_events().await.unwrap();
    assert_eq!(*seen.lock().unwrap(), ["Fake response"]);
}

#[laravel::test(app = common::create)]
async fn agent_middleware_may_short_circuit_a_step(_app: Application) {
    AssistantAgent::fake(["Fake response"]);

    let response = AssistantAgent.with_middleware([short_circuiting()]).prompt("Test prompt").await.unwrap();

    assert_eq!(response.text, "Short-circuited response");
    assert_eq!(response.steps.len(), 1);
}

fn fallback() -> StepResponse {
    StepResponse::new("Fallback", vec![], FinishReason::Stop, TextUsage::default(), Meta::default())
}

#[laravel::test(app = common::create)]
async fn agent_middleware_that_reads_the_response_of_a_streamed_step_still_yields_its_events(_app: Application) {
    AssistantAgent::fake(["Fake response"]);

    let mut response = AssistantAgent
        .with_middleware([middleware(|step: PendingStep, next: Next| async move {
            let mut result = next(step).await?;
            let empty = result.response().await?.is_some_and(|r| r.text.is_empty());
            Ok(if empty { fallback().into() } else { result })
        })])
        .stream("Test prompt")
        .await
        .unwrap();
    let events = response.collect_events().await.unwrap();

    assert!(!text_deltas(&events).is_empty());
    assert_eq!(response.text.as_deref(), Some("Fake response"));
}

#[laravel::test(app = common::create)]
async fn agent_middleware_that_iterates_a_streamed_step_itself_still_yields_its_events(_app: Application) {
    AssistantAgent::fake(["Fake response"]);

    let mut response = AssistantAgent
        .with_middleware([middleware(|step: PendingStep, next: Next| async move {
            let mut result = next(step).await?;
            for _event in result.events().await? {}
            Ok(result)
        })])
        .stream("Test prompt")
        .await
        .unwrap();
    response.collect_events().await.unwrap();

    assert_eq!(response.text.as_deref(), Some("Fake response"));
}

#[laravel::test(app = common::create)]
async fn agent_middleware_that_replaces_a_streamed_step_response_narrates_the_replacement(_app: Application) {
    AssistantAgent::fake(["Fake response"]);

    let mut response = AssistantAgent
        .with_middleware([middleware(|step: PendingStep, next: Next| async move {
            let mut result = next(step).await?;
            let original = result.response().await?.is_some_and(|r| r.text == "Fake response");
            Ok(if original {
                StepResponse::new("Replaced", vec![], FinishReason::Stop, TextUsage::default(), Meta::default()).into()
            } else {
                result
            })
        })])
        .stream("Test prompt")
        .await
        .unwrap();
    let events = response.collect_events().await.unwrap();

    assert_eq!(text_deltas(&events), ["Replaced"]);
}

/// An assistant with provider options of its own.
struct OptionedAssistant;

impl Agent for OptionedAssistant {
    fn instructions(&self) -> String {
        AssistantAgent.instructions()
    }

    fn provider_options(&self, _provider: &str) -> Option<Map<String, Value>> {
        Some(options(json!({"reasoning": "high", "store": false})))
    }
}

#[laravel::test(app = common::create)]
async fn step_provider_options_override_the_agent_s_own(_app: Application) {
    let events = event::fake().only::<StartingStep>();
    OptionedAssistant::fake(["Fake response"]);

    OptionedAssistant
        .with_middleware([middleware(|step: PendingStep, next: Next| next(step.with_provider_options(options(json!({"reasoning": "low"})))))])
        .prompt("Test prompt")
        .await
        .unwrap();

    events.assert_dispatched_where::<StartingStep>(|event| {
        event.options.as_ref().and_then(|o| o.provider_options("openai")) == Some(options(json!({"reasoning": "low", "store": false})))
    });
}

#[laravel::test(app = common::create)]
async fn agent_middleware_may_short_circuit_a_streamed_step(_app: Application) {
    AssistantAgent::fake(["Fake response"]);

    let mut response = AssistantAgent.with_middleware([short_circuiting()]).stream("Test prompt").await.unwrap();
    let events = response.collect_events().await.unwrap();

    let kinds: Vec<&str> = events.iter().map(StreamEvent::kind).collect();
    assert_eq!(kinds, ["stream_start", "text_start", "text_delta", "text_end", "stream_end"]);
    assert_eq!(response.text.as_deref(), Some("Short-circuited response"));
}

#[laravel::test(app = common::create)]
async fn a_stop_middleware_ends_the_run_before_the_next_model_call(_app: Application) {
    AssistantAgent::fake([tool_call("call_1"), tool_call("call_2"), "Fake response".into()]);

    let response = AssistantAgent
        .with_tools(fixed())
        .with_middleware([Stop::when(|step: &PendingStep| step.number == 1)])
        .prompt("Test prompt")
        .await
        .unwrap();

    assert_eq!(response.steps.len(), 1);
    assert_eq!(response.tool_results.len(), 1);
    assert_eq!(response.text, "");
}

#[laravel::test(app = common::create)]
async fn a_stop_middleware_ends_a_stream_with_a_cancelled_finish_reason(_app: Application) {
    AssistantAgent::fake([tool_call("call_1"), "Fake response".into()]);

    let mut response = AssistantAgent
        .with_tools(fixed())
        .with_middleware([Stop::unless(|step: &PendingStep| step.is_first_step())])
        .stream("Test prompt")
        .await
        .unwrap();
    let events = response.collect_events().await.unwrap();

    let Some(StreamEvent::StreamEnd(end)) = events.last() else { panic!("the stream did not end with StreamEnd") };
    assert_eq!(end.reason, FinishReason::Cancelled.as_str());
    assert_eq!(end.steps.len(), 1);
    assert_eq!(end.steps.last().unwrap().finish_reason, FinishReason::ToolCalls);
}

#[laravel::test(app = common::create)]
async fn a_stop_middleware_on_the_first_step_returns_an_empty_response_without_a_step(_app: Application) {
    AssistantAgent::fake(["Fake response"]);

    let response = AssistantAgent.with_middleware([Stop::when(true)]).prompt("Test prompt").await.unwrap();

    assert_eq!(response.text, "");
    assert!(response.steps.is_empty());
}

#[laravel::test(app = common::create)]
async fn a_structured_agent_stopped_before_its_first_step_returns_an_empty_structured_response(_app: Application) {
    StructuredAgent::fake(());

    let response = StructuredAgent.with_middleware([Stop::when(true)]).prompt("Test prompt").await.unwrap();

    assert_eq!(response.structured, Some(json!({})));
    assert_eq!(response.text, "");
}

#[laravel::test(app = common::create)]
async fn agent_middleware_may_change_the_model_and_options_for_a_step(_app: Application) {
    let events = event::fake().only::<StartingStep>().only::<StepCompleted>();
    AssistantAgent::fake(["Fake response"]);

    let response = AssistantAgent
        .with_middleware([middleware(|step: PendingStep, next: Next| {
            next(
                step.with_model("other-model")
                    .with_max_tokens(Some(1000))
                    .with_tool_choice(Some(ToolChoice::none()))
                    .with_provider_options(options(json!({"reasoning": "low"}))),
            )
        })])
        .prompt("Test prompt")
        .await
        .unwrap();

    assert_eq!(response.meta.model.as_deref(), Some("other-model"));
    events.assert_dispatched_where::<StartingStep>(|event| {
        let options = event.options.as_ref().unwrap();
        event.model == "other-model"
            && options.max_tokens == Some(1000)
            && options.tool_choice == Some(ToolChoice::none())
            && options.provider_options("openai") == Some(options_map(json!({"reasoning": "low"})))
    });
    events.assert_dispatched_where::<StepCompleted>(|event| event.model == "other-model");
}

fn options_map(value: Value) -> Map<String, Value> {
    options(value)
}

#[laravel::test(app = common::create)]
async fn a_streamed_response_reports_the_model_the_middleware_chose(_app: Application) {
    let events = event::fake().only::<StepCompleted>();
    AssistantAgent::fake(["Fake response"]);

    let mut response = AssistantAgent
        .with_middleware([middleware(|step: PendingStep, next: Next| next(step.with_model("other-model")))])
        .stream("Test prompt")
        .await
        .unwrap();
    response.each(|_| true).await.unwrap();

    assert_eq!(response.streamed().unwrap().response.meta.model.as_deref(), Some("other-model"));
    events.assert_dispatched_where::<StepCompleted>(|event| event.model == "other-model");
}

fn tokens(gateway: &CapturingStepGateway) -> Vec<Option<String>> {
    gateway.contexts().into_iter().map(|c| c.continuation_token).collect()
}

#[laravel::test(app = common::create)]
async fn agent_middleware_that_replaces_the_history_or_the_model_drops_the_provider_continuation_token(_app: Application) {
    async fn run(handle: impl Fn(PendingStep) -> PendingStep + Send + Sync + 'static) -> Vec<Option<String>> {
        let handle = Arc::new(handle);
        let gateway = run_through_gateway(
            vec![middleware(move |step: PendingStep, next: Next| next(handle(step)))],
            fixed(),
        )
        .await;
        tokens(&gateway)
    }
    let resp_1 = Some("resp_1".to_string());

    assert_eq!(run(|step| step).await, [None, resp_1.clone()]);
    assert_eq!(
        run(|step| {
            let last = step.messages.last().cloned();
            step.with_messages(last)
        })
        .await,
        [None, None]
    );
    assert_eq!(run(|step| if step.is_first_step() { step } else { step.with_model("cheaper-model") }).await, [None, None]);
    assert_eq!(run(|step| if step.is_first_step() { step.with_model("cheaper-model") } else { step }).await, [None, None]);
    assert_eq!(run(|step| step.with_model("cheaper-model")).await, [None, resp_1]);
    assert_eq!(
        run(|step| if step.is_first_step() { step } else { step.with_instructions(Some("Wrap up.".into())) }).await,
        [None, None]
    );
}

#[laravel::test(app = common::create)]
async fn agent_middleware_may_narrow_the_tools_and_instructions_for_a_step(_app: Application) {
    let gateway = run_through_gateway(
        vec![middleware(|step: PendingStep, next: Next| {
            next(if step.is_first_step() {
                step.without_tools(&["custom_named_tool", "WebSearch"]).with_instructions(Some("Plan first.".into()))
            } else {
                step.only_tools(&["custom_named_tool"])
            })
        })],
        vec![Arc::new(FixedNumberGenerator::default()), Arc::new(NamedTool::default()), Arc::new(WebSearch::new())],
    )
    .await;

    let calls = gateway.calls.lock().unwrap();
    let names = |i: usize| calls[i].tools.iter().map(|t| t.name()).collect::<Vec<_>>();
    assert_eq!(names(0), ["FixedNumberGenerator"]);
    assert_eq!(calls[0].instructions.as_deref(), Some("Plan first."));
    assert_eq!(names(1), ["custom_named_tool"]);
    assert_eq!(calls[1].instructions.as_deref(), Some("Be helpful."));
}

#[laravel::test(app = common::create)]
async fn agent_middleware_that_fails_before_the_model_is_called_fails_the_run_without_a_step_failure(_app: Application) {
    let events = event::fake().only::<StepFailed>().only::<AgentFailed>();
    AssistantAgent::fake(["Fake response"]);

    let error = AssistantAgent
        .with_middleware([middleware(|_step: PendingStep, _next: Next| async move {
            Err::<StepResult, _>(Error::Runtime("Blocked by middleware.".into()))
        })])
        .prompt("Test prompt")
        .await
        .unwrap_err();

    assert!(matches!(&error, Error::Runtime(m) if m == "Blocked by middleware."), "{error:?}");
    events.assert_not_dispatched::<StepFailed>();
    events.assert_dispatched_where::<AgentFailed>(|event| event.failure.message == "Blocked by middleware.");
}

/// tests/Fixtures/FakeConversationStore.php
struct FakeConversationStore;

#[async_trait::async_trait]
impl ConversationStore for FakeConversationStore {
    async fn latest_conversation_id(&self, _: &str, _: &ParticipantKey, _: &str) -> Result<Option<String>, Error> {
        Ok(None)
    }

    async fn store_conversation(&self, _: Option<&str>, _: Option<&ParticipantKey>, _: &str, id: Option<String>) -> Result<String, Error> {
        Ok(id.unwrap_or_else(|| "conversation-123".into()))
    }

    async fn store_user_message(&self, _: &str, _: Option<&str>, _: Option<&ParticipantKey>, _: &str, _: &UserMessage) -> Result<String, Error> {
        Ok("user-message-123".into())
    }

    async fn store_assistant_message(
        &self,
        _: &str,
        _: Option<&str>,
        _: Option<&ParticipantKey>,
        _: &AgentPrompt,
        _: &AgentResponse,
        _: Option<&Error>,
    ) -> Result<Option<String>, Error> {
        Ok(Some("assistant-message-123".into()))
    }

    async fn latest_conversation_messages(&self, _: &str, _: usize) -> Result<Vec<Message>, Error> {
        Ok(Vec::new())
    }

    async fn store_approval_results(&self, _: &str, _: &[ToolResult]) -> Result<(), Error> {
        Ok(())
    }
}

fn user() -> Participant {
    Participant::new("stdClass", 1)
}

/// The classes of the conversation's remembered messages, as PHP names them.
async fn remembered_kinds(conversation_id: &str) -> Vec<&'static str> {
    DatabaseConversationStore::new(None)
        .latest_conversation_messages(conversation_id, 10)
        .await
        .unwrap()
        .iter()
        .map(|message| match message {
            Message::User(_) => "Message",
            Message::Assistant(_) => "AssistantMessage",
            Message::ToolResult(_) => "ToolResultMessage",
        })
        .collect()
}

async fn stored_conversation(title: &str) -> String {
    DatabaseConversationStore::new(None).store_conversation(Some("user"), Some(&ParticipantKey::Int(1)), title, None).await.unwrap()
}

#[laravel::test(app = common::create_with_database)]
async fn a_stopped_turn_is_remembered_up_to_its_last_tool_result(_app: Application) {
    RememberingAssistantAgent::fake([tool_call("call_1"), "Fake response".into()]);
    let conversation_id = stored_conversation("Stopped conversation").await;

    RememberingAssistantAgent::default()
        .with_tools(fixed())
        .with_middleware([Stop::unless(|step: &PendingStep| step.is_first_step())])
        .continue_conversation(conversation_id.clone(), Some(user()))
        .prompt("Test prompt")
        .await
        .unwrap();

    assert_eq!(remembered_kinds(&conversation_id).await, ["Message", "AssistantMessage", "ToolResultMessage"]);
}

#[laravel::test(app = common::create_with_database)]
async fn a_turn_stopped_before_its_first_step_is_remembered_without_an_assistant_message(_app: Application) {
    RememberingAssistantAgent::fake(["Fake response"]);
    let conversation_id = stored_conversation("Stopped conversation").await;

    RememberingAssistantAgent::default()
        .with_middleware([Stop::when(true)])
        .continue_conversation(conversation_id.clone(), Some(user()))
        .prompt("Test prompt")
        .await
        .unwrap();

    assert_eq!(remembered_kinds(&conversation_id).await, ["Message"]);
}

#[laravel::test(app = common::create)]
async fn stream_response_conversation_id_is_available_after_remembered_conversations_stream_completes(_app: Application) {
    use_store(Arc::new(FakeConversationStore));
    RememberingAssistantAgent::fake(["Fake response"]);

    let agent = RememberingAssistantAgent::default().for_user(user());
    let conversation = agent.conversation.clone();

    let mut response = agent.stream("Test prompt").await.unwrap();
    response.collect_events().await.unwrap();

    assert!(response.conversation_id.is_some());
    assert_eq!(response.conversation_id, conversation.current());
    assert_eq!(response.conversation_participant, Some(user()));
}

#[laravel::test(app = common::create)]
async fn stream_response_conversation_id_is_available_when_continuing_an_existing_conversation(_app: Application) {
    use_store(Arc::new(FakeConversationStore));
    RememberingAssistantAgent::fake(["Fake response"]);

    let mut response = RememberingAssistantAgent::default()
        .continue_conversation("existing-conversation-id", Some(user()))
        .stream("Test prompt")
        .await
        .unwrap();
    response.collect_events().await.unwrap();

    assert_eq!(response.conversation_id.as_deref(), Some("existing-conversation-id"));
    assert_eq!(response.conversation_participant, Some(user()));
}

#[laravel::test(app = common::create)]
async fn stream_response_conversation_id_syncs_after_late_then_callbacks(_app: Application) {
    AssistantAgent::fake(["Fake response"]);

    let mut response = AssistantAgent.stream("Test prompt").await.unwrap();
    response.collect_events().await.unwrap();

    let response = response.then(|response| {
        response.response.conversation_id = Some("late-conversation-id".into());
        response.response.conversation_participant = Some(user());
    });

    assert_eq!(response.conversation_id.as_deref(), Some("late-conversation-id"));
    assert_eq!(response.conversation_participant, Some(user()));
}

#[laravel::test(app = common::create)]
async fn stream_response_preserves_manually_assigned_conversation_id_without_a_participant(_app: Application) {
    AssistantAgent::fake(["Fake response"]);

    let mut response = AssistantAgent.stream("Test prompt").await.unwrap().within_conversation("manual-conversation-id", None);
    response.collect_events().await.unwrap();

    assert_eq!(response.conversation_id.as_deref(), Some("manual-conversation-id"));
    assert_eq!(response.conversation_participant, None);
}

#[laravel::test(app = common::create_with_database)]
async fn an_ownerless_successful_stream_does_not_retain_an_unpersisted_conversation_id(_app: Application) {
    RememberingAssistantAgent::fake(["Fake response"]);

    let agent = RememberingAssistantAgent::default();
    let conversation = agent.conversation.clone();

    let mut response = agent.stream("Test prompt").await.unwrap();
    response.collect_events().await.unwrap();

    assert_eq!(conversation.current(), None);
    assert_eq!(response.conversation_id, None);
    assert_eq!(response.conversation_participant, None);
}

#[laravel::test(app = common::create_with_database)]
async fn step_middleware_that_compacts_the_history_does_not_change_what_the_conversation_remembers(_app: Application) {
    RememberingAssistantAgent::fake([tool_call("call_1"), "Fake response".into()]);
    let conversation_id = stored_conversation("Compacted conversation").await;
    let sent = Arc::new(Mutex::new(Vec::new()));
    let recorded = sent.clone();

    let response = RememberingAssistantAgent::default()
        .with_tools(fixed())
        .with_middleware([
            middleware(|step: PendingStep, next: Next| async move {
                let step = if step.is_first_step() {
                    step
                } else {
                    let last = step.messages.last().cloned();
                    step.with_messages(last)
                };
                next(step).await
            }),
            middleware(move |step: PendingStep, next: Next| {
                recorded.lock().unwrap().push(step.messages.len());
                next(step)
            }),
        ])
        .continue_conversation(conversation_id.clone(), Some(user()))
        .prompt("Test prompt")
        .await
        .unwrap();

    #[derive(laravel::db::FromRow)]
    struct Row {
        content: String,
        steps: String,
    }
    let assistant: Row = laravel::db::table("agent_conversation_messages")
        .select(["content", "steps"])
        .filter(laravel::db::col("role").eq("assistant"))
        .first()
        .await
        .unwrap()
        .unwrap();
    let steps: Value = serde_json::from_str(&assistant.steps).unwrap();

    assert_eq!(*sent.lock().unwrap(), [1, 1]);
    assert_eq!(response.text, "Fake response");
    assert_eq!(assistant.content, "Fake response");
    assert_eq!(steps[0]["tool_calls"].as_array().unwrap().len(), 1);
    assert_eq!(steps[0]["tool_calls"][0]["result"], "72019");
    assert_eq!(remembered_kinds(&conversation_id).await, ["Message", "AssistantMessage", "ToolResultMessage", "AssistantMessage"]);
}

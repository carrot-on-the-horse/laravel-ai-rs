//! Ported from tests/Feature/AgentEventsTest.php.
//!
//! The failover cases PHP runs against Groq run against two OpenAI-driver providers, which fail
//! over the same way. Events carry a `Failure` (message, failoverable, rate limited, stream
//! error) where PHP carries the exception, and `AgentPrompted` carries the reply's `text` where
//! PHP carries the response. PHP's `Event::fakeExcept([ToolFailed::class])` with a rethrowing
//! listener is an app whose `ToolFailed` listener fails and whose other events are recorded by
//! listeners; the listener's error is not the tool's `RateLimitedException`, so the run fails
//! with the tool's message rather than a rate limit.

mod common;

use std::any::TypeId;
use std::sync::Arc;

use common::agents::{
    AssistantAgent, DelegatingAgent, MiddleManagerAgent, MultiStepToolAgent, OrchestratorAgent, RateLimitedToolAgent, RememberingAssistantAgent,
    RememberingThrowingApprovableAgent, RememberingToolUsingAgent, ResearchAgent, ToolUsingAgent,
};
use common::conversation_store::{FakeConversationStore, InMemoryConversationStore};
use common::groq;
use laravel::event::Event;
use laravel_ai_rs::approvals::Decisions;
use laravel_ai_rs::conversations::{ConversationTitleAgent, Participant, RemembersConversations, use_store};
use common::openai::{completed, fake_response, output_text_delta, output_text_done, response_created, sse_response};
use laravel::event;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::events::{
    AgentFailed, AgentFailedOver, AgentPrompted, AgentStreamed, InvokingTool, PromptingAgent, StartingStep, StepCompleted,
    StepFailed, ToolFailed, ToolInvoked,
};
use laravel_ai_rs::gateway::fake::FakeResponse;
use laravel_ai_rs::messages::Message;
use laravel_ai_rs::middleware::{Next, PendingStep, middleware};
use laravel_ai_rs::responses::data::{FinishReason, ToolCall};
use laravel_ai_rs::streaming::events::StreamEvent;
use laravel_ai_rs::{Agent, AgentExt, Error, Promptable, Tool, ToolError, ToolRequest};
use serde_json::{Map, Value, json};

fn app() -> Application {
    common::configure()
        .with_config(|config, _| {
            let ai = config.section_mut::<AiConfig>();
            for name in ["primary", "backup", "only"] {
                let settings = ai.provider_mut(name);
                settings.insert("driver".into(), "openai".into());
                settings.insert("key".into(), "test-key".into());
            }
        })
        .create()
}

fn tool_call() -> FakeResponse {
    ToolCall::new("call_1", "FixedNumberGenerator", Map::new()).into()
}

fn rate_limited() -> client::FakeResponse {
    client::response().status(429)
}

fn stream_reply(text: &str) -> client::FakeResponse {
    sse_response(&[response_created(), output_text_delta(text), output_text_done(text), completed(1, 1)])
}

#[laravel::test(app = app)]
async fn a_synchronous_prompt_threads_one_invocation_id_through_the_prompt_and_its_events(_app: Application) {
    let events = event::fake();
    AssistantAgent::fake(["Hello!"]);

    let response = AssistantAgent.prompt("Hi").await.unwrap();

    events.assert_dispatched_where::<PromptingAgent>(|e| e.invocation_id == response.invocation_id && e.prompt.invocation_id == response.invocation_id);
    events.assert_dispatched_where::<AgentPrompted>(|e| e.invocation_id == response.invocation_id);
}

#[laravel::test(app = app)]
async fn step_middleware_receives_the_invocation_id_the_run_reports(_app: Application) {
    AssistantAgent::fake(["Hello!"]);
    let seen = std::sync::Arc::new(std::sync::Mutex::new(None));
    let recorder = seen.clone();

    let response = AssistantAgent
        .with_middleware([middleware(move |step: PendingStep, next: Next| {
            *recorder.lock().unwrap() = step.invocation_id.clone();
            next(step)
        })])
        .prompt("Hi")
        .await
        .unwrap();

    assert_eq!(seen.lock().unwrap().as_deref(), Some(response.invocation_id.as_str()));
}

#[laravel::test(app = app)]
async fn every_failover_attempt_shares_the_run_invocation_id(_app: Application) {
    let events = event::fake();
    let _http = client::fake().with("*", client::sequence().push(rate_limited()).push(fake_response("Hello from the backup.")));

    let response = AssistantAgent.prompt("Hi").provider(["primary", "backup"]).await.unwrap();

    assert_eq!(response.text, "Hello from the backup.");
    events.assert_dispatched_where::<AgentFailedOver>(|e| e.invocation_id == response.invocation_id);
    let mut ids: Vec<String> = events.dispatched::<PromptingAgent>().iter().map(|e| e.invocation_id.clone()).collect();
    ids.dedup();
    assert_eq!(ids.len(), 1);
}

#[laravel::test(app = app)]
async fn step_events_are_dispatched_for_each_step_of_a_tool_calling_run(_app: Application) {
    let events = event::fake();
    MultiStepToolAgent::fake([tool_call(), "The number is 72019.".into()]);

    let response = MultiStepToolAgent.prompt("Generate a number").await.unwrap();

    events.assert_dispatched_times::<StartingStep>(2);
    events.assert_dispatched_times::<StepCompleted>(2);
    events.assert_dispatched_where::<StartingStep>(|e| {
        e.invocation_id == response.invocation_id && e.step_number == 0 && !e.is_final_step && !e.model.is_empty()
    });
    events.assert_dispatched_where::<StepCompleted>(|e| {
        e.invocation_id == response.invocation_id
            && e.step_number == 0
            && e.response.finish_reason == FinishReason::ToolCalls
            && e.response.tool_calls.len() == 1
    });
    events.assert_dispatched_where::<StepCompleted>(|e| {
        e.step_number == 1 && e.response.finish_reason == FinishReason::Stop && e.response.tool_calls.is_empty()
    });
}

#[laravel::test(app = app)]
async fn step_completed_carries_the_whole_step_response(_app: Application) {
    let events = event::fake();
    AssistantAgent::fake(["Hello!"]);

    AssistantAgent.prompt("Hi").await.unwrap();

    let starting = &events.dispatched::<StartingStep>()[0];
    let completed = &events.dispatched::<StepCompleted>()[0];
    assert_eq!(completed.response.text, "Hello!");
    assert!(completed.response.meta.model.as_deref().is_some_and(|m| !m.is_empty()));
    assert!(completed.response.meta.provider.as_deref().is_some_and(|p| !p.is_empty()));
    assert_eq!(completed.agent.name(), "AssistantAgent");
    assert!(std::sync::Arc::ptr_eq(&completed.agent, &starting.agent));
    assert!(completed.time > 0.0);
}

#[laravel::test(app = app)]
async fn starting_step_carries_the_messages_and_options_the_step_is_sent_with(_app: Application) {
    let events = event::fake();
    MultiStepToolAgent::fake([tool_call(), "The number is 72019.".into()]);

    MultiStepToolAgent.prompt("Generate a number").await.unwrap();

    let starting = events.dispatched::<StartingStep>();
    let (first, second) = (&starting[0], &starting[1]);
    assert_eq!(first.messages.len(), 1);
    assert!(matches!(first.messages[0], Message::User(_)));
    assert!(first.options.is_some());
    // The second step is sent the assistant turn and the tool result the first step produced...
    assert_eq!(second.messages.len(), 3);
    assert!(matches!(second.messages[2], Message::ToolResult(_)));
}

#[laravel::test(app = app)]
async fn step_events_are_dispatched_on_the_streaming_path(_app: Application) {
    let events = event::fake();
    AssistantAgent::fake(["Hello!"]);

    let mut response = AssistantAgent.stream("Hi").await.unwrap();
    response.collect_events().await.unwrap();

    events.assert_dispatched_times::<StartingStep>(1);
    events.assert_dispatched_where::<StepCompleted>(|e| {
        e.invocation_id == response.invocation_id && e.step_number == 0 && e.response.finish_reason == FinishReason::Stop
    });
}

#[laravel::test(app = app)]
async fn a_step_that_throws_carries_no_stream_error(_app: Application) {
    let events = event::fake();
    let _http = client::fake().with("*", rate_limited());

    let error = AssistantAgent.prompt("Hi").provider("only").await.unwrap_err();

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
    let failed = &events.dispatched::<StepFailed>()[0];
    assert!(failed.failure.rate_limited);
    assert!(!failed.failure.stream_error);
    assert!(failed.time > 0.0);
}

#[laravel::test(app = app)]
async fn a_failed_step_identifies_the_provider_and_model_that_failed_it(_app: Application) {
    let events = event::fake();
    let _http = client::fake().with("*", client::sequence().push(rate_limited()).push(fake_response("Hello from the backup.")));

    AssistantAgent.prompt("Hi").provider(["primary", "backup"]).await.unwrap();

    let starting = &events.dispatched::<StartingStep>()[0];
    let failed = &events.dispatched::<StepFailed>()[0];
    // Failover attempts share an invocation id and both restart at step zero, so the step events must name their own provider...
    assert_eq!(failed.agent.name(), "AssistantAgent");
    assert_eq!(failed.provider.name(), starting.provider.name());
    assert_eq!(failed.provider.name(), "primary");
    assert_eq!(failed.model, starting.model);
}

#[laravel::test(app = app)]
async fn every_step_event_names_the_provider_and_model_the_step_ran_against(_app: Application) {
    let events = event::fake();
    MultiStepToolAgent::fake([tool_call(), "The number is 72019.".into()]);

    MultiStepToolAgent.prompt("Generate a number").await.unwrap();

    let starting = &events.dispatched::<StartingStep>()[0];
    let completed = &events.dispatched::<StepCompleted>()[0];
    assert!(std::sync::Arc::ptr_eq(&completed.provider, &starting.provider));
    assert_eq!(completed.model, starting.model);
    assert_eq!(completed.is_final_step, starting.is_final_step);
    assert!(std::sync::Arc::ptr_eq(&completed.agent, &starting.agent));
}

#[laravel::test(app = app)]
async fn a_throwing_tool_dispatches_tool_failed_and_the_run_continues(_app: Application) {
    let events = event::fake();
    ToolUsingAgent::fake([tool_call(), json!({"number": 5}).into()]);

    ToolUsingAgent { fixed: true, tool_throws_exception: true }.prompt("Generate").await.unwrap();

    events.assert_dispatched_where::<ToolFailed>(|e| e.tool.name() == "FixedNumberGenerator" && e.error == "Forced to throw exception.");
    events.assert_not_dispatched::<ToolInvoked>();
    events.assert_not_dispatched::<AgentFailed>();
    let invoking = &events.dispatched::<InvokingTool>()[0];
    let failed = &events.dispatched::<ToolFailed>()[0];
    assert_eq!(failed.tool_invocation_id, invoking.tool_invocation_id);
    assert_eq!(failed.invocation_id, invoking.invocation_id);
}

#[laravel::test(app = app)]
async fn a_recoverable_failover_does_not_report_the_run_as_failed(_app: Application) {
    let events = event::fake();
    let _http = client::fake().with("*", client::sequence().push(rate_limited()).push(fake_response("Hello from the backup.")));

    let response = AssistantAgent.prompt("Hi").provider(["primary", "backup"]).await.unwrap();

    assert_eq!(response.text, "Hello from the backup.");
    // The recoverable attempt is reported through the per-step event, not the terminal one...
    events.assert_dispatched_where::<StepFailed>(|e| e.invocation_id == response.invocation_id);
    events.assert_dispatched::<AgentFailedOver>();
    events.assert_dispatched::<AgentPrompted>();
    events.assert_not_dispatched::<AgentFailed>();
}

#[laravel::test(app = app)]
async fn a_recoverable_failover_does_not_report_the_streamed_run_as_failed(_app: Application) {
    let events = event::fake();
    let _http = client::fake().with("*", client::sequence().push(rate_limited()).push(stream_reply("Hello from the backup.")));

    let mut response = AssistantAgent.stream("Hi").provider(["primary", "backup"]).await.unwrap();
    response.collect_events().await.unwrap();

    events.assert_dispatched::<StepFailed>();
    events.assert_dispatched::<AgentFailedOver>();
    events.assert_dispatched::<AgentStreamed>();
    events.assert_not_dispatched::<AgentFailed>();
}

#[laravel::test(app = app)]
async fn a_run_that_exhausts_every_provider_reports_the_failure_once(_app: Application) {
    let events = event::fake();
    let _http = client::fake().with("*", client::sequence().push(rate_limited()).push(rate_limited()));

    let error = AssistantAgent.prompt("Hi").provider(["primary", "backup"]).await.unwrap_err();

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
    events.assert_dispatched_times::<AgentFailedOver>(1);
    events.assert_dispatched_times::<AgentFailed>(1);
    let failed = &events.dispatched::<AgentFailed>()[0];
    let failed_over = &events.dispatched::<AgentFailedOver>()[0];
    assert_eq!(failed.invocation_id, failed_over.invocation_id);
    assert_eq!(failed.prompt.prompt, "Hi");
}

#[laravel::test(app = app)]
async fn a_streamed_run_that_exhausts_every_provider_reports_the_failure_once(_app: Application) {
    let events = event::fake();
    let _http = client::fake().with("*", client::sequence().push(rate_limited()).push(rate_limited()));

    let mut response = AssistantAgent.stream("Hi").provider(["primary", "backup"]).await.unwrap();
    let error = response.collect_events().await.unwrap_err();

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
    events.assert_dispatched_times::<AgentFailedOver>(1);
    events.assert_dispatched_times::<AgentFailed>(1);
    events.assert_dispatched_where::<AgentFailed>(|e| e.invocation_id == response.invocation_id);
}

#[laravel::test(app = app)]
async fn a_single_provider_run_with_no_failover_still_reports_a_failoverable_failure(_app: Application) {
    let events = event::fake();
    let _http = client::fake().with("*", rate_limited());

    let error = AssistantAgent.prompt("Hi").provider("only").await.unwrap_err();

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
    events.assert_dispatched_times::<AgentFailed>(1);
    events.assert_not_dispatched::<AgentFailedOver>();
}

#[laravel::test(app = app)]
async fn a_single_provider_stream_with_no_failover_still_reports_a_failoverable_failure(_app: Application) {
    let events = event::fake();
    let _http = client::fake().with("*", rate_limited());

    let mut response = AssistantAgent.stream("Hi").provider("only").await.unwrap();
    let error = response.collect_events().await.unwrap_err();

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
    events.assert_dispatched_times::<AgentFailed>(1);
    events.assert_not_dispatched::<AgentFailedOver>();
}

#[laravel::test(app = app)]
async fn a_failing_gateway_dispatches_step_failed_and_agent_failed_instead_of_agent_prompted(_app: Application) {
    let events = event::fake();
    AssistantAgent::fake([FakeResponse::fail(|| Error::Runtime("Provider exploded.".into()))]);

    let error = AssistantAgent.prompt("Hi").await.unwrap_err();

    assert!(matches!(&error, Error::Runtime(m) if m == "Provider exploded."), "{error:?}");
    events.assert_dispatched_where::<StepFailed>(|e| e.step_number == 0 && e.failure.message == "Provider exploded.");
    events.assert_dispatched_where::<AgentFailed>(|e| e.prompt.prompt == "Hi" && e.failure.message == "Provider exploded.");
    events.assert_not_dispatched::<AgentPrompted>();
    assert_eq!(events.dispatched::<StepFailed>()[0].invocation_id, events.dispatched::<AgentFailed>()[0].invocation_id);
}

#[laravel::test(app = app)]
async fn a_failing_stream_dispatches_agent_failed_instead_of_agent_streamed(_app: Application) {
    let events = event::fake();
    AssistantAgent::fake([FakeResponse::fail(|| Error::Runtime("Stream exploded.".into()))]);

    let mut response = AssistantAgent.stream("Hi").await.unwrap();
    let error = response.collect_events().await.unwrap_err();

    assert!(matches!(&error, Error::Runtime(m) if m == "Stream exploded."), "{error:?}");
    events.assert_dispatched::<StepFailed>();
    events.assert_dispatched_where::<AgentFailed>(|e| e.invocation_id == response.invocation_id && e.failure.message == "Stream exploded.");
    events.assert_not_dispatched::<AgentStreamed>();
}

fn research_fails() -> FakeResponse {
    FakeResponse::fail(|| Error::Runtime("Research failed.".into()))
}

fn delegate_call(id: &str) -> FakeResponse {
    let serde_json::Value::Object(arguments) = json!({"task": "Research Laravel"}) else { unreachable!() };
    ToolCall::new(id, "research_agent", arguments).into()
}

#[laravel::test(app = app)]
async fn a_sub_agent_that_throws_dispatches_tool_failed_and_the_run_continues(_app: Application) {
    let events = event::fake();
    DelegatingAgent::fake([delegate_call("call_123"), "The research could not be completed.".into()]);
    ResearchAgent::fake([research_fails()]);

    let response = DelegatingAgent.prompt("Delegate research about Laravel").await.unwrap();

    let invoking = events.dispatched::<InvokingTool>().remove(0);
    events.assert_dispatched_where::<ToolFailed>(|e| e.tool_invocation_id == invoking.tool_invocation_id && e.error == "Research failed.");
    events.assert_not_dispatched::<ToolInvoked>();
    events.assert_dispatched_where::<AgentFailed>(|e| e.prompt.agent.agent_type_id() == TypeId::of::<ResearchAgent>());
    let result = &response.steps[0].tool_results[0];
    assert!(result.failed);
    assert_eq!(result.result, json!("The tool call failed: Research failed."));
}

#[laravel::test(app = app)]
async fn a_sub_agent_that_throws_while_streamed_as_a_tool_dispatches_tool_failed_and_the_run_continues(_app: Application) {
    let events = event::fake();
    DelegatingAgent::fake([delegate_call("call_123"), "The research could not be completed.".into()]);
    ResearchAgent::fake([research_fails()]);

    let mut response = DelegatingAgent.stream("Delegate research about Laravel").await.unwrap();
    let streamed = response.collect_events().await.unwrap();

    let invoking = events.dispatched::<InvokingTool>().remove(0);
    events.assert_dispatched_where::<ToolFailed>(|e| e.tool_invocation_id == invoking.tool_invocation_id && e.error == "Research failed.");
    events.assert_not_dispatched::<ToolInvoked>();
    events.assert_dispatched_where::<AgentFailed>(|e| e.prompt.agent.agent_type_id() == TypeId::of::<ResearchAgent>());
    let result = streamed
        .iter()
        .find_map(|event| match event {
            StreamEvent::ToolResult(result) if !result.preliminary => Some(result),
            _ => None,
        })
        .unwrap();
    assert!(!result.successful);
    assert_eq!(result.error.as_deref(), Some("The tool call failed: Research failed."));
}

#[laravel::test(app = app)]
async fn a_sub_agent_prompt_is_linked_to_the_parent_invocation_and_tool_invocation(_app: Application) {
    let events = event::fake();
    DelegatingAgent::fake([delegate_call("call_123"), "Research delegated.".into()]);
    ResearchAgent::fake(["Research result"]);

    let response = DelegatingAgent.prompt("Delegate research about Laravel").await.unwrap();

    let invoking = events.dispatched::<InvokingTool>().remove(0);
    events.assert_dispatched_where::<PromptingAgent>(|e| {
        e.prompt.agent.agent_type_id() == TypeId::of::<ResearchAgent>()
            && e.prompt.parent_invocation_id.as_deref() == Some(response.invocation_id.as_str())
            && e.prompt.parent_tool_invocation_id.as_deref() == Some(invoking.tool_invocation_id.as_str())
    });
    events.assert_dispatched_where::<PromptingAgent>(|e| {
        e.prompt.agent.agent_type_id() == TypeId::of::<DelegatingAgent>()
            && e.prompt.parent_invocation_id.is_none()
            && e.prompt.parent_tool_invocation_id.is_none()
    });
}

/// tests/Fixtures/Tools/AgentCallingTool.php
struct AgentCallingTool;

#[async_trait::async_trait]
impl Tool for AgentCallingTool {
    fn description(&self) -> String {
        "Delegates to a research agent from within the tool handler.".into()
    }

    async fn handle(&self, _request: ToolRequest) -> Result<String, ToolError> {
        let response = ResearchAgent.prompt("Research Laravel").await.map_err(|e| ToolError::new(e.to_string()))?;
        Ok(response.text.clone())
    }
}

/// tests/Fixtures/Agents/DelegatingViaCustomToolAgent.php
struct DelegatingViaCustomToolAgent;

impl Agent for DelegatingViaCustomToolAgent {
    fn instructions(&self) -> String {
        "You delegate through a hand written tool.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(AgentCallingTool)]
    }
}

#[laravel::test(app = app)]
async fn an_agent_prompted_from_a_hand_written_tool_is_linked_to_the_parent_invocation(_app: Application) {
    let events = event::fake();
    DelegatingViaCustomToolAgent::fake([FakeResponse::from(ToolCall::new("call_1", "AgentCallingTool", Map::new())), "Done.".into()]);
    ResearchAgent::fake(["Research result"]);

    let response = DelegatingViaCustomToolAgent.prompt("Go").await.unwrap();

    let invoking = events.dispatched::<InvokingTool>().remove(0);
    events.assert_dispatched_where::<PromptingAgent>(|e| {
        e.prompt.agent.agent_type_id() == TypeId::of::<ResearchAgent>()
            && e.prompt.parent_invocation_id.as_deref() == Some(response.invocation_id.as_str())
            && e.prompt.parent_tool_invocation_id.as_deref() == Some(invoking.tool_invocation_id.as_str())
    });
}

#[laravel::test(app = app)]
async fn the_parent_invocation_is_restored_once_a_tool_call_finishes(_app: Application) {
    let events = event::fake();
    DelegatingAgent::fake([delegate_call("call_1"), "Delegated.".into()]);
    ResearchAgent::fake(["Research result"]);
    DelegatingAgent.prompt("Delegate").await.unwrap();

    ResearchAgent::fake(["Standalone result"]);
    ResearchAgent.prompt("Standalone").await.unwrap();

    let standalone = events
        .dispatched::<PromptingAgent>()
        .into_iter()
        .rev()
        .find(|e| e.prompt.agent.agent_type_id() == TypeId::of::<ResearchAgent>())
        .unwrap();
    assert!(standalone.prompt.parent_invocation_id.is_none());
    assert!(standalone.prompt.parent_tool_invocation_id.is_none());
}

#[test]
fn the_parent_invocation_never_travels_outside_the_current_process() {
    // The pair lives in a task-local scoped to the tool call's future, so nothing outside it
    // (a queued job, a later prompt, another task) can observe it.
    assert_eq!(laravel_ai_rs::support::parent_invocation(), (None, None));
}

/// Unfaked agents share one memoized provider, and therefore one generation loop, which is the
/// case the tool invocation id has to survive.
fn shared_provider_app() -> Application {
    common::configure()
        .with_config(|config, _| {
            let ai = config.section_mut::<AiConfig>();
            ai.default = "shared".into();
            let settings = ai.provider_mut("shared");
            settings.insert("driver".into(), "groq".into());
            settings.insert("key".into(), "test-key".into());
        })
        .create()
}

#[laravel::test(app = shared_provider_app)]
async fn a_nested_sub_agent_sharing_the_parent_provider_instance_does_not_overwrite_the_parent_tool_invocation_id(_app: Application) {
    let events = event::fake();
    let _http = client::fake().prevent_stray_requests().with(
        "*",
        client::sequence()
            .push(groq::tool_call_response("middle_manager", json!({"task": "Deep-dive on Laravel caching"}), "call_001"))
            .push(groq::tool_call_response("research_agent", json!({"task": "Research Laravel caching internals"}), "call_002"))
            .push(groq::response("Deep research result"))
            .push(groq::response("Research delegated."))
            .push(groq::response("Delegated to middle manager.")),
    );

    OrchestratorAgent.prompt("Do a deep dive on Laravel caching").await.unwrap();

    let invoking = events.dispatched::<InvokingTool>();
    let invoked = events.dispatched::<ToolInvoked>();
    assert_eq!(invoking.len(), 2);
    assert_eq!(invoked.len(), 2);

    for agent in ["middle_manager", "research_agent"] {
        let start = invoking.iter().find(|e| e.tool.name() == agent).expect("an InvokingTool event");
        let end = invoked.iter().find(|e| e.tool.name() == agent).expect("a ToolInvoked event");
        assert_eq!(end.tool_invocation_id, start.tool_invocation_id);
    }

    let ids: std::collections::HashSet<_> = invoking.iter().map(|e| e.tool_invocation_id.clone()).collect();
    assert_eq!(ids.len(), 2);
}

fn user() -> Participant {
    Participant::new("stdClass", 1)
}

#[laravel::test(app = app)]
async fn conversation_title_generation_does_not_report_steps_against_the_run_that_triggered_it(_app: Application) {
    use_store(Arc::new(FakeConversationStore));
    let events = event::fake();
    RememberingAssistantAgent::fake(["Fake response", "A Nice Title"]);

    let response = RememberingAssistantAgent::default().for_user(user()).prompt("Test prompt").await.unwrap();

    assert_eq!(events.dispatched::<StartingStep>().iter().filter(|e| e.invocation_id == response.invocation_id).count(), 1);
    assert_eq!(events.dispatched::<StepCompleted>().iter().filter(|e| e.invocation_id == response.invocation_id).count(), 1);
}

/// The `conversation title events` group's `beforeEach`: titles on, Groq keyed.
fn title_app() -> Application {
    title_app_with(|_| {})
}

fn title_app_with(events: impl FnOnce(&mut laravel::event::Dispatcher) + 'static) -> Application {
    common::configure()
        .with_config(|config, _| {
            let ai = config.section_mut::<AiConfig>();
            ai.conversations.generate_title = true;
            ai.provider_mut("groq").insert("key".into(), "test-key".into());
        })
        .with_events(move |dispatcher, _| events(dispatcher))
        .create()
}

fn in_memory_store() -> InMemoryConversationStore {
    let store = InMemoryConversationStore::default();
    use_store(Arc::new(store.clone()));
    store
}

#[laravel::test(app = title_app)]
async fn conversation_title_generation_is_reported_as_its_own_agent_run(_app: Application) {
    let _store = in_memory_store();
    let events = event::fake();
    let _http = client::fake()
        .prevent_stray_requests()
        .with("*", client::sequence().push(groq::response("Hello there.")).push(groq::response("Greeting Conversation")));

    let response = RememberingAssistantAgent::default().for_user(user()).prompt("Hello").provider("groq").await.unwrap();

    let titles: Vec<_> = events
        .dispatched::<AgentPrompted>()
        .into_iter()
        .filter(|e| e.prompt.parent_invocation_id.as_deref() == Some(response.invocation_id.as_str()))
        .collect();
    assert_eq!(titles.len(), 1);
    let title = &titles[0];

    assert_ne!(title.invocation_id, response.invocation_id);
    assert_eq!(title.prompt.provider.name(), "groq");
    assert_eq!(title.prompt.model, "openai/gpt-oss-20b");
    assert_eq!(title.prompt.prompt, "Hello");
    assert_eq!(title.text, "Greeting Conversation");

    let title_invocation = title.invocation_id.clone();
    events.assert_dispatched_where::<StepCompleted>(move |e| e.invocation_id == title_invocation);
}

#[laravel::test(app = title_app)]
async fn a_failed_conversation_title_run_falls_back_to_the_prompt_without_failing_the_turn(_app: Application) {
    let store = in_memory_store();
    let events = event::fake();
    let _http = client::fake()
        .prevent_stray_requests()
        .with("*", client::sequence().push(groq::response("Hello there.")).push(client::response().status(500)));

    let response = RememberingAssistantAgent::default().for_user(user()).prompt("Hello").provider("groq").await.unwrap();

    assert_eq!(response.text, "Hello there.");
    assert_eq!(store.conversations()[response.conversation_id.as_deref().unwrap()].2, "Hello");

    let failed = events.dispatched::<AgentFailed>();
    assert_eq!(failed.len(), 1);
    assert_eq!(failed[0].prompt.agent.agent_type_id(), TypeId::of::<ConversationTitleAgent>());
    assert_eq!(failed[0].prompt.parent_invocation_id.as_deref(), Some(response.invocation_id.as_str()));
    assert!(failed[0].failure.message.contains("500"), "{}", failed[0].failure.message);
}

#[laravel::test(app = title_app)]
async fn a_turn_that_fails_after_a_step_reports_its_title_run_against_the_failed_run(_app: Application) {
    let _store = in_memory_store();
    let events = event::fake();
    let _http = client::fake().prevent_stray_requests().with(
        "*",
        client::sequence()
            .push(groq::default_tool_call_response())
            .push(client::response().status(500))
            .push(groq::response("Number Report")),
    );

    let error = RememberingToolUsingAgent::default().for_user(user()).prompt("Generate a number").provider("groq").await.unwrap_err();
    assert!(error.to_string().contains("500"), "{error}");

    let failed = events.dispatched::<AgentFailed>();
    assert_eq!(failed.len(), 1);
    let failed_run = failed[0].invocation_id.clone();

    events.assert_dispatched_where::<AgentPrompted>(move |e| {
        e.prompt.parent_invocation_id.as_deref() == Some(failed_run.as_str()) && e.text == "Number Report"
    });
}

fn title_app_with_throwing_listener() -> Application {
    title_app_with(|events| {
        events.listen(|event: Event<AgentPrompted>| async move {
            if event.prompt.parent_invocation_id.is_some() {
                return Err(laravel::Error::msg("observability backend is down"));
            }
            Ok(())
        });
    })
}

#[laravel::test(app = title_app_with_throwing_listener)]
async fn a_throwing_listener_on_the_title_run_does_not_fail_the_turn(_app: Application) {
    let store = in_memory_store();
    let _http = client::fake()
        .prevent_stray_requests()
        .with("*", client::sequence().push(groq::response("Hello there.")).push(groq::response("Greeting Conversation")));

    let response = RememberingAssistantAgent::default().for_user(user()).prompt("Hello").provider("groq").await.unwrap();

    assert_eq!(response.text, "Hello there.");
    assert_eq!(store.conversations()[response.conversation_id.as_deref().unwrap()].2, "Hello");
}

fn title_app_without_titles() -> Application {
    common::configure()
        .with_config(|config, _| {
            let ai = config.section_mut::<AiConfig>();
            ai.conversations.generate_title = false;
            ai.provider_mut("groq").insert("key".into(), "test-key".into());
        })
        .create()
}

#[laravel::test(app = title_app_without_titles)]
async fn disabled_conversation_title_generation_makes_no_title_call(_app: Application) {
    let _store = in_memory_store();
    let http = client::fake().prevent_stray_requests().with("*", client::sequence().push(groq::response("Hello there.")));

    RememberingAssistantAgent::default().for_user(user()).prompt("Hello").provider("groq").await.unwrap();

    assert_eq!(http.sent().len(), 1);
}

fn approvals_app() -> Application {
    common::configure_with_database()
        .with_config(|config, _| config.section_mut::<AiConfig>().conversations.generate_title = false)
        .create()
}

fn anthropic_message(id: &str, content: serde_json::Value, stop_reason: &str) -> client::FakeResponse {
    client::response().json(json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": content,
        "stop_reason": stop_reason,
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }))
}

#[laravel::test(app = approvals_app)]
async fn a_tool_that_fails_while_resuming_an_approval_reports_the_failure_once_and_continues_the_run(_app: Application) {
    let events = event::fake();
    let _http = client::fake().with(
        "api.anthropic.com/*",
        client::sequence()
            .push(anthropic_message(
                "msg_tool_1",
                json!([{"type": "tool_use", "id": "toolu_1", "name": "ThrowingApprovableGenerator", "input": {}}]),
                "tool_use",
            ))
            .push(anthropic_message("msg_2", json!([{"type": "text", "text": "The tool could not run."}]), "end_turn")),
    );

    let paused = RememberingThrowingApprovableAgent::default().for_user(user()).prompt("Generate a number").provider("anthropic").await.unwrap();
    assert!(paused.has_pending_approvals());

    let resumed = RememberingThrowingApprovableAgent::default()
        .continue_conversation(paused.conversation_id.clone().unwrap(), Some(user()))
        .prompt(Decisions::new([("toolu_1", true)]).unwrap())
        .provider("anthropic")
        .await
        .unwrap();

    // The resume path turns the failure into a tool result, so the run survives but still reports the failure exactly once...
    let failures = events.dispatched::<ToolFailed>();
    assert_eq!(failures.len(), 1);
    events.assert_not_dispatched::<ToolInvoked>();
    events.assert_not_dispatched::<AgentFailed>();

    assert_eq!(resumed.text, "The tool could not run.");

    let invoking = events.dispatched::<InvokingTool>().remove(0);
    assert_eq!(failures[0].error, "Forced to throw exception.");
    assert_eq!(failures[0].tool_invocation_id, invoking.tool_invocation_id);
}

fn only_groq_app() -> Application {
    common::configure()
        .with_config(|config, _| {
            let ai = config.section_mut::<AiConfig>();
            let settings = ai.provider_mut("only");
            settings.insert("driver".into(), "groq".into());
            settings.insert("key".into(), "test-key".into());
        })
        .create()
}

#[laravel::test(app = only_groq_app)]
async fn a_provider_error_inside_the_stream_closes_the_step_it_opened(_app: Application) {
    let events = event::fake();
    let _http = client::fake().prevent_stray_requests().with("*", client::sequence().push(groq::stream_error_response("Upstream exploded.")));

    let mut response = AssistantAgent.stream("Hi").provider("only").await.unwrap();
    let error = response.collect_events().await.unwrap_err();
    assert!(error.to_string().contains("Upstream exploded."), "{error}");

    // The provider reported the error in the stream rather than throwing, but the step still has to close...
    assert_eq!(events.dispatched::<StartingStep>().len(), 1);
    assert_eq!(events.dispatched::<StepFailed>().len(), 1);
    events.assert_not_dispatched::<StepCompleted>();
    events.assert_dispatched::<AgentFailed>();
    events.assert_not_dispatched::<AgentStreamed>();

    let starting = events.dispatched::<StartingStep>().remove(0);
    let failed = events.dispatched::<StepFailed>().remove(0);

    assert_eq!(failed.invocation_id, starting.invocation_id);
    assert_eq!(failed.step_number, starting.step_number);
    assert!(failed.failure.stream_error);
    assert_eq!(failed.failure.message, "Upstream exploded.");

    // The provider's own classification rides on the error, so a listener never loses the error's type or metadata...
    let Error::Stream(Some(event)) = &error else { panic!("expected a stream error, got {error:?}") };
    assert_eq!(event.message, "Upstream exploded.");
    assert_eq!(event.kind, "server_error");
}

type Recorded = Arc<std::sync::Mutex<Vec<&'static str>>>;

fn recorded() -> &'static Recorded {
    static RECORDED: std::sync::OnceLock<Recorded> = std::sync::OnceLock::new();
    RECORDED.get_or_init(Recorded::default)
}

fn rethrowing_tool_failures_app() -> Application {
    common::configure()
        .with_config(|config, _| {
            let ai = config.section_mut::<AiConfig>();
            for name in ["primary", "backup"] {
                let settings = ai.provider_mut(name);
                settings.insert("driver".into(), "groq".into());
                settings.insert("key".into(), "test-key".into());
            }
        })
        .with_events(|events, _| {
            events.listen(|event: Event<ToolFailed>| async move { Err::<(), _>(laravel::Error::msg(event.error.clone())) });
            events.listen(|_: Event<AgentFailed>| async {
                recorded().lock().unwrap().push("AgentFailed");
                Ok::<(), laravel::Error>(())
            });
            events.listen(|_: Event<AgentFailedOver>| async {
                recorded().lock().unwrap().push("AgentFailedOver");
                Ok::<(), laravel::Error>(())
            });
        })
        .create()
}

#[laravel::test(app = rethrowing_tool_failures_app)]
async fn a_streamed_failure_after_the_stream_started_reports_the_run_as_failed(_app: Application) {
    recorded().lock().unwrap().clear();
    let _http = client::fake()
        .prevent_stray_requests()
        .with("*", client::sequence().push(groq::stream_tool_call_response("RateLimitedNumberGenerator", "call_123")));

    let mut response = RateLimitedToolAgent.stream("Generate").provider(["primary", "backup"]).await.unwrap();

    let mut seen = 0;
    // The stream had already reached the consumer, so the run can no longer be replayed against the backup...
    let error = response.each(|_| {
        seen += 1;
        true
    })
    .await
    .unwrap_err();
    assert!(error.to_string().contains("Rate limited while running the tool."), "{error}");
    assert!(seen > 0);

    let recorded = recorded().lock().unwrap().clone();
    assert_eq!(recorded.iter().filter(|e| **e == "AgentFailed").count(), 1);
    assert!(!recorded.contains(&"AgentFailedOver"));
}

#[laravel::test(app = app)]
async fn a_sub_agent_that_throws_after_streaming_output_ends_its_tool_call_with_a_failed_result(_app: Application) {
    let events = event::fake();
    let Value::Object(task) = json!({"task": "Research Laravel"}) else { unreachable!() };
    OrchestratorAgent::fake([
        FakeResponse::from(ToolCall::new("call_123", "middle_manager", task.clone())),
        "The research could not be completed.".into(),
    ]);
    MiddleManagerAgent::fake([FakeResponse::from(ToolCall::new("call_456", "research_agent", task)), research_fails()]);
    ResearchAgent::fake(["Laravel is a PHP framework."]);

    let mut response = OrchestratorAgent.stream("Delegate research about Laravel").await.unwrap();
    let streamed = response.collect_events().await.unwrap();
    let results: Vec<_> = streamed
        .iter()
        .filter_map(|event| match event {
            StreamEvent::ToolResult(result) => Some(result),
            _ => None,
        })
        .collect();

    events.assert_dispatched_where::<ToolFailed>(|e| e.tool.sub_agent().is_some() && e.tool.name() == "middle_manager" && e.error == "Research failed.");

    let (first, last) = (results.first().unwrap(), results.last().unwrap());
    assert!(first.preliminary);
    assert!(first.successful);
    assert!(!last.preliminary);
    assert!(!last.successful);
    assert_eq!(last.error.as_deref(), Some("The tool call failed: Research failed."));
}

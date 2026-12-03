//! Ported from tests/Feature/AgentEventsTest.php.
//!
//! PHP runs the failover cases against Groq; until that provider lands they run against two
//! OpenAI-driver providers, which fail over the same way. Events carry a `Failure` (message,
//! failoverable, rate limited, stream error) where PHP carries the exception. Sub-agent,
//! conversation title, approval and parent-invocation cases come with those features.

mod common;

use common::agents::{AssistantAgent, MultiStepToolAgent, ToolUsingAgent};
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
use laravel_ai_rs::{AgentExt, Error, Promptable};
use serde_json::{Map, json};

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

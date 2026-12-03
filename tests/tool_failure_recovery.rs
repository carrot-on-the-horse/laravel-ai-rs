//! Ported from tests/Feature/ToolFailureRecoveryTest.php.
//!
//! PHP also asserts the tool's exception is reported to the exception handler; the Rust tool
//! error is a value, so only the failed result and the run outcome are checked.

mod common;

use common::agents::ThrowingToolAgent;
use laravel::event::Event;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use laravel_ai_rs::events::{InvokingTool, ToolFailed};
use laravel_ai_rs::gateway::fake::FakeResponse;
use laravel_ai_rs::responses::data::ToolCall;
use laravel_ai_rs::streaming::events::{StreamEvent, combine_text};
use serde_json::Map;

fn app() -> Application {
    common::configure().create()
}

fn app_with_failing_invoking_listener() -> Application {
    common::configure()
        .with_events(|events, _| {
            events.listen(|_: Event<InvokingTool>| async { Err::<(), _>(laravel::Error::msg("Listener failed.")) });
        })
        .create()
}

fn app_rethrowing_tool_failures() -> Application {
    common::configure()
        .with_events(|events, _| {
            events.listen(|event: Event<ToolFailed>| async move { Err::<(), _>(laravel::Error::msg(event.error.clone())) });
        })
        .create()
}

fn tool_call() -> FakeResponse {
    ToolCall::new("call_1", "FixedNumberGenerator", Map::new()).into()
}

#[laravel::test(app = app)]
async fn a_throwing_tool_returns_a_failed_result_to_the_model(_app: Application) {
    ThrowingToolAgent::fake([tool_call(), "The tool could not run.".into()]);

    let response = ThrowingToolAgent.prompt("Generate").await.unwrap();

    assert_eq!(response.text, "The tool could not run.");
    assert_eq!(response.tool_results.len(), 1);
    assert!(!response.tool_results[0].successful());
    assert_eq!(response.tool_results[0].error(), Some("The tool call failed: Forced to throw exception."));
}

#[laravel::test(app = app)]
async fn a_throwing_tool_streams_a_failed_result(_app: Application) {
    ThrowingToolAgent::fake([tool_call(), "The tool could not run.".into()]);

    let mut response = ThrowingToolAgent.stream("Generate").await.unwrap();
    let events = response.collect_events().await.unwrap();

    let results: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::ToolResult(result) => Some(result),
            _ => None,
        })
        .collect();
    assert_eq!(results.len(), 1);
    assert!(!results[0].successful);
    assert_eq!(results[0].error.as_deref(), Some("The tool call failed: Forced to throw exception."));
    assert_eq!(combine_text(&events), "The tool could not run.");
}

#[laravel::test(app = app_with_failing_invoking_listener)]
async fn an_exception_from_a_tool_event_listener_still_fails_the_run(_app: Application) {
    ThrowingToolAgent::fake([tool_call(), "Never reached.".into()]);

    let error = ThrowingToolAgent.prompt("Generate").await.unwrap_err();

    assert!(error.to_string().contains("Listener failed."), "{error}");
}

#[laravel::test(app = app_rethrowing_tool_failures)]
async fn a_tool_failed_listener_that_rethrows_fails_the_run_with_the_tool_exception(_app: Application) {
    ThrowingToolAgent::fake([tool_call(), "Never reached.".into()]);

    let error = ThrowingToolAgent.prompt("Generate").await.unwrap_err();

    assert!(error.to_string().contains("Forced to throw exception."), "{error}");
    assert!(!error.to_string().contains("The tool call failed"), "{error}");
}

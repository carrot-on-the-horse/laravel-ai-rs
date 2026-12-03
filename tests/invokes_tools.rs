//! Ported from tests/Unit/Gateway/InvokesToolsTest.php.
//!
//! PHP's `executeTool()` is `laravel_ai_rs::gateway::text_loop::invoke_tool`, and its
//! `ToolExecutionException` is `Error::ToolExecution`. A PHP `RunContext` carries its own
//! event dispatcher; a Rust one reports through the application's dispatcher, so each test's
//! contexts have their own invocation ids and the listeners record events by invocation id.
//!
//! Skipped:
//! - "only the tool handler itself can fail a tool invocation": PHP's handler can return a
//!   `Stringable` that throws when the loop stringifies it after `ToolInvoked`. A Rust handler
//!   returns its output as a `String`, so there is nothing left to fail after the handler.

mod common;

use std::sync::{Arc, Mutex};

use laravel::event::Event;
use laravel::testing::prelude::*;
use laravel_ai_rs::events::{InvokingTool, RunContext, ToolFailed, ToolInvoked};
use laravel_ai_rs::gateway::text_loop::invoke_tool;
use laravel_ai_rs::manager::AiManager;
use laravel_ai_rs::{Agent, Error, Tool, ToolError, ToolRequest};
use serde_json::{Map, Value, json};

/// What a listener saw: the event's invocation id, and a description of the event.
static SEEN: Mutex<Vec<(String, String)>> = Mutex::new(Vec::new());

fn record(invocation_id: &str, entry: String) {
    SEEN.lock().unwrap().push((invocation_id.to_string(), entry));
}

/// The entries recorded for the given invocation ids, in order, each labelled by its context.
fn seen(labels: &[(&str, &str)]) -> Vec<String> {
    SEEN.lock()
        .unwrap()
        .iter()
        .filter_map(|(id, entry)| labels.iter().find(|(label_id, _)| label_id == id).map(|(_, label)| format!("{label} {entry}")))
        .collect()
}

/// The time each event reported, by kind, for an invocation id.
static TIMES: Mutex<Vec<(String, f64)>> = Mutex::new(Vec::new());

fn app() -> Application {
    common::configure()
        .with_events(|events, _| {
            events.listen(|event: Event<InvokingTool>| async move {
                record(&event.invocation_id, format!("invoking {}:{}", event.tool.description(), event.tool_invocation_id));
                Ok::<(), laravel::Error>(())
            });
            events.listen(|event: Event<ToolInvoked>| async move {
                record(&event.invocation_id, format!("invoked {}:{}:{}", event.tool.description(), event.result.as_str().unwrap_or_default(), event.tool_invocation_id));
                TIMES.lock().unwrap().push((event.invocation_id.clone(), event.time));
                if event.invocation_id.starts_with("throwing-") {
                    return Err(laravel::Error::msg("Listener exploded."));
                }
                Ok(())
            });
            events.listen(|event: Event<ToolFailed>| async move {
                record(&event.invocation_id, format!("failed {}:{}:{}:{}", event.tool.description(), event.error, Value::Object(event.arguments.clone()), event.tool_invocation_id));
                Ok::<(), laravel::Error>(())
            });
        })
        .create()
}

type Handler = dyn Fn() -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<String, ToolError>> + Send>> + Send + Sync;

/// `stubTool()`: a tool described by its name, answering with its handler.
struct StubTool {
    name: String,
    handler: Box<Handler>,
}

fn stub_tool<F>(name: &str, handler: impl Fn() -> F + Send + Sync + 'static) -> Arc<dyn Tool>
where
    F: std::future::Future<Output = Result<String, ToolError>> + Send + 'static,
{
    Arc::new(StubTool { name: name.into(), handler: Box::new(move || Box::pin(handler())) })
}

#[async_trait::async_trait]
impl Tool for StubTool {
    fn description(&self) -> String {
        self.name.clone()
    }

    async fn handle(&self, _request: ToolRequest) -> Result<String, ToolError> {
        (self.handler)().await
    }
}

struct StubAgent;

impl Agent for StubAgent {
    fn instructions(&self) -> String {
        String::new()
    }
}

/// `stubRunContext()`, with a fresh invocation id under the given prefix.
fn stub_run_context(prefix: &str) -> RunContext {
    let provider = AiManager::current().text_provider("groq").unwrap();
    RunContext::new(format!("{prefix}{}", laravel_ai_rs::support::uuid()), Arc::new(StubAgent), provider, "stub-model")
}

/// Drop the tool invocation id an entry ends with.
fn without_ids(entries: Vec<String>) -> Vec<String> {
    entries.into_iter().map(|entry| entry.rsplit_once(':').map_or(entry.clone(), |(rest, _)| rest.to_string())).collect()
}

#[laravel::test(app = app)]
async fn each_tool_invocation_reports_against_the_context_it_was_given(_app: Application) {
    let parent = stub_run_context("parent-");
    let sub = stub_run_context("sub-");

    let nested = stub_tool("nested", || async { Ok("nested result".to_string()) });
    let sub_context = sub.clone();
    let delegating = stub_tool("delegating", move || {
        let (nested, sub_context) = (nested.clone(), sub_context.clone());
        async move {
            invoke_tool(&nested, &Map::new(), None, Some(&sub_context)).await.unwrap();
            Ok("delegated result".to_string())
        }
    });
    let sibling = stub_tool("sibling", || async { Ok("sibling result".to_string()) });

    invoke_tool(&delegating, &Map::new(), None, Some(&parent)).await.unwrap();
    invoke_tool(&sibling, &Map::new(), None, Some(&parent)).await.unwrap();

    assert_eq!(
        without_ids(seen(&[(&parent.invocation_id, "parent"), (&sub.invocation_id, "sub")])),
        [
            "parent invoking delegating",
            "sub invoking nested",
            "sub invoked nested:nested result",
            "parent invoked delegating:delegated result",
            "parent invoking sibling",
            "parent invoked sibling:sibling result",
        ]
    );
}

#[laravel::test(app = app)]
async fn the_invoking_and_invoked_events_share_a_tool_invocation_id(_app: Application) {
    let context = stub_run_context("paired-");

    invoke_tool(&stub_tool("paired", || async { Ok("result".to_string()) }), &Map::new(), None, Some(&context)).await.unwrap();

    let ids: Vec<String> =
        seen(&[(&context.invocation_id, "")]).into_iter().map(|entry| entry.rsplit_once(':').unwrap().1.to_string()).collect();
    assert_eq!(ids.len(), 2);
    assert_eq!(ids[0], ids[1]);
}

#[laravel::test(app = app)]
async fn a_listener_that_throws_is_not_reported_as_a_tool_failure(_app: Application) {
    let context = stub_run_context("throwing-");

    let error = invoke_tool(&stub_tool("fine", || async { Ok("result".to_string()) }), &Map::new(), None, Some(&context)).await.unwrap_err();

    assert!(error.to_string().contains("Listener exploded."), "{error}");
    assert!(!matches!(error, Error::ToolExecution(_)));
    assert!(!seen(&[(&context.invocation_id, "")]).iter().any(|entry| entry.starts_with(" failed")));
}

#[laravel::test(app = app)]
async fn a_failing_tool_handler_is_reported_as_a_tool_failure_and_rethrown_wrapped_so_the_loop_can_recognize_it(_app: Application) {
    let context = stub_run_context("inv_1-");
    let Value::Object(arguments) = json!({"a": 1}) else { unreachable!() };

    let error =
        invoke_tool(&stub_tool("exploding", || async { Err(ToolError::new("Handler exploded.")) }), &arguments, None, Some(&context)).await.unwrap_err();

    assert!(matches!(&error, Error::ToolExecution(message) if message == "Handler exploded."), "{error:?}");
    let failures: Vec<String> = seen(&[(&context.invocation_id, "")]).into_iter().filter(|entry| entry.starts_with(" failed")).collect();
    assert_eq!(without_ids(failures), [r#" failed exploding:Handler exploded.:{"a":1}"#]);
}

#[laravel::test(app = app)]
async fn tool_events_carry_the_wall_time_spent_in_the_handler(_app: Application) {
    let context = stub_run_context("slow-");

    let slow = stub_tool("slow", || async {
        std::thread::sleep(std::time::Duration::from_millis(2));
        Ok("result".to_string())
    });
    invoke_tool(&slow, &Map::new(), None, Some(&context)).await.unwrap();

    let time = TIMES.lock().unwrap().iter().find(|(id, _)| *id == context.invocation_id).map(|(_, time)| *time).unwrap();
    assert!(time > 1.0, "{time}");
}

#[laravel::test(app = app)]
async fn a_tool_invocation_without_a_run_context_is_silent(_app: Application) {
    let result = invoke_tool(&stub_tool("unobserved", || async { Ok("result".to_string()) }), &Map::new(), None, None).await.unwrap();

    assert_eq!(result, "result");
}

//! Ported from tests/Feature/SubAgentTest.php.
//!
//! PHP wraps any agent returned from `tools()` in an `AgentTool`; Rust tools are `Arc<dyn Tool>`,
//! so an agent is offered as a tool with `AgentTool::of(agent)`.

mod common;

use std::any::TypeId;

use common::agents::{DelegatingAgent, MiddleManagerAgent, OrchestratorAgent, ResearchAgent};
use laravel::testing::prelude::*;
use laravel_ai_rs::responses::data::ToolCall;
use laravel_ai_rs::{Agent, AgentTool, Promptable, Tool};
use serde_json::{Value, json};

fn app() -> Application {
    common::configure().create()
}

fn call(id: &str, name: &str, task: &str) -> laravel_ai_rs::gateway::fake::FakeResponse {
    let Value::Object(arguments) = json!({"task": task}) else { unreachable!() };
    ToolCall::new(id, name, arguments).into()
}

struct SilentAgent;

impl Agent for SilentAgent {
    fn instructions(&self) -> String {
        "You are a silent agent with very long internal instructions that should never be sent to the parent LLM as a tool description.".into()
    }
}

struct EmptyAgent;

impl Agent for EmptyAgent {
    fn instructions(&self) -> String {
        String::new()
    }
}

#[laravel::test(app = app)]
async fn agent_returned_from_tools_is_invoked_when_called_by_parent_agent(_app: Application) {
    let delegating = DelegatingAgent::fake([call("call_123", "research_agent", "Research Laravel"), "Research delegated.".into()]);
    let research = ResearchAgent::fake(["Research result"]);

    let response = DelegatingAgent.prompt("Delegate research about Laravel").await.unwrap();

    delegating.assert_prompted("Delegate research about Laravel");
    research.assert_prompted(|prompt: &laravel_ai_rs::prompt::AgentPrompt| prompt.prompt == "Research Laravel");
    assert_eq!(response.tool_calls.len(), 1);
    assert_eq!(response.tool_calls[0].name, "research_agent");
    assert_eq!(response.tool_results.len(), 1);
    assert_eq!(response.tool_results[0].result, json!("Research result"));
}

#[laravel::test(app = app)]
async fn research_agent_can_be_faked_independently(_app: Application) {
    ResearchAgent::fake(["Research result"]);

    let response = ResearchAgent.prompt("Research topic").await.unwrap();

    assert_eq!(response.text, "Research result");
}

#[test]
fn agent_tool_uses_name_and_description_from_agent_when_defined() {
    let tool = AgentTool::new(ResearchAgent);

    assert_eq!(tool.name(), "research_agent");
    assert_eq!(tool.description(), "Research a topic in depth and return a summary.");
}

#[test]
fn agent_tool_falls_back_to_class_basename_for_name_when_has_tool_metadata_is_not_implemented() {
    let tool = AgentTool::new(EmptyAgent);
    let name = tool.name();

    assert_eq!(name, "EmptyAgent");
    assert!(tool.description().starts_with(&format!("Delegates a task to the {name} sub-agent")));
}

#[test]
fn agent_tool_falls_back_to_a_generic_description_that_does_not_leak_instructions() {
    let description = AgentTool::new(SilentAgent).description();

    assert!(description.starts_with("Delegates a task to the"));
    assert!(description.contains("sub-agent"));
    assert!(!description.contains("long internal instructions"));
}

#[test]
fn agent_tool_takes_a_required_task_argument() {
    let schema = AgentTool::new(ResearchAgent).schema();

    assert_eq!(schema.len(), 1);
    assert_eq!(schema[0].0, "task");
}

#[test]
fn framework_wraps_an_agent_in_tools_automatically_when_resolving() {
    let tools = DelegatingAgent.tools();
    let tool = AgentTool::new(DelegatingAgent);

    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0].name(), "research_agent");
    assert_eq!(tool.agent().agent_type_id(), TypeId::of::<DelegatingAgent>());
}

#[laravel::test(app = app)]
async fn nested_agent_delegates_through_a_middle_manager_to_a_research_agent(_app: Application) {
    let orchestrator = OrchestratorAgent::fake([call("call_001", "middle_manager", "Deep-dive on Laravel caching"), "Delegated to middle manager.".into()]);
    let manager = MiddleManagerAgent::fake([call("call_002", "research_agent", "Research Laravel caching internals"), "Research delegated.".into()]);
    let research = ResearchAgent::fake(["Deep research result"]);

    let response = OrchestratorAgent.prompt("Do a deep dive on Laravel caching").await.unwrap();

    orchestrator.assert_prompted("Do a deep dive on Laravel caching");
    manager.assert_prompted(|prompt: &laravel_ai_rs::prompt::AgentPrompt| prompt.prompt == "Deep-dive on Laravel caching");
    research.assert_prompted(|prompt: &laravel_ai_rs::prompt::AgentPrompt| prompt.prompt == "Research Laravel caching internals");
    assert_eq!(response.tool_calls.len(), 1);
    assert_eq!(response.tool_calls[0].name, "middle_manager");
    assert_eq!(response.tool_results.len(), 1);
    assert_eq!(response.tool_results[0].result, json!("Research delegated."));
}

#[laravel::test(app = app)]
async fn a_failing_sub_agent_returns_a_failed_tool_result_to_the_parent(_app: Application) {
    DelegatingAgent::fake([call("call_1", "research_agent", "Research Laravel"), "Recovered.".into()]);
    ResearchAgent::fake([laravel_ai_rs::gateway::fake::FakeResponse::fail(|| laravel_ai_rs::Error::Runtime("Sub-agent exploded.".into()))]);

    let response = DelegatingAgent.prompt("Delegate").await.unwrap();

    assert_eq!(response.text, "Recovered.");
    assert!(!response.tool_results[0].successful());
    assert_eq!(response.tool_results[0].error(), Some("The tool call failed: Sub-agent exploded."));
}

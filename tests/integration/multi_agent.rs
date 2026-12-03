//! Ported from tests/Integration/MultiAgentTest.php.
//!
//! PHP points the default provider and its default model at the row's, so the sub-agent, which
//! names neither, runs on them. The Rust application's configuration is fixed when the test
//! starts, so here the sub-agent names the row's provider and model itself; it is otherwise
//! `ResearchAgent`, and the parent `DelegatingAgent`, both matched by name.

use std::sync::Arc;

use crate::common::agents::{DelegatingAgent, ResearchAgent};
use crate::live::{self, AGENT_PROVIDERS};
use laravel::event;
use laravel::testing::prelude::*;
use laravel_ai_rs::agent::ProviderSelection;
use laravel_ai_rs::events::{AgentPrompted, InvokingTool, PromptingAgent, ToolInvoked};
use laravel_ai_rs::{Agent, AgentTool, Promptable, Tool};

/// `ResearchAgent` on the row's provider and model.
struct RowResearchAgent {
    provider: &'static str,
    model: String,
}

impl Agent for RowResearchAgent {
    fn instructions(&self) -> String {
        ResearchAgent.instructions()
    }

    fn name(&self) -> String {
        ResearchAgent.name()
    }

    fn description(&self) -> Option<String> {
        ResearchAgent.description()
    }

    fn provider(&self) -> Option<ProviderSelection> {
        Some(self.provider.into())
    }

    fn model(&self) -> Option<String> {
        Some(self.model.clone())
    }
}

/// `DelegatingAgent`, delegating to `RowResearchAgent`.
struct RowDelegatingAgent {
    provider: &'static str,
    model: String,
}

impl Agent for RowDelegatingAgent {
    fn instructions(&self) -> String {
        DelegatingAgent.instructions()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![AgentTool::of(RowResearchAgent { provider: self.provider, model: self.model.clone() })]
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn a_parent_agent_delegates_to_a_sub_agent_and_the_sub_agent_runs_end_to_end(_app: Application) {
    for case in live::cases(AGENT_PROVIDERS) {
        case.announce();
        let events = event::fake();

        let response = RowDelegatingAgent { provider: case.provider, model: case.model() }
            .prompt(r#"Use the research_agent tool to answer: "What is Laravel?" Forward the user question verbatim as the task."#)
            .provider(case.provider)
            .model(case.model())
            .await
            .unwrap();

        let call = response.tool_calls.iter().find(|call| call.name == "research_agent").expect("no research_agent tool call");
        let task = call.arguments.get("task").and_then(|task| task.as_str()).expect("no task").to_string();
        assert!(!task.is_empty());

        let is_research = |tool: &Arc<dyn Tool>| tool.sub_agent().is_some_and(|agent| agent.name() == "research_agent");
        events.assert_dispatched_where::<InvokingTool>(|event| is_research(&event.tool) && event.arguments.get("task").and_then(|t| t.as_str()) == Some(&task));

        let prompted = events.dispatched::<AgentPrompted>();
        let research = prompted.iter().find(|event| event.prompt.agent.name() == "research_agent").expect("the sub-agent was never prompted");
        assert_eq!(research.prompt.prompt, task);
        assert!(!research.text.is_empty());
        events.assert_dispatched_where::<PromptingAgent>(|event| event.prompt.agent.name() == "research_agent");

        let result = response.tool_results.iter().find(|result| result.name == "research_agent").expect("no research_agent tool result");
        assert_eq!(live::text(&result.result), research.text);
        events.assert_dispatched_where::<ToolInvoked>(|event| is_research(&event.tool) && live::text(&event.result) == research.text);
    }
}

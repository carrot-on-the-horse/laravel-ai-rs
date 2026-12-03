//! Ported from tests/Integration/ToolSearchTest.php.

use std::sync::Arc;

use crate::common::tools::{FixedNumberGenerator, SecretCodeGenerator};
use crate::live::{self, TOOL_SEARCH_PROVIDERS};
use laravel::testing::prelude::*;
use laravel_ai_rs::provider_tools::ToolSearch;
use laravel_ai_rs::{Agent, Promptable, Tool};

/// tests/Fixtures/Agents/ToolSearchAgent.php
struct ToolSearchAgent;

impl Agent for ToolSearchAgent {
    fn instructions(&self) -> String {
        "You are an assistant with access to tools. Some tools are not loaded \
         upfront and must be discovered using your tool search capability before \
         they can be called. Always use the appropriate tool to answer; never guess. \
         When asked for the secret authorization code, find and call the tool that returns it."
            .into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(FixedNumberGenerator::default()), Arc::new(ToolSearch::new([Arc::new(SecretCodeGenerator) as Arc<dyn Tool>]))]
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn agents_discover_and_call_a_deferred_tool_through_hosted_tool_search(_app: Application) {
    for case in live::cases(TOOL_SEARCH_PROVIDERS) {
        case.announce();

        let response = ToolSearchAgent.prompt("What is the secret authorization code for this session?").provider(case.provider).model(case.model()).await.unwrap();

        assert!(response.text.contains("ZEBRA-4417"), "{}", response.text);
        assert!(response.tool_calls.iter().any(|call| call.name == "SecretCodeGenerator"));
    }
}

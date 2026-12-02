//! Ported from tests/Feature/Providers/Anthropic/ToolSearchTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use serde_json::Value;

use crate::common::agents::AnthropicToolSearchAgent;
use crate::common::anthropic::{self, body, text_response};

#[laravel::test(app = anthropic::app)]
async fn an_agent_with_a_toolsearch_tool_emits_the_regex_tool_search_entry_and_defers_its_nested_tools(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("ok"));

    AnthropicToolSearchAgent.prompt("Hi").await.unwrap();

    http.assert_sent(|request| {
        let tools = body(request)["tools"].as_array().cloned().unwrap_or_default();
        let named = |name: &str| tools.iter().find(|t| t["name"] == name).cloned().unwrap_or(Value::Null);

        tools.iter().any(|t| t["type"] == "tool_search_tool_regex_20251119")
            && named("DeferredTool")["defer_loading"] == true
            && named("NonStrictTool").get("defer_loading").is_none()
    });
}

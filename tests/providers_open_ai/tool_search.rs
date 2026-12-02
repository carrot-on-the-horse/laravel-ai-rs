//! Ported from tests/Feature/Providers/OpenAi/ToolSearchTest.php.

use std::sync::Arc;

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::provider_tools::ToolSearch;
use laravel_ai_rs::{Agent, Error, Promptable, Tool};
use serde_json::Value;

use crate::common::agents::OpenAiToolSearchAgent;
use crate::common::openai::{self, body, fake_response};

#[laravel::test(app = openai::app)]
async fn an_agent_with_a_toolsearch_tool_emits_a_tool_search_entry_and_defers_its_nested_tools(_app: Application) {
    let http = client::fake().with("*", fake_response("ok"));

    OpenAiToolSearchAgent.prompt("Hi").await.unwrap();

    http.assert_sent(|request| {
        let tools = body(request)["tools"].as_array().cloned().unwrap_or_default();
        let named = |name: &str| tools.iter().find(|t| t["name"] == name).cloned().unwrap_or(Value::Null);

        tools.iter().any(|t| t["type"] == "tool_search")
            && named("DeferredTool")["defer_loading"] == true
            && named("NonStrictTool").get("defer_loading").is_none()
    });
}

fn stateless_app() -> Application {
    openai::app_with(|settings| {
        settings.insert("store".into(), false.into());
    })
}

#[laravel::test(app = stateless_app)]
async fn rejects_a_toolsearch_tool_when_response_storage_is_disabled(_app: Application) {
    let http = client::fake().with("*", fake_response("ok"));

    let error = OpenAiToolSearchAgent.prompt("Find the secret").provider("openai").await.unwrap_err();

    assert!(matches!(&error, Error::Logic(message) if message.contains("store=false")), "{error:?}");
    http.assert_sent_count(0);
}

struct EmptyToolSearchAgent;

impl Agent for EmptyToolSearchAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(ToolSearch::default())]
    }
}

#[laravel::test(app = openai::app)]
async fn an_agent_whose_only_tool_is_an_empty_toolsearch_omits_the_tool_fields(_app: Application) {
    let http = client::fake().with("*", fake_response("ok"));

    EmptyToolSearchAgent.prompt("Hi").provider("openai").model("gpt-5.4").await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body.get("tools").is_none() && body.get("tool_choice").is_none() && body.is_object()
    });
}

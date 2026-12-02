//! Ported from tests/Feature/Providers/Anthropic/PromptCacheTest.php.
//!
//! PHP declares `#[CacheInstructions]` and `#[CacheToolDefinitions]` on anonymous subclasses of
//! `PromptCacheAgent`; here they are fields of the fixture.

use std::sync::Arc;

use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::agent::CacheControl;
use laravel_ai_rs::json_schema::{JsonSchema, Type};
use laravel_ai_rs::provider_tools::ToolSearch;
use laravel_ai_rs::{Agent, Error, Promptable, Tool};
use serde_json::{Map, Value, json};

use crate::common::anthropic::{
    self, body, collect_stream_events, content_block_delta, content_block_start, content_block_stop, message_delta, message_start,
    sse_response, synthetic_structured_response, text_response,
};
use crate::common::tools::{DeferredTool, FixedNumberGenerator, NonStrictTool};

/// `Tests\Fixtures\Agents\PromptCacheAgent`, with its cache attributes as fields.
#[derive(Default)]
struct PromptCacheAgent {
    without_tools: bool,
    options: Map<String, Value>,
    cache_instructions: Option<CacheControl>,
    cache_tools: Option<CacheControl>,
}

fn cache(ttl: Option<&str>) -> Option<CacheControl> {
    Some(CacheControl { ttl: ttl.map(str::to_string) })
}

impl PromptCacheAgent {
    fn instructions_cached(mut self, ttl: Option<&str>) -> Self {
        self.cache_instructions = cache(ttl);
        self
    }

    fn tools_cached(mut self, ttl: Option<&str>) -> Self {
        self.cache_tools = cache(ttl);
        self
    }

    fn options(mut self, options: Value) -> Self {
        self.options = options.as_object().cloned().unwrap_or_default();
        self
    }
}

impl Agent for PromptCacheAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that generates numbers.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        if self.without_tools { vec![] } else { vec![Arc::new(FixedNumberGenerator::default())] }
    }

    fn provider_options(&self, _provider: &str) -> Option<Map<String, Value>> {
        Some(self.options.clone())
    }

    fn cache_instructions(&self) -> Option<CacheControl> {
        self.cache_instructions.clone()
    }

    fn cache_tool_definitions(&self) -> Option<CacheControl> {
        self.cache_tools.clone()
    }
}

/// `Tests\Fixtures\Agents\PromptCacheStructuredAgent`.
struct PromptCacheStructuredAgent;

impl Agent for PromptCacheStructuredAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that uses structured output.".into()
    }

    fn schema(&self) -> Option<Vec<(String, Type)>> {
        Some(vec![("symbol".into(), JsonSchema::string().required())])
    }

    fn cache_tool_definitions(&self) -> Option<CacheControl> {
        cache(None)
    }
}

/// `AnthropicToolSearchAgent` with `#[CacheToolDefinitions]`.
struct CachedToolSearchAgent;

impl Agent for CachedToolSearchAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(NonStrictTool), Arc::new(ToolSearch::new([Arc::new(DeferredTool) as Arc<dyn Tool>]))]
    }

    fn model(&self) -> Option<String> {
        Some("claude-opus-4-8".into())
    }

    fn cache_tool_definitions(&self) -> Option<CacheControl> {
        cache(None)
    }
}

fn last_tool(body: &Value) -> Value {
    body["tools"].as_array().and_then(|tools| tools.last().cloned()).unwrap_or_default()
}

fn fake() -> client::HttpFake {
    client::fake().with("api.anthropic.com/*", text_response("Hello"))
}

async fn prompt(agent: impl Agent) -> Result<(), Error> {
    agent.prompt("Hi").provider("anthropic").await.map(|_| ())
}

fn sent_body(http: &client::HttpFake) -> Value {
    let sent: Vec<Request> = http.sent();
    body(&sent[0])
}

#[laravel::test(app = anthropic::app)]
async fn cache_instructions_attribute_converts_instructions_to_a_cached_block(_app: Application) {
    let http = fake();

    prompt(PromptCacheAgent { without_tools: true, ..Default::default() }.instructions_cached(None)).await.unwrap();

    assert_eq!(
        sent_body(&http)["system"],
        json!([{"type": "text", "text": "You are a helpful assistant that generates numbers.", "cache_control": {"type": "ephemeral"}}])
    );
}

#[laravel::test(app = anthropic::app)]
async fn cache_tool_definitions_attribute_stamps_the_last_tool(_app: Application) {
    let http = fake();

    prompt(PromptCacheAgent::default().tools_cached(None)).await.unwrap();

    let body = sent_body(&http);
    assert_eq!(body["system"], "You are a helpful assistant that generates numbers.");
    assert_eq!(last_tool(&body)["cache_control"], json!({"type": "ephemeral"}));
}

#[laravel::test(app = anthropic::app)]
async fn both_targets_may_be_cached_together(_app: Application) {
    let http = fake();

    prompt(PromptCacheAgent::default().instructions_cached(None).tools_cached(None)).await.unwrap();

    let body = sent_body(&http);
    assert!(body["system"][0].get("cache_control").is_some());
    assert_eq!(last_tool(&body)["cache_control"], json!({"type": "ephemeral"}));
}

#[laravel::test]
async fn the_synthetic_structured_output_tool_receives_the_breakpoint() {
    let app = anthropic::app_with(|settings| {
        settings.insert("use_native_structured_output".into(), false.into());
    });
    app.scope(async || {
        let http = client::fake().with("api.anthropic.com/*", synthetic_structured_response(json!({"symbol": "Fe"})));

        PromptCacheStructuredAgent.prompt("Iron").provider("anthropic").await.unwrap();

        let tool = last_tool(&sent_body(&http));
        assert_eq!(tool["name"], "output_structured_data");
        assert_eq!(tool["cache_control"], json!({"type": "ephemeral"}));
    })
    .await;
}

#[laravel::test(app = anthropic::app)]
async fn an_agent_without_cache_attributes_leaves_the_payload_untouched(_app: Application) {
    let http = fake();

    prompt(PromptCacheAgent::default()).await.unwrap();

    let body = sent_body(&http);
    assert!(body["system"].is_string());
    assert!(last_tool(&body).get("cache_control").is_none());
}

#[laravel::test(app = anthropic::app)]
async fn provider_options_still_merge_alongside_cache_attributes(_app: Application) {
    let http = fake();

    let agent = PromptCacheAgent::default().options(json!({"thinking": {"type": "enabled", "budget_tokens": 10000}})).instructions_cached(None);
    prompt(agent).await.unwrap();

    let body = sent_body(&http);
    assert_eq!(body["thinking"]["budget_tokens"], 10000);
    assert!(body["system"][0].get("cache_control").is_some());
}

#[laravel::test(app = anthropic::app)]
async fn a_target_may_request_the_extended_ttl(_app: Application) {
    let http = fake();

    prompt(PromptCacheAgent::default().instructions_cached(Some("5m")).tools_cached(Some("1h"))).await.unwrap();

    let body = sent_body(&http);
    assert_eq!(body["system"][0]["cache_control"], json!({"type": "ephemeral", "ttl": "5m"}));
    assert_eq!(last_tool(&body)["cache_control"], json!({"type": "ephemeral", "ttl": "1h"}));
}

#[laravel::test(app = anthropic::app)]
async fn an_omitted_ttl_uses_the_provider_default(_app: Application) {
    let http = fake();

    prompt(PromptCacheAgent::default().instructions_cached(None)).await.unwrap();

    assert_eq!(sent_body(&http)["system"][0]["cache_control"], json!({"type": "ephemeral"}));
}

#[laravel::test(app = anthropic::app)]
async fn a_longer_instructions_ttl_requires_the_tools_cache_to_use_the_same_ttl(_app: Application) {
    let _http = fake();

    let error = prompt(PromptCacheAgent::default().instructions_cached(Some("1h")).tools_cached(Some("5m"))).await.unwrap_err();

    assert!(matches!(error, Error::InvalidArgument(_)), "{error:?}");
}

#[laravel::test(app = anthropic::app)]
async fn a_longer_automatic_cache_ttl_requires_explicit_breakpoints_to_use_the_same_ttl(_app: Application) {
    let _http = fake();

    let agent = PromptCacheAgent::default().options(json!({"cache_control": {"type": "ephemeral", "ttl": "1h"}})).instructions_cached(None);
    let error = prompt(agent).await.unwrap_err();

    assert!(matches!(error, Error::InvalidArgument(_)), "{error:?}");
}

#[laravel::test(app = anthropic::app)]
async fn breakpoints_survive_provider_options_that_override_the_same_keys(_app: Application) {
    let http = fake();

    let agent = PromptCacheAgent::default()
        .options(json!({
            "system": "Overridden instructions.",
            "tools": [{"name": "custom", "description": "", "input_schema": {"type": "object"}}],
        }))
        .instructions_cached(None)
        .tools_cached(None);
    prompt(agent).await.unwrap();

    let body = sent_body(&http);
    assert_eq!(body["system"], json!([{"type": "text", "text": "Overridden instructions.", "cache_control": {"type": "ephemeral"}}]));
    assert_eq!(last_tool(&body)["name"], "custom");
    assert_eq!(last_tool(&body)["cache_control"], json!({"type": "ephemeral"}));
}

#[laravel::test(app = anthropic::app)]
async fn the_tools_breakpoint_skips_deferred_tools(_app: Application) {
    let http = fake();

    prompt(CachedToolSearchAgent).await.unwrap();

    let body = sent_body(&http);
    let tool = |name: &str| body["tools"].as_array().unwrap().iter().find(|t| t["name"] == name).cloned().unwrap();
    assert_eq!(tool("tool_search_tool_regex")["cache_control"], json!({"type": "ephemeral"}));
    assert!(tool("NonStrictTool").get("cache_control").is_none());
    assert!(tool("DeferredTool").get("cache_control").is_none());
}

#[laravel::test(app = anthropic::app)]
async fn the_tools_target_is_a_no_op_when_the_request_carries_no_tools(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    // The native structured output default sends no tools; the response is not valid JSON for the
    // schema, which doesn't matter here.
    let _ = PromptCacheStructuredAgent.prompt("Iron").provider("anthropic").await;

    assert!(sent_body(&http).get("tools").is_none());
}

#[laravel::test(app = anthropic::app)]
async fn the_streaming_path_stamps_the_same_breakpoints(_app: Application) {
    let http = client::fake().with(
        "api.anthropic.com/*",
        sse_response(&[
            message_start(),
            content_block_start(0, json!({"type": "text", "text": ""})),
            content_block_delta(0, json!({"type": "text_delta", "text": "Hi"})),
            content_block_stop(0),
            message_delta("end_turn", 5, None),
        ]),
    );

    collect_stream_events(PromptCacheAgent::default().instructions_cached(None).tools_cached(None)).await.unwrap();

    let body = sent_body(&http);
    assert!(body["system"][0].get("cache_control").is_some());
    assert_eq!(last_tool(&body)["cache_control"], json!({"type": "ephemeral"}));
}

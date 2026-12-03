//! Ported from tests/Feature/Providers/Bedrock/PromptCacheTest.php.
//!
//! PHP declares `#[CacheInstructions]` and `#[CacheToolDefinitions]` on anonymous subclasses of
//! `PromptCacheAgent`; here they are fields of the fixture. The PHP "no tool config" case
//! (`withTools: false`) passes no tools to the loop, as here.

use std::sync::Arc;

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::agent::CacheControl;
use laravel_ai_rs::gateway::TextGenerationOptions;
use laravel_ai_rs::gateway::text_loop::LoopInput;
use laravel_ai_rs::{Agent, Error, Tool};
use serde_json::{Map, Value, json};

use crate::common::tools::FixedNumberGenerator;
use crate::helpers::{self, MODEL, body, generate, input, text_result};

/// `Tests\Fixtures\Agents\PromptCacheAgent`, with its cache attributes as fields.
#[derive(Default)]
struct PromptCacheAgent {
    options: Map<String, Value>,
    cache_instructions: Option<CacheControl>,
    cache_tools: Option<CacheControl>,
}

fn cache(ttl: Option<&str>) -> Option<CacheControl> {
    Some(CacheControl { ttl: ttl.map(str::to_string) })
}

impl Agent for PromptCacheAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that generates numbers.".into()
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

/// `capturedConverseParameters()`: run one step and return the Converse parameters sent.
async fn captured(agent: PromptCacheAgent, tools: Vec<Arc<dyn Tool>>) -> Result<Value, Error> {
    let http = client::fake().with("*", text_result("Hello", 10, 5));

    generate(LoopInput {
        instructions: Some("You are a helpful assistant.".into()),
        tools,
        options: Some(TextGenerationOptions::for_agent(Arc::new(agent))),
        ..input(MODEL)
    })
    .await?;

    Ok(body(&http.sent()[0]))
}

fn fixed() -> Vec<Arc<dyn Tool>> {
    vec![Arc::new(FixedNumberGenerator::default())]
}

#[laravel::test(app = helpers::app)]
async fn cache_instructions_attribute_appends_a_cache_point(_app: Application) {
    let parameters = captured(PromptCacheAgent { cache_instructions: cache(None), ..Default::default() }, vec![]).await.unwrap();

    assert_eq!(parameters["system"], json!([{"text": "You are a helpful assistant."}, {"cachePoint": {"type": "default"}}]));
}

#[laravel::test(app = helpers::app)]
async fn cache_tool_definitions_attribute_appends_a_cache_point_to_the_tool_config(_app: Application) {
    let parameters = captured(PromptCacheAgent { cache_tools: cache(None), ..Default::default() }, fixed()).await.unwrap();

    assert_eq!(parameters["system"], json!([{"text": "You are a helpful assistant."}]));
    assert_eq!(parameters["toolConfig"]["tools"].as_array().unwrap().last().unwrap(), &json!({"cachePoint": {"type": "default"}}));
}

#[laravel::test(app = helpers::app)]
async fn an_agent_without_cache_attributes_adds_no_cache_points(_app: Application) {
    let parameters = captured(PromptCacheAgent::default(), fixed()).await.unwrap();

    assert_eq!(parameters["system"], json!([{"text": "You are a helpful assistant."}]));
    assert!(parameters["toolConfig"]["tools"].as_array().unwrap().iter().all(|tool| tool.get("toolSpec").is_some()));
}

#[laravel::test(app = helpers::app)]
async fn a_requested_ttl_is_added_to_the_bedrock_cache_point(_app: Application) {
    let parameters = captured(PromptCacheAgent { cache_instructions: cache(Some("1h")), ..Default::default() }, vec![]).await.unwrap();

    assert_eq!(parameters["system"], json!([{"text": "You are a helpful assistant."}, {"cachePoint": {"type": "default", "ttl": "1h"}}]));
}

#[laravel::test(app = helpers::app)]
async fn a_longer_instructions_ttl_requires_the_tools_cache_to_use_the_same_ttl(_app: Application) {
    let error = captured(PromptCacheAgent { cache_instructions: cache(Some("1h")), cache_tools: cache(Some("5m")), ..Default::default() }, fixed())
        .await
        .unwrap_err();

    assert!(matches!(error, Error::InvalidArgument(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn cache_points_survive_provider_options_that_override_the_same_keys(_app: Application) {
    let agent = PromptCacheAgent {
        options: json!({"system": [{"text": "Overridden instructions."}]}).as_object().cloned().unwrap(),
        cache_instructions: cache(None),
        ..Default::default()
    };

    let parameters = captured(agent, vec![]).await.unwrap();

    assert_eq!(parameters["system"], json!([{"text": "Overridden instructions."}, {"cachePoint": {"type": "default"}}]));
}

#[laravel::test(app = helpers::app)]
async fn the_tools_target_is_a_no_op_when_the_request_carries_no_tool_config(_app: Application) {
    let parameters = captured(PromptCacheAgent { cache_tools: cache(None), ..Default::default() }, vec![]).await.unwrap();

    assert!(parameters.get("toolConfig").is_none());
}

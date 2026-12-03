//! Ported from tests/Feature/Providers/OpenRouter/PromptCacheTest.php.
//!
//! PHP declares `#[CacheInstructions]` on anonymous subclasses of `PromptCacheAgent`; here it is
//! a field of the fixture.

use laravel::http::client::{self, HttpFake};
use laravel::testing::prelude::*;
use laravel_ai_rs::agent::CacheControl;
use laravel_ai_rs::{Agent, Promptable};
use serde_json::{Map, Value, json};

use crate::helpers::{self, fake_response};

/// `Tests\Fixtures\Agents\PromptCacheAgent` without tools, with its cache attribute as a field.
#[derive(Default)]
struct PromptCacheAgent {
    options: Map<String, Value>,
    cache_instructions: Option<CacheControl>,
}

impl PromptCacheAgent {
    fn cached(ttl: Option<&str>) -> Self {
        Self { cache_instructions: Some(CacheControl { ttl: ttl.map(str::to_string) }), ..Self::default() }
    }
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
}

async fn prompt(agent: PromptCacheAgent) -> HttpFake {
    let http = client::fake().with("*", fake_response("Hello"));
    agent.prompt("Hi").provider("openrouter").await.unwrap();
    http
}

fn first_message(http: &HttpFake) -> Value {
    http.sent()[0].data()["messages"][0].clone()
}

#[laravel::test(app = helpers::app)]
async fn cache_instructions_attribute_converts_the_system_message_to_a_cached_block(_app: Application) {
    let http = prompt(PromptCacheAgent::cached(None)).await;

    assert_eq!(
        first_message(&http),
        json!({
            "role": "system",
            "content": [{"type": "text", "text": "You are a helpful assistant that generates numbers.", "cache_control": {"type": "ephemeral"}}],
        })
    );
}

#[laravel::test(app = helpers::app)]
async fn a_requested_ttl_is_added_to_the_cache_control(_app: Application) {
    let http = prompt(PromptCacheAgent::cached(Some("1h"))).await;

    assert_eq!(first_message(&http)["content"][0]["cache_control"], json!({"type": "ephemeral", "ttl": "1h"}));
}

#[laravel::test(app = helpers::app)]
async fn an_agent_without_the_attribute_keeps_the_plain_system_message(_app: Application) {
    let http = prompt(PromptCacheAgent::default()).await;

    assert_eq!(first_message(&http), json!({"role": "system", "content": "You are a helpful assistant that generates numbers."}));
}

#[laravel::test(app = helpers::app)]
async fn the_breakpoint_survives_provider_options_that_override_the_messages(_app: Application) {
    let mut agent = PromptCacheAgent::cached(None);
    agent.options = json!({"messages": [
        {"role": "system", "content": [{"type": "text", "text": "Static."}, {"type": "text", "text": "Overridden."}]},
        {"role": "user", "content": "Hi"},
    ]})
    .as_object()
    .cloned()
    .unwrap();
    let http = prompt(agent).await;

    let system = &first_message(&http)["content"];
    assert!(system[0].get("cache_control").is_none());
    assert_eq!(system[1]["cache_control"], json!({"type": "ephemeral"}));
}

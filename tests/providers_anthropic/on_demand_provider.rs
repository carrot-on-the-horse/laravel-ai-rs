//! Ported from tests/Feature/Providers/Anthropic/OnDemandProviderTest.php.
//!
//! PHP's `Ai::build()` is `AiManager::build()`, and a built provider is passed by reference
//! where PHP passes the object. A job reaches the worker through the queue fake, which stores and
//! decodes it as a worker would; forgetting the manager instance is `AiManager::flush_state()`,
//! which forgets the on-demand providers built in this process. PHP's `serialize()` of a provider
//! is serde JSON.

use std::sync::Arc;

use base64::Engine;
use laravel::config::app::App;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::agent::ProviderSelection;
use laravel_ai_rs::manager::AiManager;
use laravel_ai_rs::providers::Provider;
use laravel_ai_rs::queued::InvokeAgent;
use laravel_ai_rs::{Agent, Error, Promptable};
use serde_json::{Map, Value, json};

use crate::common::agents::AssistantAgent;
use crate::common::anthropic::text_response;

/// The app with a random encryption key (the file's `beforeEach`).
fn app() -> Application {
    crate::common::configure()
        .with_config(|config, _| {
            let key: [u8; 32] = std::array::from_fn(|_| rand::random());
            config.section_mut::<App>().key = Some(format!("base64:{}", base64::engine::general_purpose::STANDARD.encode(key)));
        })
        .create()
}

fn configured_app() -> Application {
    crate::common::configure()
        .with_config(|config, _| {
            let key: [u8; 32] = std::array::from_fn(|_| rand::random());
            config.section_mut::<App>().key = Some(format!("base64:{}", base64::engine::general_purpose::STANDARD.encode(key)));
            let providers = &mut config.section_mut::<laravel_ai_rs::config::AiConfig>().providers;
            providers.insert("anthropic".into(), object(json!({"name": "anthropic", "driver": "anthropic", "key": "configured-key"})));
        })
        .create()
}

fn object(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap_or_default()
}

fn build(config: Value) -> Arc<Provider> {
    AiManager::current().build(object(config)).unwrap()
}

/// `OnDemandProviderAgent`: builds its provider in its `provider()` method.
#[derive(serde::Serialize, serde::Deserialize)]
struct OnDemandProviderAgent {
    key: String,
}

impl Agent for OnDemandProviderAgent {
    fn instructions(&self) -> String {
        AssistantAgent.instructions()
    }

    fn provider(&self) -> Option<ProviderSelection> {
        Some((&build(json!({"driver": "anthropic", "key": self.key}))).into())
    }
}

/// The job a queued prompt pushed, as the worker receives it, after the process that queued it
/// forgot its providers.
async fn on_the_worker(queued: impl std::future::IntoFuture<Output = Result<(), Error>>) -> InvokeAgent {
    let queue = laravel::queue::fake();
    queued.await.unwrap();
    AiManager::current().flush_state();
    queue.pushed::<InvokeAgent>()[0].job().clone()
}

#[laravel::test(app = app)]
async fn prompts_use_an_on_demand_provider_passed_on_its_own(_app: Application) {
    let http = client::fake().with("tenant.example.com/*", text_response("Hello"));

    let provider = build(json!({"driver": "anthropic", "key": "tenant-key", "url": "https://tenant.example.com/v1"}));
    AssistantAgent.prompt("Hi").provider(&provider).model("claude-opus-5-5").await.unwrap();

    http.assert_sent(|request| {
        request.url() == "https://tenant.example.com/v1/messages"
            && request.header("x-api-key") == Some("tenant-key")
            && request.json::<Value>().unwrap_or_default()["model"] == "claude-opus-5-5"
    });
}

#[laravel::test(app = app)]
async fn prompts_fail_over_between_on_demand_providers(_app: Application) {
    let http = client::fake()
        .with("primary.example.com/*", client::response().status(429).json(json!([])))
        .with("backup.example.com/*", text_response("Hello"));

    let primary = build(json!({"driver": "anthropic", "key": "primary-key", "url": "https://primary.example.com/v1"}));
    let backup = build(json!({"driver": "anthropic", "key": "backup-key", "url": "https://backup.example.com/v1"}));
    AssistantAgent.prompt("Hi").provider([&primary, &backup]).await.unwrap();

    http.assert_sent(|request| request.url() == "https://primary.example.com/v1/messages" && request.header("x-api-key") == Some("primary-key"));
    http.assert_sent(|request| request.url() == "https://backup.example.com/v1/messages" && request.header("x-api-key") == Some("backup-key"));
}

#[laravel::test(app = app)]
async fn an_agent_provider_method_rebuilds_its_on_demand_provider_on_the_queue_worker(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", text_response("Hello"));

    let job = on_the_worker(OnDemandProviderAgent { key: "tenant-key".into() }.queue("Hi")).await;

    job.handle().await.unwrap();

    http.assert_sent(|request| request.header("x-api-key") == Some("tenant-key"));
}

#[laravel::test(app = app)]
async fn a_queued_prompt_fails_clearly_when_its_on_demand_provider_was_built_at_the_call_site(_app: Application) {
    let provider = build(json!({"driver": "anthropic", "key": "tenant-key"}));
    let job = on_the_worker(AssistantAgent.queue("Hi").provider(&provider)).await;

    let error = job.handle().await.unwrap_err();

    assert!(error.to_string().contains("was not built in this process"), "{error:?}");
}

#[laravel::test(app = app)]
async fn a_queued_prompt_rebuilds_an_on_demand_provider_built_at_the_call_site(_app: Application) {
    let http = client::fake().with("tenant.example.com/*", text_response("Hello"));

    let provider = build(json!({"driver": "anthropic", "key": "tenant-key", "url": "https://tenant.example.com/v1"}));
    let job = on_the_worker(AssistantAgent.queue("Hi").provider([&provider])).await;

    job.handle().await.unwrap();

    http.assert_sent(|request| request.url() == "https://tenant.example.com/v1/messages" && request.header("x-api-key") == Some("tenant-key"));
}

#[laravel::test(app = app)]
async fn a_serialized_on_demand_provider_keeps_its_key_out_of_the_payload(_app: Application) {
    let provider = build(json!({"driver": "anthropic", "key": "tenant-key"}));

    assert!(!serde_json::to_string(&*provider).unwrap().contains("tenant-key"));
}

#[laravel::test(app = configured_app)]
async fn a_serialized_configured_provider_travels_by_name(_app: Application) {
    let payload = serde_json::to_string(&*AiManager::current().text_provider("anthropic").unwrap()).unwrap();

    let provider: Provider = serde_json::from_str(&payload).unwrap();

    assert!(!payload.contains("configured-key"));
    assert_eq!(provider.name(), "anthropic");
    assert_eq!(Value::Object(provider.provider_credentials()), json!({"key": "configured-key"}));
}

//! Port of tests/Feature/AiManagerTest.php.
//!
//! The manager hands out a new `Arc<Provider>` on every call, so "flushing state forgets
//! on-demand providers but keeps configured providers" compares the configured provider by its
//! settings rather than by identity. A Rust application resolves its manager per application, so
//! "driver extensions survive between queue jobs" resolves the extended provider twice.
//!
//! Skipped:
//! - "on-demand providers are flushed while the queue worker loops": the Rust queue worker has no
//!   `Looping` event to hook; call `AiManager::flush_state` where a job ends.
//! - "on-demand providers are flushed when an octane operation terminates": there is no Octane.

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use laravel::testing::prelude::*;
use laravel_ai_rs::Error;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::gateway::TextGateway;
use laravel_ai_rs::gateway::fake::FakeTextGateway;
use laravel_ai_rs::manager::AiManager;
use serde_json::{Map, Value, json};

fn app() -> Application {
    common::create()
}

fn config(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap()
}

fn invalid(error: Error) -> String {
    match error {
        Error::InvalidArgument(message) => message,
        other => panic!("expected an invalid argument error, got {other:?}"),
    }
}

#[laravel::test(app = app)]
async fn can_get_an_openai_provider_instance(_app: Application) {
    assert_eq!(AiManager::current().text_provider("openai").unwrap().driver(), "openai");
}

#[laravel::test(app = app)]
async fn provider_type_is_ensured(_app: Application) {
    let error = AiManager::current().audio_provider("anthropic").unwrap_err();

    assert!(matches!(error, Error::Logic(_)), "{error:?}");
}

fn cloudflare_app() -> Application {
    common::configure()
        .with_config(|config, _| {
            let cloudflare = config.section_mut::<AiConfig>().provider_mut("cloudflare");
            cloudflare.insert("driver".into(), "openai-compatible".into());
            cloudflare.insert("url".into(), "https://example.com/v1".into());
        })
        .create()
}

#[laravel::test(app = cloudflare_app)]
async fn a_configured_provider_casts_to_its_driver(_app: Application) {
    assert_eq!(AiManager::current().text_provider("cloudflare").unwrap().to_string(), "openai-compatible");
}

#[laravel::test(app = app)]
async fn an_on_demand_provider_cannot_replace_a_configured_provider(_app: Application) {
    let error = AiManager::current().build(config(json!({"name": "anthropic", "driver": "anthropic", "key": "tenant-key"}))).unwrap_err();

    assert_eq!(invalid(error), "The provider name [anthropic] is already taken.");
}

fn no_providers_app() -> Application {
    common::configure().with_config(|config, _| config.section_mut::<AiConfig>().providers.clear()).create()
}

#[laravel::test(app = no_providers_app)]
async fn an_on_demand_provider_cannot_take_a_built_in_provider_name(_app: Application) {
    let error = AiManager::current().build(config(json!({"name": "openai", "driver": "anthropic", "key": "tenant-key"}))).unwrap_err();

    assert_eq!(invalid(error), "The provider name [openai] is already taken.");
}

#[laravel::test(app = app)]
async fn rebuilding_a_named_on_demand_provider_uses_the_new_configuration(_app: Application) {
    let manager = AiManager::current();
    manager.build(config(json!({"name": "tenant", "driver": "anthropic", "key": "old-key"}))).unwrap();

    let rebuilt = manager.build(config(json!({"name": "tenant", "driver": "anthropic", "key": "new-key"}))).unwrap();

    assert_eq!(Value::Object(rebuilt.provider_credentials()), json!({"key": "new-key"}));
}

#[laravel::test(app = app)]
async fn an_on_demand_provider_keeps_its_internal_flag_out_of_its_additional_configuration(_app: Application) {
    let provider = AiManager::current()
        .build(config(json!({"driver": "anthropic", "key": "tenant-key", "url": "https://tenant.example.com/v1"})))
        .unwrap();

    assert_eq!(Value::Object(provider.additional_configuration()), json!({"url": "https://tenant.example.com/v1"}));
}

#[laravel::test(app = app)]
async fn flushing_state_forgets_on_demand_providers_but_keeps_configured_providers(_app: Application) {
    let manager = AiManager::current();
    let configured = manager.text_provider("anthropic").unwrap();
    let on_demand = manager.build(config(json!({"driver": "anthropic", "key": "tenant-key"}))).unwrap();

    manager.flush_state();

    assert_eq!(manager.text_provider("anthropic").unwrap().config(), configured.config());
    let error = manager.text_provider(on_demand.name()).unwrap_err();
    assert!(invalid(error).contains("was not built in this process"));
}

fn custom_driver_app() -> Application {
    common::configure()
        .with_config(|config, _| {
            config.section_mut::<AiConfig>().provider_mut("custom").insert("driver".into(), "custom".into());
        })
        .create()
}

#[laravel::test(app = custom_driver_app)]
async fn driver_extensions_survive_between_queue_jobs(_app: Application) {
    static BUILT: AtomicUsize = AtomicUsize::new(0);
    AiManager::current().extend("custom", |_| {
        BUILT.fetch_add(1, Ordering::SeqCst);
        Arc::new(FakeTextGateway::new(Default::default())) as Arc<dyn TextGateway>
    });

    let run_job = || AiManager::current().text_provider("custom").unwrap();

    assert_eq!(run_job().driver(), "custom");
    assert_eq!(run_job().driver(), "custom");
    assert_eq!(BUILT.load(Ordering::SeqCst), 2);
}

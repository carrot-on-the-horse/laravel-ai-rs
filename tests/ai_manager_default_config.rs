//! Ported from tests/Feature/AiManagerDefaultConfigTest.php.
//!
//! Skipped: "array default via Ai facade throws helpful error" and "array default via agent
//! prompt throws helpful error". `AiConfig::default` is a `String`, so an array default can't be
//! configured and there is no error to give.
//!
//! PHP's `Provider::formatProviderAndModelList()` is the failover `ProviderSelection` a list of
//! provider and model pairs converts to.

mod common;

use laravel::testing::prelude::*;
use laravel_ai_rs::Lab;
use laravel_ai_rs::agent::ProviderSelection;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::manager::AiManager;

fn app() -> Application {
    common::configure().with_config(|config, _| config.section_mut::<AiConfig>().default = "openai".into()).create()
}

#[laravel::test(app = app)]
async fn string_default_works(_app: Application) {
    assert_eq!(AiManager::current().config().default, "openai");
}

#[test]
fn failover_provider_list_still_works() {
    let selection = ProviderSelection::from([(Lab::Anthropic, "claude-3-5-sonnet"), (Lab::OpenAI, "gpt-4")]);

    assert_eq!(
        selection,
        ProviderSelection::Failover(vec![
            ("anthropic".into(), Some("claude-3-5-sonnet".into())),
            ("openai".into(), Some("gpt-4".into())),
        ])
    );
}

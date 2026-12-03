//! Ported from tests/Feature/Providers/VoyageAi, one module per PHP test file.

#[path = "../common/mod.rs"]
mod common;

mod base_url;
mod embedding;
mod error_handling;
mod reranking;

use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use serde_json::{Map, Value};

/// The app with the `voyageai` provider keyed, and any other settings applied.
pub fn app_with(configure: impl FnOnce(&mut Map<String, Value>) + 'static) -> Application {
    common::configure()
        .with_config(move |config, _| {
            let settings = config.section_mut::<AiConfig>().provider_mut("voyageai");
            settings.insert("key".into(), "test-key".into());
            configure(settings);
        })
        .create()
}

pub fn app() -> Application {
    app_with(|_| {})
}

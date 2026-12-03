//! Ported from tests/Feature/Providers/ElevenLabs, one module per PHP test file.
//!
//! Not ported: GatewayCachingTest.php ("audio gateway is memoized across calls" and
//! "transcription gateway is memoized across calls") checks PHP provider objects keep one
//! gateway instance; Rust gateways are stateless unit values built by the driver table, and
//! providers expose no gateway accessor to compare.

#[path = "../common/mod.rs"]
mod common;

mod audio;
mod base_url;
mod error_handling;
mod transcription;

use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use serde_json::{Map, Value};

/// The app with the `eleven` provider keyed, and any other settings applied.
pub fn app_with(configure: impl FnOnce(&mut Map<String, Value>) + 'static) -> Application {
    common::configure()
        .with_config(move |config, _| {
            let settings = config.section_mut::<AiConfig>().provider_mut("eleven");
            settings.insert("key".into(), "test-key".into());
            configure(settings);
        })
        .create()
}

pub fn app() -> Application {
    app_with(|_| {})
}

pub fn base64(bytes: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

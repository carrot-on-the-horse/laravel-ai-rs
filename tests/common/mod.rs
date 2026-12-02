#![allow(dead_code)]

use laravel::foundation::ApplicationBuilder;
use laravel::testing::prelude::*;

pub fn configure() -> ApplicationBuilder {
    // Like PHP's TestCase: remote file hosts resolve to a public address without DNS.
    laravel_ai_rs::files::untrusted_url::resolve_using(Some(std::sync::Arc::new(|_: &str| vec!["93.184.216.34".to_string()])));
    Application::configure()
        .for_testing(env!("CARGO_MANIFEST_DIR"))
        .with_providers(|providers| {
            providers.add(laravel_ai_rs::AiServiceProvider);
        })
}

pub fn create() -> Application {
    configure().create()
}
pub mod assert;
pub mod agents;
pub mod anthropic;
pub mod gemini;
pub mod openai;
pub mod streaming;
pub mod tools;

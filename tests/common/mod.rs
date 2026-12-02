#![allow(dead_code)]

use laravel::foundation::ApplicationBuilder;
use laravel::testing::prelude::*;

pub fn configure() -> ApplicationBuilder {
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
pub mod openai;
pub mod streaming;
pub mod tools;

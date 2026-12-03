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

/// An application with a fresh SQLite database holding the conversation tables. The database is
/// in memory, one per test: with the framework's file-backed slots, test binaries running at once
/// intermittently failed to boot with "database is locked".
pub fn configure_with_database() -> ApplicationBuilder {
    std::fs::create_dir_all(concat!(env!("CARGO_MANIFEST_DIR"), "/target/test-database")).unwrap();
    configure()
        .with_envs([("DB_CONNECTION", "sqlite"), ("DATABASE_URL", "sqlite::memory:")])
        .refresh_database()
}

pub fn create_with_database() -> Application {
    configure_with_database().create()
}

pub fn create() -> Application {
    configure().create()
}
pub mod assert;
pub mod agents;
pub mod anthropic;
pub mod conversation_store;
pub mod gemini;
pub mod groq;
pub mod openai;
pub mod protocol;
pub mod streaming;
pub mod tools;

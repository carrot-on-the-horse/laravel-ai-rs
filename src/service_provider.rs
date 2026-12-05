//! Registers the SDK with a Laravel for Rust application.

use laravel::config::{Config, Env};
use laravel::container::Registrar;
use laravel::foundation::ServiceProvider;

use crate::config::AiConfig;
use crate::manager::AiState;

// The conversation tables, run alongside the application's own migrations.
laravel::db::migrations!(fn migrations = "database/migrations");

/// Add with `providers.add(AiServiceProvider)` in `src/app.rs`.
pub struct AiServiceProvider;

impl ServiceProvider for AiServiceProvider {
    fn config(&self, config: &mut Config, env: &Env) {
        config.set(AiConfig::from_env(env));
        config.set(AiState::default());
    }

    fn register(&self, app: &mut Registrar) {
        app.migrations().add(migrations());
    }
}

#![allow(dead_code)]

use laravel::foundation::ApplicationBuilder;
use laravel::testing::prelude::*;

pub fn configure() -> ApplicationBuilder {
    Application::configure().for_testing(env!("CARGO_MANIFEST_DIR"))
}

pub fn create() -> Application {
    configure().create()
}
pub mod assert;
pub mod agents;
pub mod tools;

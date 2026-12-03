//! Keeps the README's usage examples compiling.

mod common;

use laravel::testing::prelude::*;
use laravel_ai_rs::{Agent, Error, Promptable};

struct SupportAgent;

impl Agent for SupportAgent {
    fn instructions(&self) -> String {
        "You answer customer questions concisely.".into()
    }
}

#[laravel::test(app = common::create)]
async fn the_readme_example_fakes_an_agent(_app: Application) -> Result<(), Error> {
    SupportAgent::fake(["It ships tomorrow."]);
    let response = SupportAgent.prompt("Where is my order?").await?;
    assert_eq!(response.text, "It ships tomorrow.");
    Ok(())
}

//! Ported from tests/Feature/SummarizeMacroTest.php.
//!
//! PHP's `Str::of($text)->summarize()` and `Str::summarize($text)` macros are both
//! `summarize(text)` here, with the named arguments as builder methods.

mod common;

use laravel::testing::prelude::*;
use laravel_ai_rs::prompt::AgentPrompt;
use laravel_ai_rs::summarize::{SummarizeAgent, summarize};
use laravel_ai_rs::{Lab, Promptable};

#[laravel::test(app = common::create)]
async fn summary_can_be_generated_from_stringable_macro(_app: Application) {
    let fake = SummarizeAgent::fake(["A short summary."]);

    let summary = summarize("A very long piece of text that needs summarizing.").await.unwrap();

    assert_eq!(summary, "A short summary.");
    fake.assert_prompted(|prompt: &AgentPrompt| {
        prompt.prompt == "A very long piece of text that needs summarizing." && prompt.agent.instructions().contains("3 sentences")
    });
}

#[laravel::test(app = common::create)]
async fn summary_honors_requested_sentence_count(_app: Application) {
    let fake = SummarizeAgent::fake(());

    summarize("Some text.").sentences(1).await.unwrap();

    fake.assert_prompted(|prompt: &AgentPrompt| {
        let instructions = prompt.agent.instructions();
        instructions.contains("1 sentence") && !instructions.contains("1 sentences")
    });
}

#[laravel::test(app = common::create)]
async fn summary_uses_the_cheapest_model_by_default(_app: Application) {
    let fake = SummarizeAgent::fake(());

    summarize("Some text.").await.unwrap();

    fake.assert_prompted(|prompt: &AgentPrompt| prompt.model == prompt.provider.cheapest_text_model());
}

#[laravel::test(app = common::create)]
async fn summary_can_be_generated_from_static_str_macro(_app: Application) {
    let fake = SummarizeAgent::fake(["A short summary."]);

    let summary = summarize("A very long piece of text that needs summarizing.").sentences(4).await.unwrap();

    assert_eq!(summary, "A short summary.");
    fake.assert_prompted(|prompt: &AgentPrompt| {
        prompt.prompt == "A very long piece of text that needs summarizing." && prompt.agent.instructions().contains("4 sentences")
    });
}

#[laravel::test(app = common::create)]
async fn summary_macro_passes_through_options(_app: Application) {
    let fake = SummarizeAgent::fake(());

    summarize("Some text.").sentences(4).provider(Lab::OpenAI).model("custom-model").timeout(45).await.unwrap();

    fake.assert_prompted(|prompt: &AgentPrompt| {
        prompt.prompt == "Some text." && prompt.provider.driver() == "openai" && prompt.model == "custom-model" && prompt.timeout == 45
    });
}

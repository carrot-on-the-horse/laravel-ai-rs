//! Ported from tests/Feature/Providers/Gemini/ReasoningTest.php.

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use serde_json::json;

use crate::common::agents::AssistantAgent;
use crate::common::gemini::{self, model_output, thinking_response, thought_step};

#[laravel::test(app = gemini::app)]
async fn prompt_reads_thought_steps_off_the_response(_app: Application) {
    let _http = client::fake().with("*", thinking_response(json!([thought_step("Let me think..."), model_output("Hello")])));

    assert_eq!(AssistantAgent.prompt("Hi").provider("gemini").await.unwrap().reasoning, "Let me think...");
}

#[laravel::test(app = gemini::app)]
async fn prompt_separates_thought_runs_interrupted_by_an_answer_with_a_blank_line(_app: Application) {
    let _http = client::fake().with(
        "*",
        thinking_response(json!([
            thought_step("First."),
            model_output("Partial answer. "),
            thought_step("Second."),
            model_output("Rest of the answer."),
        ])),
    );

    let response = AssistantAgent.prompt("Hi").provider("gemini").await.unwrap();

    assert_eq!(response.reasoning, "First.\n\nSecond.");
    assert_eq!(response.text, "Partial answer. Rest of the answer.");
}

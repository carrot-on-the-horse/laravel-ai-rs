//! Ported from tests/Feature/Providers/Ollama/AgentFakeTest.php.

use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use laravel_ai_rs::gateway::fake::FakeResponses;

use crate::{OllamaAgent, app};

#[laravel::test(app = app)]
async fn ollama_agent_can_be_faked(_app: Application) {
    let _fake = OllamaAgent::fake(["Test response"]);

    let response = OllamaAgent.prompt("Hello").await.unwrap();

    assert_eq!(response.text, "Test response");
}

#[laravel::test(app = app)]
async fn ollama_agent_fake_with_closure(_app: Application) {
    let _fake = OllamaAgent::fake(FakeResponses::each(|prompt| format!("Echo: {prompt}")));

    let response = OllamaAgent.prompt("Hello world").await.unwrap();

    assert_eq!(response.text, "Echo: Hello world");
}

#[laravel::test(app = app)]
async fn ollama_agent_fake_with_no_predefined_responses(_app: Application) {
    let _fake = OllamaAgent::fake(());

    let response = OllamaAgent.prompt("Hello").await.unwrap();

    assert_eq!(response.text, "Fake response for prompt: Hello");
}

#[laravel::test(app = app)]
async fn ollama_agent_fake_records_prompts(_app: Application) {
    let fake = OllamaAgent::fake(());

    OllamaAgent.prompt("Hello").await.unwrap();

    fake.assert_prompted("Hello");
    fake.assert_not_prompted("Goodbye");
}

#[laravel::test(app = app)]
async fn ollama_agent_stream_can_be_faked(_app: Application) {
    let _fake = OllamaAgent::fake(["Streamed response"]);

    let mut response = OllamaAgent.stream("Hello").await.unwrap();
    response.each(|_| true).await.unwrap();

    assert_eq!(response.streamed().unwrap().text, "Streamed response");
}

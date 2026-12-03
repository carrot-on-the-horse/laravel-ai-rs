//! Ported from tests/Feature/Providers/Mistral/AgentFakeTest.php.

use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use laravel_ai_rs::gateway::fake::FakeResponses;

use crate::{MistralAgent, app};

#[laravel::test(app = app)]
async fn mistral_agent_can_be_faked(_app: Application) {
    let _fake = MistralAgent::fake(["Test response"]);

    let response = MistralAgent.prompt("Hello").await.unwrap();

    assert_eq!(response.text, "Test response");
}

#[laravel::test(app = app)]
async fn mistral_agent_fake_with_closure(_app: Application) {
    let _fake = MistralAgent::fake(FakeResponses::each(|prompt| format!("Echo: {prompt}")));

    let response = MistralAgent.prompt("Hello world").await.unwrap();

    assert_eq!(response.text, "Echo: Hello world");
}

#[laravel::test(app = app)]
async fn mistral_agent_fake_with_no_predefined_responses(_app: Application) {
    let _fake = MistralAgent::fake(());

    let response = MistralAgent.prompt("Hello").await.unwrap();

    assert_eq!(response.text, "Fake response for prompt: Hello");
}

#[laravel::test(app = app)]
async fn mistral_agent_fake_records_prompts(_app: Application) {
    let fake = MistralAgent::fake(());

    MistralAgent.prompt("Hello").await.unwrap();

    fake.assert_prompted("Hello");
    fake.assert_not_prompted("Goodbye");
}

#[laravel::test(app = app)]
async fn mistral_agent_stream_can_be_faked(_app: Application) {
    let _fake = MistralAgent::fake(["Streamed response"]);

    let mut response = MistralAgent.stream("Hello").await.unwrap();
    response.each(|_| true).await.unwrap();

    assert_eq!(response.streamed().unwrap().text, "Streamed response");
}

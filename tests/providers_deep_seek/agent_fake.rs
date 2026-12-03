//! Ported from tests/Feature/Providers/DeepSeek/AgentFakeTest.php.

use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use laravel_ai_rs::gateway::fake::FakeResponses;

use crate::helpers::{self, DeepSeekAgent};

#[laravel::test(app = helpers::app)]
async fn deepseek_agent_can_be_faked(_app: Application) {
    let _fake = DeepSeekAgent::fake(["Test response"]);

    assert_eq!(DeepSeekAgent.prompt("Hello").await.unwrap().text, "Test response");
}

#[laravel::test(app = helpers::app)]
async fn deepseek_agent_fake_with_closure(_app: Application) {
    let _fake = DeepSeekAgent::fake(FakeResponses::each(|prompt| format!("Echo: {prompt}")));

    assert_eq!(DeepSeekAgent.prompt("Hello world").await.unwrap().text, "Echo: Hello world");
}

#[laravel::test(app = helpers::app)]
async fn deepseek_agent_fake_with_no_predefined_responses(_app: Application) {
    let _fake = DeepSeekAgent::fake(());

    assert_eq!(DeepSeekAgent.prompt("Hello").await.unwrap().text, "Fake response for prompt: Hello");
}

#[laravel::test(app = helpers::app)]
async fn deepseek_agent_fake_records_prompts(_app: Application) {
    let fake = DeepSeekAgent::fake(());

    DeepSeekAgent.prompt("Hello").await.unwrap();

    fake.assert_prompted("Hello");
    fake.assert_not_prompted("Goodbye");
}

#[laravel::test(app = helpers::app)]
async fn deepseek_agent_stream_can_be_faked(_app: Application) {
    let _fake = DeepSeekAgent::fake(["Streamed response"]);

    let mut response = DeepSeekAgent.stream("Hello").await.unwrap();
    response.each(|_| true).await.unwrap();

    assert_eq!(response.streamed().unwrap().text, "Streamed response");
}

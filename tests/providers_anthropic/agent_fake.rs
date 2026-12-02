//! Ported from tests/Feature/Providers/Anthropic/AgentFakeTest.php.

use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use laravel_ai_rs::gateway::fake::FakeResponses;

use crate::common::agents::AnthropicAgent;
use crate::common::anthropic;

#[laravel::test(app = anthropic::app)]
async fn anthropic_agent_can_be_faked(_app: Application) {
    let _fake = AnthropicAgent::fake(["Test response"]);

    assert_eq!(AnthropicAgent.prompt("Hello").await.unwrap().text, "Test response");
}

#[laravel::test(app = anthropic::app)]
async fn anthropic_agent_fake_with_closure(_app: Application) {
    let _fake = AnthropicAgent::fake(FakeResponses::each(|prompt| format!("Echo: {prompt}")));

    assert_eq!(AnthropicAgent.prompt("Hello world").await.unwrap().text, "Echo: Hello world");
}

#[laravel::test(app = anthropic::app)]
async fn anthropic_agent_fake_with_no_predefined_responses(_app: Application) {
    let _fake = AnthropicAgent::fake(());

    assert_eq!(AnthropicAgent.prompt("Hello").await.unwrap().text, "Fake response for prompt: Hello");
}

#[laravel::test(app = anthropic::app)]
async fn anthropic_agent_fake_records_prompts(_app: Application) {
    let fake = AnthropicAgent::fake(());

    AnthropicAgent.prompt("Hello").await.unwrap();

    fake.assert_prompted("Hello");
    fake.assert_not_prompted("Goodbye");
}

#[laravel::test(app = anthropic::app)]
async fn anthropic_agent_stream_can_be_faked(_app: Application) {
    let _fake = AnthropicAgent::fake(["Streamed response"]);

    let mut response = AnthropicAgent.stream("Hello").await.unwrap();
    response.each(|_| true).await.unwrap();

    assert_eq!(response.streamed().unwrap().text, "Streamed response");
}

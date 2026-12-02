//! Ported from tests/Feature/Providers/OpenAi/AgentFakeTest.php.

use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use laravel_ai_rs::gateway::fake::FakeResponses;

use crate::common::agents::OpenAiAgent;
use crate::common::openai;

#[laravel::test(app = openai::app)]
async fn openai_agent_can_be_faked(_app: Application) {
    let _fake = OpenAiAgent::fake(["Test response"]);

    let response = OpenAiAgent.prompt("Hello").await.unwrap();

    assert_eq!(response.text, "Test response");
}

#[laravel::test(app = openai::app)]
async fn openai_agent_fake_with_closure(_app: Application) {
    let _fake = OpenAiAgent::fake(FakeResponses::each(|prompt| format!("Echo: {prompt}")));

    let response = OpenAiAgent.prompt("Hello world").await.unwrap();

    assert_eq!(response.text, "Echo: Hello world");
}

#[laravel::test(app = openai::app)]
async fn openai_agent_fake_with_no_predefined_responses(_app: Application) {
    let _fake = OpenAiAgent::fake(());

    let response = OpenAiAgent.prompt("Hello").await.unwrap();

    assert_eq!(response.text, "Fake response for prompt: Hello");
}

#[laravel::test(app = openai::app)]
async fn openai_agent_fake_records_prompts(_app: Application) {
    let fake = OpenAiAgent::fake(());

    OpenAiAgent.prompt("Hello").await.unwrap();

    fake.assert_prompted("Hello");
    fake.assert_not_prompted("Goodbye");
}

#[laravel::test(app = openai::app)]
async fn openai_agent_stream_can_be_faked(_app: Application) {
    let _fake = OpenAiAgent::fake(["Streamed response"]);

    let mut response = OpenAiAgent.stream("Hello").await.unwrap();
    response.each(|_| true).await.unwrap();

    assert_eq!(response.streamed().unwrap().text, "Streamed response");
}

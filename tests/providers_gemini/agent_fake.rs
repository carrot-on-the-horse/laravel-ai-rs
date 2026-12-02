//! Ported from tests/Feature/Providers/Gemini/AgentFakeTest.php.

use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use laravel_ai_rs::gateway::fake::FakeResponses;

use crate::common::agents::GeminiAgent;
use crate::common::gemini;

#[laravel::test(app = gemini::app)]
async fn gemini_agent_can_be_faked(_app: Application) {
    let _fake = GeminiAgent::fake(["Test response"]);

    assert_eq!(GeminiAgent.prompt("Hello").await.unwrap().text, "Test response");
}

#[laravel::test(app = gemini::app)]
async fn gemini_agent_fake_with_closure(_app: Application) {
    let _fake = GeminiAgent::fake(FakeResponses::each(|prompt| format!("Echo: {prompt}")));

    assert_eq!(GeminiAgent.prompt("Hello world").await.unwrap().text, "Echo: Hello world");
}

#[laravel::test(app = gemini::app)]
async fn gemini_agent_fake_with_no_predefined_responses(_app: Application) {
    let _fake = GeminiAgent::fake(());

    assert_eq!(GeminiAgent.prompt("Hello").await.unwrap().text, "Fake response for prompt: Hello");
}

#[laravel::test(app = gemini::app)]
async fn gemini_agent_fake_records_prompts(_app: Application) {
    let fake = GeminiAgent::fake(());

    GeminiAgent.prompt("Hello").await.unwrap();

    fake.assert_prompted("Hello");
    fake.assert_not_prompted("Goodbye");
}

#[laravel::test(app = gemini::app)]
async fn gemini_agent_stream_can_be_faked(_app: Application) {
    let _fake = GeminiAgent::fake(["Streamed response"]);

    let mut response = GeminiAgent.stream("Hello").await.unwrap();
    response.each(|_| true).await.unwrap();

    assert_eq!(response.streamed().unwrap().text, "Streamed response");
}

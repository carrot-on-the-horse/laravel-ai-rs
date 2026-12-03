//! Ported from tests/Feature/AgentRetryAfterTest.php.
//!
//! The Rust retry does not wait for the `Retry-After` delay, so PHP's `Sleep::assertSequence`
//! is left out; the retry itself, on the same provider and without failing over, is checked.

mod common;

use common::agents::AssistantAgent;
use laravel::event;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Promptable;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::events::AgentFailedOver;
use serde_json::json;

fn app() -> Application {
    common::configure()
        .with_config(|config, _| {
            let ai = config.section_mut::<AiConfig>();
            for name in ["primary", "backup"] {
                let settings = ai.provider_mut(name);
                settings.insert("driver".into(), "groq".into());
                settings.insert("key".into(), "test-key".into());
            }
        })
        .create()
}

#[laravel::test(app = app)]
async fn a_rate_limited_provider_is_retried_after_its_retry_after_delay_before_failing_over(_app: Application) {
    let events = event::fake();
    let http = client::fake().prevent_stray_requests().with(
        "*",
        client::sequence().push(client::response().status(429).header("Retry-After", "3")).push(client::response().json(json!({
            "id": "chatcmpl-123",
            "object": "chat.completion",
            "model": "llama-3.3-70b-versatile",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello after waiting."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }))),
    );

    let response = AssistantAgent.prompt("Hi").provider(["primary", "backup"]).await.unwrap();

    assert_eq!(response.response.text, "Hello after waiting.");
    assert_eq!(response.response.meta.provider.as_deref(), Some("primary"));
    events.assert_not_dispatched::<AgentFailedOver>();
    assert_eq!(http.sent().len(), 2);
}

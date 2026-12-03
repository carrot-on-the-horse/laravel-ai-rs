//! Port of tests/Feature/AgentStreamFailoverTest.php.
//!
//! PHP's `FakeStreamingProvider` drivers registered with `Ai::extend()` are text gateways
//! registered with `AiManager::extend`, streaming their events through `generate_stream_step`.
//! PHP's `$response->then(...)` registered before iterating is chained on the response here.

mod common;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use common::agents::{AssistantAgent, RememberingAssistantAgent};
use common::conversation_store::InMemoryConversationStore;
use laravel::event;
use laravel::http::client;
use laravel::stream::{BoxStream, StreamExt};
use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::conversations::{Participant, RemembersConversations, use_store};
use laravel_ai_rs::events::{AgentFailedOver, AgentStreamed};
use laravel_ai_rs::gateway::{StepRequest, StepResponse, TextGateway};
use laravel_ai_rs::manager::AiManager;
use laravel_ai_rs::streaming::events::{StreamEvent, TextDelta};
use laravel_ai_rs::streaming::StepItem;
use laravel_ai_rs::{Error, Promptable};
use serde_json::{Map, Value, json};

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

/// `fakeGroqStreamBodyForStreamFailover()`.
fn groq_stream() -> client::FakeResponse {
    let chunks = [
        r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"test","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}"#,
        r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"test","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}"#,
        r#"{"id":"chatcmpl-1","object":"chat.completion.chunk","created":1,"model":"test","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":5,"completion_tokens":1,"total_tokens":6}}"#,
    ];
    let body: String = chunks.iter().map(|chunk| format!("data: {chunk}\n\n")).collect::<String>() + "data: [DONE]\n\n";
    client::response().header("Content-Type", "text/event-stream").body(body)
}

/// What a `then` callback saw: the text or conversation id, and a second value.
type Seen<T> = Arc<Mutex<Option<(Option<String>, T)>>>;

fn rate_limited() -> client::FakeResponse {
    client::response().status(429)
}

#[laravel::test(app = app)]
async fn stream_fails_over_to_next_provider_when_primary_is_rate_limited(_app: Application) {
    let events = event::fake();
    let _http = client::fake().prevent_stray_requests().with("*", client::sequence().push(rate_limited()).push(groq_stream()));

    let mut response = AssistantAgent.stream("Hello").provider(["primary", "backup"]).await.unwrap();
    let streamed = response.collect_events().await.unwrap();

    assert!(streamed.iter().any(|event| matches!(event, StreamEvent::TextDelta(_))));
    assert_eq!(response.text.as_deref(), Some("Hello"));
    events.assert_dispatched::<AgentFailedOver>();
    events.assert_dispatched_where::<AgentStreamed>(|e| e.invocation_id == response.invocation_id);
}

#[laravel::test(app = app)]
async fn stream_retries_a_rate_limited_provider_after_its_retry_after_delay_before_failing_over(_app: Application) {
    let events = event::fake();
    AiManager::current().fake_sleep();
    let _http = client::fake()
        .prevent_stray_requests()
        .with("*", client::sequence().push(rate_limited().header("Retry-After", "1")).push(groq_stream()));

    let mut response = AssistantAgent.stream("Hello").provider(["primary", "backup"]).await.unwrap();
    response.collect_events().await.unwrap();

    assert_eq!(response.text.as_deref(), Some("Hello"));
    assert_eq!(AiManager::current().recorded_sleeps(), [std::time::Duration::from_secs(1)]);
    events.assert_not_dispatched::<AgentFailedOver>();
}

#[laravel::test(app = app)]
async fn stream_throws_last_exception_when_all_providers_fail(_app: Application) {
    let _events = event::fake();
    let _http = client::fake().prevent_stray_requests().with("*", client::sequence().push(rate_limited()).push(rate_limited()));

    let error = match AssistantAgent.stream("Hello").provider(["primary", "backup"]).await {
        Ok(mut response) => response.collect_events().await.unwrap_err(),
        Err(error) => error,
    };

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn stream_then_callback_is_invoked_after_failover(_app: Application) {
    let _events = event::fake();
    let _http = client::fake().prevent_stray_requests().with("*", client::sequence().push(rate_limited()).push(groq_stream()));
    let seen: Seen<Option<String>> = Arc::default();
    let recorder = seen.clone();

    let mut response = AssistantAgent
        .stream("Hello")
        .provider(["primary", "backup"])
        .await
        .unwrap()
        .then(move |streamed| *recorder.lock().unwrap() = Some((streamed.response.text.clone().into(), streamed.response.meta.provider.clone())));
    response.collect_events().await.unwrap();

    let (text, provider) = seen.lock().unwrap().clone().expect("the then callback ran");
    assert_eq!(text.as_deref(), Some("Hello"));
    assert_eq!(provider.as_deref(), Some("backup"));
}

#[laravel::test(app = app)]
async fn stream_does_not_fail_over_when_primary_succeeds(_app: Application) {
    let events = event::fake();
    let _http = client::fake().prevent_stray_requests().with("*", client::sequence().push(groq_stream()));

    let mut response = AssistantAgent.stream("Hello").provider(["primary", "backup"]).await.unwrap();
    response.collect_events().await.unwrap();

    assert_eq!(response.text.as_deref(), Some("Hello"));
    events.assert_not_dispatched::<AgentFailedOver>();
}

#[laravel::test(app = app)]
async fn single_provider_stream_does_not_dispatch_failover_event_when_rate_limited(_app: Application) {
    let events = event::fake();
    let _http = client::fake().prevent_stray_requests().with("*", client::sequence().push(rate_limited()));

    let error = match AssistantAgent.stream("Hello").provider("primary").await {
        Ok(mut response) => response.collect_events().await.unwrap_err(),
        Err(error) => error,
    };

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
    events.assert_not_dispatched::<AgentFailedOver>();
}

/// A gateway streaming `items` for every step.
struct StreamingGateway {
    items: fn() -> Vec<Result<StepItem, Error>>,
    streamed: Option<&'static AtomicBool>,
}

#[async_trait::async_trait]
impl TextGateway for StreamingGateway {
    async fn generate_text_step(&self, _: StepRequest) -> Result<StepResponse, Error> {
        unreachable!("only streamed")
    }

    fn generate_stream_step(self: Arc<Self>, _: String, _: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
        if let Some(streamed) = self.streamed {
            streamed.store(true, Ordering::SeqCst);
        }
        laravel::stream::iter((self.items)()).boxed()
    }
}

fn delta(id: &str, text: &str) -> StepItem {
    StepItem::Event(
        TextDelta { id: id.into(), invocation_id: None, message_id: id.into(), delta: text.into(), timestamp: 0 }.into(),
    )
}

fn extend(driver: &'static str, items: fn() -> Vec<Result<StepItem, Error>>, streamed: Option<&'static AtomicBool>) {
    AiManager::current().extend(driver, move |_: &Map<String, Value>| Arc::new(StreamingGateway { items, streamed }) as Arc<dyn TextGateway>);
}

fn extended_app(primary: &'static str, backup: &'static str) -> Application {
    common::configure()
        .with_config(move |config, _| {
            let ai = config.section_mut::<AiConfig>();
            ai.provider_mut("primary").insert("driver".into(), primary.into());
            ai.provider_mut("backup").insert("driver".into(), backup.into());
        })
        .create()
}

fn mid_stream_app() -> Application {
    extended_app("mid_stream_failing", "working_backup")
}

#[laravel::test(app = mid_stream_app)]
async fn stream_does_not_fail_over_when_primary_emits_event_then_throws(_app: Application) {
    let events = event::fake();
    extend("mid_stream_failing", || vec![Ok(delta("m1", "partial")), Err(Error::RateLimited("mid_stream_failing".into()))], None);
    extend("working_backup", || vec![Ok(delta("m2", "World"))], None);

    let error = match AssistantAgent.stream("Hello").provider(["primary", "backup"]).await {
        Ok(mut response) => response.collect_events().await.unwrap_err(),
        Err(error) => error,
    };

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
    events.assert_not_dispatched::<AgentFailedOver>();
}

fn malformed_app() -> Application {
    extended_app("malformed_stream", "backup_after_malformed_stream")
}

#[laravel::test(app = malformed_app)]
async fn stream_does_not_fail_over_when_primary_throws_non_failoverable_exception(_app: Application) {
    static BACKUP_STREAMED: AtomicBool = AtomicBool::new(false);
    let events = event::fake();
    extend("malformed_stream", || vec![Err(Error::InvalidArgument("Malformed stream response.".into()))], None);
    extend("backup_after_malformed_stream", || vec![Ok(delta("m2", "World"))], Some(&BACKUP_STREAMED));

    let error = match AssistantAgent.stream("Hello").provider(["primary", "backup"]).await {
        Ok(mut response) => response.collect_events().await.unwrap_err(),
        Err(error) => error,
    };

    assert!(matches!(&error, Error::InvalidArgument(message) if message == "Malformed stream response."), "{error:?}");
    assert!(!BACKUP_STREAMED.load(Ordering::SeqCst));
    events.assert_not_dispatched::<AgentFailedOver>();
}

fn participant() -> Participant {
    Participant::new("stdClass", "user-1")
}

#[laravel::test(app = app)]
async fn stream_conversation_state_survives_failover(_app: Application) {
    let store = InMemoryConversationStore::default();
    use_store(Arc::new(store.clone()));
    let _http = client::fake().prevent_stray_requests().with("*", client::sequence().push(rate_limited()).push(groq_stream()));
    let seen: Seen<Option<Participant>> = Arc::default();
    let recorder = seen.clone();

    let mut response = RememberingAssistantAgent::default()
        .continue_conversation("existing-conv-1", Some(participant()))
        .stream("Hello")
        .provider(["primary", "backup"])
        .await
        .unwrap()
        .then(move |streamed| {
            *recorder.lock().unwrap() = Some((streamed.response.conversation_id.clone(), streamed.response.conversation_participant.clone()))
        });
    response.collect_events().await.unwrap();

    let (conversation_id, participant_seen) = seen.lock().unwrap().clone().expect("the then callback ran");
    assert_eq!(conversation_id.as_deref(), Some("existing-conv-1"));
    assert_eq!(participant_seen, Some(participant()));
    let messages = store.messages();
    let role_of = |id: &Option<String>| messages.iter().find(|m| m["id"] == json!(id)).map(|m| m["role"].clone());
    assert!(response.user_message_id.is_some() && response.assistant_message_id.is_some());
    assert_eq!(role_of(&response.user_message_id), Some(json!("user")));
    assert_eq!(role_of(&response.assistant_message_id), Some(json!("assistant")));
}

#[laravel::test(app = app)]
async fn first_turn_stream_failover_persists_its_reserved_conversation(_app: Application) {
    let store = InMemoryConversationStore::default();
    use_store(Arc::new(store.clone()));
    let _http = client::fake().prevent_stray_requests().with("*", client::sequence().push(rate_limited()).push(groq_stream()));

    let agent = RememberingAssistantAgent::default().for_user(participant());
    let conversation = agent.conversation.clone();
    let mut response = agent.stream("Hello").provider(["primary", "backup"]).await.unwrap();
    response.collect_events().await.unwrap();

    let current = conversation.current().expect("a conversation was reserved");
    let conversations = store.conversations();
    assert_eq!(conversations.len(), 1);
    assert!(conversations.contains_key(&current));
    assert_eq!(response.conversation_id.as_deref(), Some(current.as_str()));
    let mut ids: Vec<Value> = store.messages().iter().map(|m| m["conversation_id"].clone()).collect();
    ids.dedup();
    assert_eq!(ids, [json!(current)]);
}

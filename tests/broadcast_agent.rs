//! Ported from tests/Feature/BroadcastAgentTest.php.
//!
//! PHP sends one `AnonymousEvent` on every channel; laravel-rust's channel broadcasts take one
//! channel each, so the fake records one message per channel. PHP fails a send by mocking the
//! `Broadcast` facade; these tests point the default connection at a Reverb server the HTTP fake
//! answers with an error. "failed broadcasts a stream_failed event ..." skips PHP's
//! `unserialize(serialize($job))` round trip: a job's fields are stored by its `Queueable` derive,
//! which the queue tests exercise.

mod common;

use std::sync::{Arc, Mutex};

use common::agents::{AssistantAgent, ConversationalAgent};
use laravel::broadcast::{self, Channel};
use laravel::config::broadcasting::Reverb;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::approvals::{Decision, Decisions};
use laravel_ai_rs::prompt::AgentPrompt;
use laravel_ai_rs::queued::BroadcastAgent;
use laravel_ai_rs::streaming::events::{self, StreamEvent};
use laravel_ai_rs::streaming::StreamedAgentResponse;
use laravel_ai_rs::Promptable;

/// An application whose default broadcast connection is a Reverb server at localhost:8080.
fn reverb_app() -> Application {
    common::configure()
        .with_config(|config, _| {
            config.broadcasting.add_connection("reverb", Reverb::new("app", "key", "secret"));
            config.broadcasting.default = "reverb".into();
        })
        .create()
}

fn channel(name: &str) -> Channel {
    Channel::public(name).unwrap()
}

type Received = Arc<Mutex<Option<StreamedAgentResponse>>>;

fn receiver() -> (Received, impl FnOnce(&StreamedAgentResponse) + Send + 'static) {
    let received: Received = Arc::default();
    let slot = received.clone();
    (received, move |response: &StreamedAgentResponse| *slot.lock().unwrap() = Some(response.clone()))
}

#[laravel::test(app = common::create)]
async fn then_callback_receives_streamed_agent_response(_app: Application) {
    let _broadcasts = broadcast::fake();
    AssistantAgent::fake(["Hello world"]);
    let (received, callback) = receiver();

    let job = BroadcastAgent::new(AssistantAgent, "Say hello", channel("test-channel")).unwrap().then(callback);

    job.handle().await.unwrap();

    let received = received.lock().unwrap().take().expect("then() callback was never invoked");
    assert_eq!(received.text, "Hello world");
}

#[laravel::test(app = common::create)]
async fn multiple_then_callbacks_all_receive_streamed_agent_response(_app: Application) {
    let _broadcasts = broadcast::fake();
    AssistantAgent::fake(["Hello world"]);
    let (received_a, callback_a) = receiver();
    let (received_b, callback_b) = receiver();

    let job = BroadcastAgent::new(AssistantAgent, "Say hello", channel("test-channel"))
        .unwrap()
        .then(callback_a)
        .then(callback_b);

    job.handle().await.unwrap();

    assert!(received_a.lock().unwrap().is_some());
    assert!(received_b.lock().unwrap().is_some());
}

#[laravel::test(app = common::create)]
async fn a_resume_streams_the_decision_map_instead_of_the_prompt(_app: Application) {
    let _broadcasts = broadcast::fake();
    let fake = ConversationalAgent::fake(());

    let decisions = Decisions::new([("call-1", Decision::approve())]).unwrap();
    let job = BroadcastAgent::new(ConversationalAgent, decisions, channel("test-channel")).unwrap();

    job.handle().await.unwrap();

    fake.assert_prompted(|prompt: &AgentPrompt| {
        prompt.approval_decisions.as_ref().and_then(|d| d.get("call-1")).is_some_and(Decision::is_approved)
    });
}

#[laravel::test(app = common::create)]
async fn failed_broadcasts_a_stream_failed_event_with_recoverable_false_on_the_configured_channel(_app: Application) {
    let broadcasts = broadcast::fake();

    let job = BroadcastAgent::new(AssistantAgent, "Say hello", channel("test-channel")).unwrap();
    let invocation_id = job.invocation_id.clone();

    job.failed(&laravel::Error::msg("Something went wrong")).await.unwrap();

    let sent = broadcasts.broadcast_named("stream_failed");
    assert_eq!(sent.len(), 1);
    let payload = &sent[0].payload;
    assert_eq!(payload["invocation_id"], invocation_id.as_str());
    assert_eq!(payload["recoverable"], false);
    assert_eq!(payload["message"], "The stream failed.");
    assert_eq!(sent[0].channels, ["test-channel"]);
}

#[laravel::test(app = common::create)]
async fn failed_broadcasts_on_every_channel_when_given_an_array(_app: Application) {
    let broadcasts = broadcast::fake();

    let job = BroadcastAgent::new(AssistantAgent, "Say hello", [channel("a"), channel("b")]).unwrap();

    job.failed(&laravel::Error::msg("boom")).await.unwrap();

    let channels: Vec<String> = broadcasts.broadcast_named("stream_failed").into_iter().flat_map(|b| b.channels).collect();
    assert_eq!(channels, ["a", "b"]);
}

#[laravel::test(app = common::create)]
async fn failed_runs_the_catch_callbacks_with_the_exception(_app: Application) {
    let _broadcasts = broadcast::fake();
    let received = Arc::new(Mutex::new(None));
    let slot = received.clone();

    let job = BroadcastAgent::new(AssistantAgent, "Say hello", channel("test-channel"))
        .unwrap()
        .catch(move |error| *slot.lock().unwrap() = Some(error.to_string()));

    job.failed(&laravel::Error::msg("boom")).await.unwrap();

    assert_eq!(received.lock().unwrap().as_deref(), Some("boom"));
}

#[laravel::test(app = reverb_app)]
async fn failed_runs_the_catch_callbacks_when_the_error_broadcast_throws(_app: Application) {
    let _http = client::fake().with("localhost:8080/*", client::response().status(500));
    let received = Arc::new(Mutex::new(None));
    let slot = received.clone();

    let job = BroadcastAgent::new(AssistantAgent, "Say hello", channel("test-channel"))
        .unwrap()
        .catch(move |error| *slot.lock().unwrap() = Some(error.to_string()));

    assert!(job.failed(&laravel::Error::msg("boom")).await.is_err());
    assert_eq!(received.lock().unwrap().as_deref(), Some("boom"));
}

#[laravel::test(app = common::create)]
async fn a_provider_error_broadcasts_as_error_and_keeps_its_code_in_the_payload(_app: Application) {
    for code in ["overloaded_error", "not_found", "unknown_error"] {
        let broadcasts = broadcast::fake();

        let event = StreamEvent::Error(events::Error {
            id: "error-1".into(),
            invocation_id: None,
            kind: code.into(),
            message: "Overloaded".into(),
            recoverable: false,
            metadata: None,
            usage: None,
            timestamp: events::now(),
        });
        event.broadcast_now(&[channel("test-channel")]).await.unwrap();

        let sent = broadcasts.broadcast_named("error");
        assert_eq!(sent.len(), 1, "{code}");
        assert_eq!(sent[0].payload["type"], code);
    }
}

#[laravel::test(app = common::create)]
async fn failed_event_shares_the_invocation_id_with_broadcasts_from_handle(_app: Application) {
    let broadcasts = broadcast::fake();
    AssistantAgent::fake(["Hello world"]);

    let job = BroadcastAgent::new(AssistantAgent, "Say hello", channel("test-channel")).unwrap();
    let invocation_id = job.invocation_id.clone();

    job.handle().await.unwrap();

    let mut ids: Vec<Option<String>> = Vec::new();
    for name in ["stream_start", "text_start", "text_delta", "text_end", "stream_end"] {
        let sent = broadcasts.broadcast_named(name);
        assert!(!sent.is_empty(), "{name} was not broadcast");
        for message in sent {
            let id = message.payload["invocation_id"].as_str().map(str::to_string);
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }
    assert_eq!(ids, [Some(invocation_id)]);
}

#[laravel::test(app = reverb_app)]
async fn an_oversized_broadcast_frame_does_not_abort_the_stream_and_then_still_resolves(_app: Application) {
    let http = client::fake().with("localhost:8080/*", client::response().status(413));
    AssistantAgent::fake(["Hello world"]);
    let (received, callback) = receiver();

    let job = BroadcastAgent::new(AssistantAgent, "Say hello", channel("test-channel")).unwrap().then(callback);

    job.handle().await.unwrap();

    assert!(!http.sent().is_empty(), "no broadcast was attempted");
    let received = received.lock().unwrap().take().expect("then() callback was never invoked despite a failed broadcast");
    assert_eq!(received.text, "Hello world");
}

#[laravel::test(app = common::create)]
async fn streamed_response_passed_to_then_is_fully_resolved(_app: Application) {
    let _broadcasts = broadcast::fake();
    AssistantAgent::fake(["Hello world"]);
    let (received, callback) = receiver();

    let job = BroadcastAgent::new(AssistantAgent, "Say hello", channel("test-channel")).unwrap().then(callback);

    job.handle().await.unwrap();

    let received = received.lock().unwrap().take().expect("then() callback was never invoked");
    assert!(!received.events.is_empty());
    assert_eq!(received.text, "Hello world");
}

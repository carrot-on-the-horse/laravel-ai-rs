//! Ported from tests/Feature/WithoutBroadcastingTest.php.
//!
//! PHP's attribute lists event classes; the Rust `WithoutBroadcasting` lists event type names,
//! such as `text_delta`, and an agent returns it from `Agent::without_broadcasting()`.

mod common;

use std::sync::{Arc, Mutex};

use common::agents::{AssistantAgent, NonBroadcastingTextAgent, NonBroadcastingToolAgent};
use laravel::broadcast::{self, Channel};
use laravel::testing::prelude::*;
use laravel_ai_rs::queued::BroadcastAgent;
use laravel_ai_rs::streaming::WithoutBroadcasting;
use laravel_ai_rs::{Agent, Error, Promptable};

#[laravel::test(app = common::create)]
async fn it_rejects_event_classes_that_are_not_stream_events(_app: Application) {
    let error = WithoutBroadcasting::new(["App\\Events\\Typo"]).unwrap_err();

    assert!(matches!(error, Error::InvalidArgument(_)));
}

#[laravel::test(app = common::create)]
async fn no_events_are_withheld_when_the_attribute_is_absent(_app: Application) {
    assert!(WithoutBroadcasting::events_for(Some(&AssistantAgent as &dyn Agent)).is_empty());
}

#[laravel::test(app = common::create)]
async fn listed_events_are_withheld_when_the_attribute_is_present(_app: Application) {
    let events = WithoutBroadcasting::events_for(Some(&NonBroadcastingToolAgent as &dyn Agent));

    assert!(events.iter().any(|e| e == "tool_result"));
    assert!(events.iter().any(|e| e == "tool_call"));
}

#[laravel::test(app = common::create)]
async fn events_not_listed_in_the_attribute_are_not_withheld(_app: Application) {
    let events = WithoutBroadcasting::events_for(Some(&NonBroadcastingToolAgent as &dyn Agent));

    assert!(!events.iter().any(|e| e == "text_delta"));
}

#[laravel::test(app = common::create)]
async fn a_null_target_withholds_nothing(_app: Application) {
    assert!(WithoutBroadcasting::events_for(None).is_empty());
}

#[laravel::test(app = common::create)]
async fn broadcast_withholds_listed_events_from_the_channel_but_assembles_the_full_response(_app: Application) {
    let broadcasts = broadcast::fake();
    NonBroadcastingTextAgent::fake(["Hello world"]);
    let received = Arc::new(Mutex::new(None));
    let slot = received.clone();

    let _response = NonBroadcastingTextAgent
        .broadcast_now("Say hello", Channel::public("test-channel").unwrap())
        .await
        .unwrap()
        .then(move |response| *slot.lock().unwrap() = Some(response.text.clone()));

    assert!(broadcasts.broadcast_named("text_delta").is_empty());
    assert!(!broadcasts.broadcast_named("stream_start").is_empty());
    assert_eq!(received.lock().unwrap().as_deref(), Some("Hello world"), "then() callback was never invoked");
}

#[laravel::test(app = common::create)]
async fn broadcast_agent_withholds_listed_events_from_the_channel_but_resolves_the_full_response(_app: Application) {
    let broadcasts = broadcast::fake();
    NonBroadcastingTextAgent::fake(["Hello world"]);
    let received = Arc::new(Mutex::new(None));
    let slot = received.clone();

    let job = BroadcastAgent::new(NonBroadcastingTextAgent, "Say hello", Channel::public("test-channel").unwrap())
        .unwrap()
        .then(move |response| *slot.lock().unwrap() = Some(response.text.clone()));

    job.handle().await.unwrap();

    assert!(broadcasts.broadcast_named("text_delta").is_empty());
    assert!(!broadcasts.broadcast_named("stream_start").is_empty());
    assert_eq!(received.lock().unwrap().as_deref(), Some("Hello world"), "then() callback was never invoked");
}

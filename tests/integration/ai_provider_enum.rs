//! Ported from tests/Integration/AiProviderEnumTest.php.

use std::sync::{Arc, Mutex};

use crate::common::agents::AssistantAgent;
use crate::live;
use laravel::event;
use laravel::testing::prelude::*;
use laravel_ai_rs::events::{AgentPrompted, AgentStreamed, EmbeddingsGenerated, GeneratingEmbeddings};
use laravel_ai_rs::responses::AgentResponse;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::{Audio, Embeddings, Lab, Promptable, Transcription};

const QUESTION: &str = "What is the name of the PHP framework created by Taylor Otwell?";

fn live() -> bool {
    live::requires(&["groq", "openai"])
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn agent_prompt_accepts_ai_provider_enum(_app: Application) {
    if !live() {
        return;
    }
    let events = event::fake();

    let response = AssistantAgent.prompt(QUESTION).provider(Lab::Groq).model("openai/gpt-oss-20b").await.unwrap();

    assert!(response.text.contains("Laravel"), "{}", response.text);
    assert_eq!(response.meta.provider.as_deref(), Some("groq"));
    events.assert_dispatched::<AgentPrompted>();
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn agent_stream_accepts_ai_provider_enum(_app: Application) {
    if !live() {
        return;
    }
    let events = event::fake();

    let mut response = AssistantAgent.stream(QUESTION).provider(Lab::Groq).model("openai/gpt-oss-20b").await.unwrap();
    let streamed = response.collect_events().await.unwrap();

    assert!(streamed.iter().any(|event| matches!(event, StreamEvent::TextDelta(_))));
    assert!(response.text.as_deref().unwrap_or_default().contains("Laravel"), "{:?}", response.text);
    events.assert_dispatched::<AgentStreamed>();
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn agent_queue_accepts_ai_provider_enum(_app: Application) {
    if !live() {
        return;
    }
    let received: Arc<Mutex<Option<AgentResponse>>> = Arc::default();
    let slot = received.clone();

    AssistantAgent
        .queue(QUESTION)
        .provider(Lab::Groq)
        .model("openai/gpt-oss-20b")
        .then(move |response| *slot.lock().unwrap() = Some(response.clone()))
        .await
        .unwrap();

    let response = received.lock().unwrap().take().expect("then() callback was never invoked");
    assert!(response.text.contains("Laravel"), "{}", response.text);
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn agent_prompt_accepts_array_of_ai_provider_enum_values_for_failover(_app: Application) {
    if !live() {
        return;
    }

    let response = AssistantAgent.prompt(QUESTION).provider([Lab::Groq]).model("openai/gpt-oss-20b").await.unwrap();

    assert!(response.text.contains("Laravel"), "{}", response.text);
    assert_eq!(response.meta.provider.as_deref(), Some("groq"));
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn embeddings_generate_accepts_ai_provider_enum(_app: Application) {
    if !live() {
        return;
    }
    let events = event::fake();

    let response = Embeddings::of(["I love to watch Star Trek."]).provider(Lab::OpenAI).await.unwrap();

    assert_eq!(response.embeddings[0].len(), 1536);
    assert_eq!(response.meta.provider.as_deref(), Some("openai"));
    events.assert_dispatched::<GeneratingEmbeddings>();
    events.assert_dispatched::<EmbeddingsGenerated>();
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn audio_generate_accepts_ai_provider_enum(_app: Application) {
    if !live() {
        return;
    }

    let response = Audio::of("Hello there! How are you today?").provider(Lab::OpenAI).generate().await.unwrap();

    assert_eq!(response.meta.provider.as_deref(), Some("openai"));
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn transcription_generate_accepts_ai_provider_enum(_app: Application) {
    if !live() {
        return;
    }
    let audio = Audio::of("Hello there! How are you today?").provider(Lab::OpenAI).generate().await.unwrap();

    let transcription = Transcription::from_base64(audio.audio.clone(), audio.mime_type()).provider(Lab::OpenAI).await.unwrap();

    assert!(transcription.to_string().to_lowercase().contains("how are you today"), "{transcription}");
}

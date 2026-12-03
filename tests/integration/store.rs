//! Ported from tests/Integration/StoreTest.php.
//!
//! The stores hold one or two small files. PHP's `afterEach` cleanup of the file search store
//! runs here before the assertions, so a failed assertion still leaves nothing behind.

use std::sync::Arc;
use std::time::Duration;

use crate::common::tools::FixedNumberGenerator;
use crate::live::{self, FILE_SEARCH_PROVIDERS, STORE_PROVIDERS};
use laravel::event;
use laravel::testing::prelude::*;
use laravel_ai_rs::events::{CreatingStore, StoreCreated, StoreDeleted};
use laravel_ai_rs::files::{Document, Files};
use laravel_ai_rs::provider_tools::FileSearch;
use laravel_ai_rs::stores::Store;
use laravel_ai_rs::{Error, Promptable, Stores, Tool, agent};
use serde_json::{Map, Value, json};

fn metadata(company: &str) -> Map<String, Value> {
    json!({"company": company}).as_object().cloned().unwrap()
}

/// `createFileSearchStore()`: a store holding both roadmaps, once both are indexed.
async fn create_file_search_store(provider: &str) -> (Store, Vec<String>) {
    let store = Stores::create("Laravel AI SDK Integration Test Store").provider(provider).send().await.unwrap();
    let mut file_ids = Vec::new();
    for (file, company) in [("laravel-roadmap.txt", "laravel"), ("tailwind-roadmap.txt", "tailwind")] {
        let added = store.add_with_metadata(Document::from_path(live::fixture(file)), metadata(company)).await.unwrap();
        file_ids.extend(added.file_id);
    }
    for _ in 0..60 {
        let refreshed = store.refresh().await.unwrap();
        if refreshed.file_counts.completed >= 2 {
            return (refreshed, file_ids);
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
    panic!("Store {} never indexed both files.", store.id);
}

/// PHP's `afterEach`: delete the store and its files.
async fn clean_up(store: &Store, file_ids: &[String], provider: &str) {
    let _ = store.delete().await;
    for file_id in file_ids {
        let _ = Files::delete(file_id).provider(provider).await;
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn can_create_get_and_delete_store(_app: Application) {
    for case in live::providers(STORE_PROVIDERS) {
        case.announce();
        let events = event::fake();

        let created = Stores::create("Test Store").provider(case.provider).send().await.unwrap();

        assert!(!created.id.is_empty());
        events.assert_dispatched::<CreatingStore>();
        events.assert_dispatched::<StoreCreated>();

        let retrieved = Stores::get(&created.id).provider(case.provider).send().await.unwrap();

        assert_eq!(retrieved.id, created.id);
        assert_eq!(retrieved.name.as_deref(), Some("Test Store"));
        assert_eq!(retrieved.file_counts.completed, 0);

        assert!(Stores::delete(&created.id).provider(case.provider).send().await.unwrap());
        events.assert_dispatched::<StoreDeleted>();
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn can_create_store_with_expiration(_app: Application) {
    for case in live::providers(STORE_PROVIDERS) {
        case.announce();

        let created = Stores::create("Expiring Store")
            .description("A store that expires after 7 days of inactivity.")
            .expires_when_idle_for(Duration::from_secs(7 * 24 * 60 * 60))
            .provider(case.provider)
            .send()
            .await
            .unwrap();

        assert!(!created.id.is_empty());
        Stores::delete(&created.id).provider(case.provider).send().await.unwrap();
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn can_add_and_remove_file_from_store(_app: Application) {
    for case in live::providers(STORE_PROVIDERS) {
        case.announce();

        // Create a store...
        let store = Stores::create("File Test Store").provider(case.provider).send().await.unwrap();

        // Upload a file to the provider...
        let file = Files::put(Document::from_string("This is test content for the vector store.", Some("text/plain")).named("test.txt"))
            .provider(case.provider)
            .await
            .unwrap();

        // Add the file to the store...
        let added = store.add(&file).await.unwrap();

        assert!(!added.id.is_empty());

        // List the documents in the store...
        let documents = store.documents().await.unwrap();
        assert!(documents.iter().any(|document| document.id == added.id));

        // Refresh the store to see its file counts...
        store.refresh().await.unwrap();

        // Remove the file from the store...
        assert!(store.remove_and_delete_file(&added).await.unwrap());

        // Clean up...
        store.delete().await.unwrap();
    }
}

const FILE_SEARCH_INSTRUCTIONS: &str =
    "You will use the file search tool available to you to answer questions about the documents you have access to.";

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn can_actually_prompt_an_agent_with_file_search_data(_app: Application) {
    for case in live::providers(FILE_SEARCH_PROVIDERS) {
        case.announce();
        let (store, file_ids) = create_file_search_store(case.provider).await;

        let response = agent()
            .with_instructions(FILE_SEARCH_INSTRUCTIONS)
            .with_tools([Arc::new(FileSearch::new([store.id.clone()])) as Arc<dyn Tool>])
            .prompt("Is Valkey mentioned in the sixth month roadmap? Can you quote the section where it is mentioned?")
            .provider(case.provider)
            .await;
        clean_up(&store, &file_ids, case.provider).await;

        let text = response.unwrap().text.clone();
        assert!(text.contains("Yes") && text.contains("Valkey"), "{text}");
    }
}

fn stateless_openai_app() -> Application {
    live::app_with(|config| {
        config.provider_mut("openai").insert("store".into(), false.into());
    })
}

#[laravel::test(app = stateless_openai_app)]
#[ignore = "live: set AI_LIVE=1"]
async fn can_follow_up_a_stateless_file_search_and_function_call_made_in_the_same_step(_app: Application) {
    if !live::requires(&["openai"]) {
        return;
    }
    let (store, file_ids) = create_file_search_store("openai").await;

    let response = agent()
        .with_instructions("In your first step, use the file search tool and the number generator tool together. Then answer using the results of both.")
        .with_tools([Arc::new(FileSearch::new([store.id.clone()])) as Arc<dyn Tool>, Arc::new(FixedNumberGenerator::default())])
        .prompt("Is Valkey mentioned in the sixth month roadmap, and what number does the generator return?")
        .provider("openai")
        .await;
    clean_up(&store, &file_ids, "openai").await;

    let response = response.unwrap();
    let first = &response.steps[0];
    // Both items must come from one step, or no follow-up replays the file_search_call and the bug never runs...
    assert!(first.provider_tool_calls.iter().any(|call| call.kind == "file_search_call"));
    assert!(!first.tool_calls.is_empty());
    assert!(response.text.contains("72019") && response.text.contains("Valkey"), "{}", response.text);
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn can_actually_prompt_an_agent_with_filtered_search_data(_app: Application) {
    if !live::requires(&["openai"]) {
        return;
    }
    let (store, file_ids) = create_file_search_store("openai").await;
    let instructions = "Answer strictly based on the documents returned by the file search tool. \
        Do not use prior knowledge. Respond with exactly one word: \"Yes\" or \"No\".";
    let prompt = "Do any of the documents you have access to mention Valkey?";
    let ask = |search: FileSearch| agent().with_instructions(instructions).with_tools([Arc::new(search) as Arc<dyn Tool>]).prompt(prompt).provider("openai");

    let tailwind: Result<_, Error> = ask(FileSearch::new([store.id.clone()]).r#where([("company", json!("tailwind"))])).await;
    let laravel = ask(FileSearch::new([store.id.clone()]).filter(|query| query.r#where("company", "laravel"))).await;
    clean_up(&store, &file_ids, "openai").await;

    assert!(tailwind.unwrap().text.trim().starts_with("No"));
    assert!(laravel.unwrap().text.trim().starts_with("Yes"));
}

//! Ported from tests/Feature/Providers/AzureOpenAi/StoreGatewayTest.php.
//!
//! The two file search tests call `AzureOpenAiProvider::fileSearchToolOptions()` in PHP; the Rust
//! port has no such method, so they prompt with the search and read the tool sent (or the error).
//! `$provider->listStoreFiles()` is the store gateway's `list_files()`.

use std::sync::Arc;

use laravel::http::Method;
use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::manager::AiManager;
use laravel_ai_rs::provider_tools::FileSearch;
use laravel_ai_rs::{Error, Promptable, Stores, Tool, agent};
use serde_json::json;

use crate::helpers::{self, PROVIDER, body, fake_azure_response};

const HOST: &str = "test-resource.openai.azure.com/*";

fn app() -> Application {
    helpers::app_with(|settings| {
        settings.insert("url".into(), "https://test-resource.openai.azure.com".into());
    })
}

/// `fakeAzureStoreResponse()`.
fn fake_store_response() -> FakeResponse {
    client::response().json(json!({
        "id": "vs-123",
        "name": "Test Store",
        "status": "completed",
        "file_counts": {"completed": 5, "in_progress": 1, "failed": 0},
    }))
}

#[laravel::test(app = app)]
async fn get_store_sends_request_to_the_v1_endpoint_with_the_api_key_header(_app: Application) {
    let http = client::fake().with(HOST, fake_store_response());

    assert_eq!(Stores::get("vs-123").provider(PROVIDER).await.unwrap().id, "vs-123");

    http.assert_sent(|request| {
        *request.method() == Method::GET
            && request.url() == "https://test-resource.openai.azure.com/openai/v1/vector_stores/vs-123"
            && request.header("api-key") == Some("test-key")
    });
}

#[laravel::test(app = app)]
async fn create_store_sends_request_to_the_v1_endpoint_with_the_api_key_header(_app: Application) {
    let http = client::fake().with(HOST, fake_store_response());

    assert_eq!(Stores::create("Test Store").provider(PROVIDER).await.unwrap().id, "vs-123");

    http.assert_sent(|request| {
        *request.method() == Method::POST
            && request.url() == "https://test-resource.openai.azure.com/openai/v1/vector_stores"
            && request.header("api-key") == Some("test-key")
    });
}

#[laravel::test(app = app)]
async fn file_search_metadata_filters_throw_an_exception(_app: Application) {
    let http = client::fake().with("*", fake_azure_response("result"));

    let search = FileSearch::new(["vs-123"]).r#where([("company", json!("laravel"))]);
    let error = agent().with_tools([Arc::new(search) as Arc<dyn Tool>]).prompt("Search").provider(PROVIDER).await.unwrap_err();

    assert!(
        matches!(&error, Error::InvalidArgument(message) if message == "Azure OpenAI does not support file search metadata filters."),
        "{error:?}"
    );
    http.assert_nothing_sent();
}

#[laravel::test(app = app)]
async fn file_search_without_filters_returns_vector_store_ids(_app: Application) {
    let http = client::fake().with("*", fake_azure_response("result"));

    agent().with_tools([Arc::new(FileSearch::new(["vs-123"])) as Arc<dyn Tool>]).prompt("Search").provider(PROVIDER).await.unwrap();

    let tools = body(&http.sent()[0])["tools"].clone();
    assert_eq!(tools, json!([{"type": "file_search", "vector_store_ids": ["vs-123"]}]));
}

#[laravel::test(app = app)]
async fn remove_file_encodes_the_store_and_document_ids_as_single_path_segments(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"deleted": true})));

    let provider = AiManager::current().text_provider(PROVIDER).unwrap();
    provider.store_gateway().unwrap().remove_file(&provider, "vs-123", "../..").await.unwrap();

    http.assert_sent(|request| {
        *request.method() == Method::DELETE && request.url() == "https://test-resource.openai.azure.com/openai/v1/vector_stores/vs-123/files/..%2F.."
    });
}

#[laravel::test(app = app)]
async fn list_files_sends_request_to_the_v1_endpoint_with_the_api_key_header(_app: Application) {
    let http = client::fake().with(
        HOST,
        client::response().json(json!({
            "object": "list",
            "data": [{"id": "file-1", "object": "vector_store.file", "status": "completed"}],
            "last_id": "file-1",
            "has_more": false,
        })),
    );

    let provider = AiManager::current().text_provider(PROVIDER).unwrap();
    let documents = provider.store_gateway().unwrap().list_files(&provider, "vs-123").await.unwrap();

    assert_eq!(documents.into_iter().map(|d| d.id).collect::<Vec<_>>(), ["file-1"]);
    http.assert_sent(|request| {
        *request.method() == Method::GET
            && request.url() == "https://test-resource.openai.azure.com/openai/v1/vector_stores/vs-123/files?limit=100"
            && request.header("api-key") == Some("test-key")
    });
}

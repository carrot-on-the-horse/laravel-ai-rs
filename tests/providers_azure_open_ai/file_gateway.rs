//! Ported from tests/Feature/Providers/AzureOpenAi/FileGatewayTest.php.
//!
//! PHP's `withProviderOptions()` closure receives a `Lab`; the Rust one receives the provider's
//! driver name.

use laravel::http::Method;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::files::{Document, Files};
use serde_json::json;

use crate::helpers::{self, PROVIDER};

const HOST: &str = "test-resource.openai.azure.com/*";

fn app() -> Application {
    helpers::app_with(|settings| {
        settings.insert("url".into(), "https://test-resource.openai.azure.com".into());
    })
}

fn hello() -> laravel_ai_rs::files::File {
    Document::from_string("Hello, World!", Some("text/plain")).named("hello.txt")
}

#[laravel::test(app = app)]
async fn put_file_uploads_to_the_v1_endpoint_with_the_assistants_purpose(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"id": "file-uploaded123"})));

    let response = hello().put().provider(PROVIDER).await.unwrap();

    assert_eq!(response.id, "file-uploaded123");
    http.assert_sent(|request| {
        *request.method() == Method::POST
            && request.url() == "https://test-resource.openai.azure.com/openai/v1/files"
            && request.header("Content-Type").unwrap_or_default().contains("multipart/form-data")
            && request.data()["purpose"] == "assistants"
            && request.header("api-key") == Some("test-key")
    });
}

#[laravel::test(app = app)]
async fn provider_options_are_resolved_with_the_azure_key_not_openai(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"id": "file-uploaded123"})));

    hello()
        .with_provider_options_using(|provider| match provider {
            "azure" => json!({"purpose": "batch"}),
            "openai" => json!({"purpose": "vision"}),
            _ => json!({}),
        })
        .put()
        .provider(PROVIDER)
        .await
        .unwrap();

    assert_eq!(http.sent()[0].data()["purpose"], "batch");
}

#[laravel::test(app = app)]
async fn delete_file_encodes_the_id_as_a_single_path_segment(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"deleted": true})));

    Files::delete("../vector_stores/vs-123").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| {
        *request.method() == Method::DELETE && request.url() == "https://test-resource.openai.azure.com/openai/v1/files/..%2Fvector_stores%2Fvs-123"
    });
}

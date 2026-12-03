//! Ported from tests/Feature/Providers/OpenAi/FileGatewayTest.php.
//!
//! PHP's `withProviderOptions()` closure receives a `Lab`; the Rust one receives the provider's
//! driver name. PHP's `serialize()` is serde JSON here.

use laravel::http::Method;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::Error;
use laravel_ai_rs::files::{Document, FileResponse, Files};
use serde_json::json;

use crate::common::openai;

const HOST: &str = "api.openai.com/*";

fn hello() -> laravel_ai_rs::files::File {
    Document::from_string("Hello, World!", Some("text/plain")).named("hello.txt")
}

#[laravel::test(app = openai::app)]
async fn get_file_sends_correct_request(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"id": "file-abc123"})));

    let response = Files::get("file-abc123").provider("openai").await.unwrap();

    assert_eq!(response.id, "file-abc123");
    http.assert_sent(|request| {
        *request.method() == Method::GET
            && request.url() == "https://api.openai.com/v1/files/file-abc123"
            && request.header("Authorization") == Some("Bearer test-key")
    });
}

#[laravel::test(app = openai::app)]
async fn put_file_sends_multipart_upload_with_user_data_purpose(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"id": "file-uploaded123"})));

    let response = hello().put().provider("openai").await.unwrap();

    assert_eq!(response.id, "file-uploaded123");
    let request = &http.sent()[0];
    assert_eq!(*request.method(), Method::POST);
    assert_eq!(request.url(), "https://api.openai.com/v1/files");
    assert!(request.header("Content-Type").unwrap_or_default().contains("multipart/form-data"));
    assert_eq!(request.data()["purpose"], "user_data");
    assert_eq!(request.header("Authorization"), Some("Bearer test-key"));
}

#[laravel::test(app = openai::app)]
async fn put_file_allows_overriding_the_purpose_via_provider_options(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"id": "file-uploaded123"})));

    hello().with_provider_options(json!({"purpose": "fine-tune"})).put().provider("openai").await.unwrap();

    let request = &http.sent()[0];
    assert_eq!(*request.method(), Method::POST);
    assert_eq!(request.url(), "https://api.openai.com/v1/files");
    assert_eq!(request.data()["purpose"], "fine-tune");
}

#[laravel::test(app = openai::app)]
async fn put_file_resolves_provider_options_from_a_closure_scoped_to_the_provider(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"id": "file-uploaded123"})));

    hello()
        .with_provider_options_using(|provider| match provider {
            "openai" => json!({"purpose": "assistants"}),
            _ => json!({}),
        })
        .put()
        .provider("openai")
        .await
        .unwrap();

    assert_eq!(http.sent()[0].data()["purpose"], "assistants");
}

#[laravel::test(app = openai::app)]
async fn delete_file_sends_correct_request(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"id": "file-abc123", "deleted": true})));

    Files::delete("file-abc123").provider("openai").await.unwrap();

    http.assert_sent(|request| {
        *request.method() == Method::DELETE
            && request.url() == "https://api.openai.com/v1/files/file-abc123"
            && request.header("Authorization") == Some("Bearer test-key")
    });
}

#[laravel::test(app = openai::app)]
async fn delete_file_encodes_the_id_as_a_single_path_segment(_app: Application) {
    let http = client::fake().with(HOST, client::response().json(json!({"deleted": true})));

    Files::delete("../vector_stores/vs-123").provider("openai").await.unwrap();

    http.assert_sent(|request| {
        *request.method() == Method::DELETE && request.url() == "https://api.openai.com/v1/files/..%2Fvector_stores%2Fvs-123"
    });
}

#[laravel::test(app = openai::app)]
async fn delete_file_rejects_dot_segment_ids(_app: Application) {
    let http = client::fake();

    for file_id in ["", ".", ".."] {
        let result = Files::delete(file_id).provider("openai").await;
        assert!(matches!(result, Err(Error::InvalidArgument(_))), "{file_id:?}: {result:?}");
    }

    http.assert_nothing_sent();
}

#[laravel::test(app = openai::app)]
async fn get_file_preserves_raw_response(_app: Application) {
    let _http = client::fake().with(HOST, client::response().json(json!({"id": "file-abc123", "bytes": 1024})));

    let response = Files::get("file-abc123").provider("openai").await.unwrap();

    assert_eq!(response.raw.expect("the raw response is kept").json()["bytes"], 1024);
}

#[laravel::test(app = openai::app)]
async fn put_file_preserves_raw_response(_app: Application) {
    let _http = client::fake().with(HOST, client::response().json(json!({"id": "file-uploaded123", "bytes": 2048})));

    let response = hello().put().provider("openai").await.unwrap();

    assert_eq!(response.raw.expect("the raw response is kept").json()["bytes"], 2048);
}

#[laravel::test(app = openai::app)]
async fn raw_response_is_excluded_when_serialized(_app: Application) {
    let _http = client::fake().with(HOST, client::response().json(json!({"id": "file-abc123"})));

    let response = Files::get("file-abc123").provider("openai").await.unwrap();
    let unserialized: FileResponse = serde_json::from_str(&serde_json::to_string(&response).unwrap()).unwrap();

    assert_eq!(unserialized.id, "file-abc123");
    assert!(unserialized.raw.is_none());
}

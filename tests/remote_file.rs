//! Ported from tests/Feature/Files/RemoteFileTest.php.
//!
//! PHP's `mimeType()` on a remote file may fetch it; Rust's `mime_type()` never makes a request,
//! so these tests use `resolve_mime_type()`, which does. A failed fetch is an error rather than
//! the error body; PHP's `RequestException` is the status error the fetch returns.

mod common;

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::files::Image;

#[laravel::test(app = common::create)]
async fn mime_type_falls_back_to_the_response_content_type(_app: Application) {
    let _http = client::fake().with("example.com/*", client::response().header("Content-Type", "image/webp; charset=binary").body("bytes"));

    assert_eq!(Image::from_url("https://example.com/photo").resolve_mime_type().await.as_deref(), Some("image/webp"));
}

#[laravel::test(app = common::create)]
async fn mime_type_is_null_when_the_response_declares_none(_app: Application) {
    let _http = client::fake().with("example.com/*", client::response().body("bytes"));

    assert_eq!(Image::from_url("https://example.com/photo").resolve_mime_type().await, None);
}

#[laravel::test(app = common::create)]
async fn declared_mime_type_wins_without_fetching_the_url(_app: Application) {
    let http = client::fake();

    let image = Image::from_url("https://example.com/photo").with_mime_type("image/png");

    assert_eq!(image.resolve_mime_type().await.as_deref(), Some("image/png"));
    assert!(http.sent().is_empty());
}

#[laravel::test(app = common::create)]
async fn a_failed_fetch_throws_instead_of_inlining_the_error_body(_app: Application) {
    let _http = client::fake().with("example.com/*", client::response().status(404).body("Not Found"));

    let error = Image::from_url("https://example.com/missing.png").content().await.unwrap_err();

    assert!(error.to_string().contains("404"), "{error}");
}

#[laravel::test(app = common::create)]
async fn the_remote_url_is_only_fetched_once(_app: Application) {
    let http = client::fake().with("example.com/*", client::response().header("Content-Type", "image/png").body("bytes"));

    let image = Image::from_url("https://example.com/photo.png");

    image.resolve_mime_type().await;
    image.content().await.unwrap();

    assert_eq!(http.sent().len(), 1);
}

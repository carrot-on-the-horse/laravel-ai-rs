//! Ported from tests/Feature/FileToArrayTest.php.

mod common;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::files::{Audio, Document, Image, Video};
use serde_json::{Value, json};

/// A temporary file with some content, removed when dropped (PHP's `tempnam()` + `unlink`).
struct TempFile(std::path::PathBuf);

impl TempFile {
    fn new(prefix: &str) -> Self {
        let path = std::env::temp_dir().join(format!("{prefix}{:016x}", rand::random::<u64>()));
        std::fs::write(&path, "data").unwrap();
        Self(path)
    }

    fn path(&self) -> String {
        self.0.to_string_lossy().into_owned()
    }

    fn basename(&self) -> String {
        self.0.file_name().unwrap().to_string_lossy().into_owned()
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[laravel::test(app = common::create)]
async fn stored_document_toarray_falls_back_to_basename_without_touching_the_disk(_app: Application) {
    let array = Document::from_storage("invoices/invoice-2026-04.pdf", Some("docs")).to_value();

    assert_eq!(
        array,
        json!({
            "type": "stored-document",
            "name": "invoice-2026-04.pdf",
            "path": "invoices/invoice-2026-04.pdf",
            "disk": "docs",
        })
    );
}

#[laravel::test(app = common::create)]
async fn stored_audio_toarray_falls_back_to_basename(_app: Application) {
    let array = Audio::from_storage("clips/hello.mp3", Some("docs")).to_value();

    assert_eq!(array["type"], "stored-audio");
    assert_eq!(array["name"], "hello.mp3");
    assert!(array.get("mime").is_none());
}

#[laravel::test(app = common::create)]
async fn stored_image_toarray_falls_back_to_basename(_app: Application) {
    let array = Image::from_storage("photos/avatar.png", Some("docs")).to_value();

    assert_eq!(array["type"], "stored-image");
    assert_eq!(array["name"], "avatar.png");
    assert!(array.get("mime").is_none());
}

#[laravel::test(app = common::create)]
async fn stored_video_toarray_falls_back_to_basename(_app: Application) {
    let array = Video::from_storage("clips/demo.mp4", Some("docs")).to_value();

    assert_eq!(array["type"], "stored-video");
    assert_eq!(array["name"], "demo.mp4");
    assert!(array.get("mime").is_none());
}

#[test]
fn local_image_toarray_uses_basename_and_the_raw_mime_property() {
    let file = TempFile::new("local-image");

    let array = Image::from_path(file.path()).to_value();

    assert_eq!(array["type"], "local-image");
    assert_eq!(array["name"], file.basename());
    assert_eq!(array["path"], file.path());
    assert_eq!(array["mime"], Value::Null);
}

#[test]
fn local_image_toarray_returns_the_explicitly_set_mime_type() {
    let file = TempFile::new("local-image");

    let array = Image::from_path(file.path()).with_mime_type("image/custom").to_value();

    assert_eq!(array["mime"], "image/custom");
}

#[test]
fn local_video_toarray_uses_basename_and_the_raw_mime_property() {
    let file = TempFile::new("local-video");

    let array = Video::from_path(file.path()).to_value();

    assert_eq!(array["type"], "local-video");
    assert_eq!(array["name"], file.basename());
    assert_eq!(array["path"], file.path());
    assert_eq!(array["mime"], Value::Null);
}

#[test]
fn local_video_toarray_returns_the_explicitly_set_mime_type() {
    let file = TempFile::new("local-video");

    let array = Video::from_path(file.path()).with_mime_type("video/custom").to_value();

    assert_eq!(array["mime"], "video/custom");
}

#[test]
fn base64_document_toarray_reflects_name_and_mime() {
    let array = Document::from_string("hello world", Some("text/plain")).named("greeting.txt").to_value();

    assert_eq!(array["type"], "base64-document");
    assert_eq!(array["name"], "greeting.txt");
    assert_eq!(array["mime"], "text/plain");
}

#[test]
fn base64_video_toarray_reflects_name_and_mime() {
    let array = Video::from_base64(STANDARD.encode("video"), Some("video/mp4")).named("demo.mp4").to_value();

    assert_eq!(array["type"], "base64-video");
    assert_eq!(array["name"], "demo.mp4");
    assert_eq!(array["mime"], "video/mp4");
}

#[laravel::test(app = common::create)]
async fn remote_document_toarray_never_issues_an_http_request(_app: Application) {
    let http = client::fake().prevent_stray_requests();

    let array = Document::from_url("https://example.com/signed/private.pdf").to_value();

    assert_eq!(
        array,
        json!({
            "type": "remote-document",
            "name": "private.pdf",
            "url": "https://example.com/signed/private.pdf",
            "mime": null,
        })
    );
    http.assert_sent_count(0);
}

#[laravel::test(app = common::create)]
async fn remote_image_toarray_returns_the_explicitly_set_mime_type_without_http_calls(_app: Application) {
    let http = client::fake().prevent_stray_requests();

    let array = Image::from_url("https://example.com/avatar.png").with_mime_type("image/png").to_value();

    assert_eq!(array["mime"], "image/png");
    assert_eq!(array["name"], "avatar.png");
    http.assert_sent_count(0);
}

#[laravel::test(app = common::create)]
async fn remote_video_toarray_returns_the_explicitly_set_mime_type_without_http_calls(_app: Application) {
    let http = client::fake().prevent_stray_requests();

    let array = Video::from_url("https://example.com/demo.mp4").with_mime_type("video/mp4").to_value();

    assert_eq!(array["mime"], "video/mp4");
    assert_eq!(array["name"], "demo.mp4");
    http.assert_sent_count(0);
}

#[laravel::test(app = common::create)]
async fn remote_document_toarray_handles_urls_without_a_path_component(_app: Application) {
    let http = client::fake().prevent_stray_requests();

    let array = Document::from_url("https://example.com").to_value();

    assert_eq!(array["name"], "");
    assert_eq!(array["mime"], Value::Null);
    http.assert_sent_count(0);
}

#[test]
fn local_image_toarray_does_not_touch_the_filesystem() {
    let path = format!("/tmp/this-file-definitely-does-not-exist-{:013x}.png", rand::random::<u64>() >> 12);

    let array = Image::from_path(&path).to_value();

    assert_eq!(
        array,
        json!({
            "type": "local-image",
            "name": path.rsplit('/').next().unwrap(),
            "path": path,
            "mime": null,
        })
    );
}

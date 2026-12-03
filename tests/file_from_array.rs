//! Ported from tests/Feature/FileFromArrayTest.php.
//!
//! PHP's `File::fromArray()` and `toArray()` are `File::from_value()` and `File::to_value()`.
//! PHP checks the rehydrated class and its properties; a Rust `File` is the same kind and source
//! with the same name and mime type when it compares equal.

use laravel_ai_rs::Error;
use laravel_ai_rs::files::{Audio, Document, File, Image, Video};
use serde_json::json;

fn attachment_types() -> Vec<(&'static str, File)> {
    vec![
        ("base64-image", Image::from_base64("aGVsbG8=", Some("image/png")).named("hi.png")),
        ("local-image", Image::from_path("/tmp/a.png").with_mime_type("image/png").named("a.png")),
        ("stored-image", Image::from_storage("photos/a.png", Some("local")).named("a.png")),
        ("remote-image", Image::from_url("https://x/y.png").with_mime_type("image/png").named("y.png")),
        ("provider-image", Image::from_id("file_img_1").named("img.png")),
        ("base64-document", Document::from_base64("aGVsbG8=", Some("application/pdf")).named("a.pdf")),
        ("local-document", Document::from_path("/tmp/a.pdf").with_mime_type("application/pdf").named("a.pdf")),
        ("stored-document", Document::from_storage("docs/a.pdf", Some("local")).named("a.pdf")),
        ("remote-document", Document::from_url("https://x/y.pdf").with_mime_type("application/pdf").named("y.pdf")),
        ("provider-document", Document::from_id("file_doc_1").named("doc.pdf")),
        ("s3-document", Document::from_s3("s3://my-bucket/report.pdf", Some("123456789012")).with_mime_type("application/pdf").named("report.pdf")),
        ("base64-audio", Audio::from_base64("aGVsbG8=", Some("audio/mpeg")).named("a.mp3")),
        ("local-audio", Audio::from_path("/tmp/a.mp3").with_mime_type("audio/mpeg").named("a.mp3")),
        ("stored-audio", Audio::from_storage("clips/a.mp3", Some("local")).named("a.mp3")),
        ("remote-audio", Audio::from_url("https://x/y.mp3").with_mime_type("audio/mpeg").named("y.mp3")),
        ("base64-video", Video::from_base64("aGVsbG8=", Some("video/mp4")).named("a.mp4")),
        ("local-video", Video::from_path("/tmp/a.mp4").with_mime_type("video/mp4").named("a.mp4")),
        ("stored-video", Video::from_storage("clips/a.mp4", Some("local")).named("a.mp4")),
        ("remote-video", Video::from_url("https://x/y.mp4").with_mime_type("video/mp4").named("y.mp4")),
    ]
}

#[test]
fn file_fromarray_round_trips_attachment_types() {
    for (name, original) in attachment_types() {
        let array = original.to_value();
        let rehydrated = File::from_value(&array).unwrap().unwrap_or_else(|| panic!("{name} was not rehydrated"));

        assert_eq!(array["type"], name);
        assert_eq!(rehydrated, original, "{name}");
        assert_eq!(rehydrated.name(), original.name(), "{name}");
    }
}

#[test]
fn file_fromarray_returns_null_for_an_unknown_type() {
    assert!(File::from_value(&json!({"type": "video"})).unwrap().is_none());
    assert!(File::from_value(&json!({})).unwrap().is_none());
}

#[test]
fn file_fromarray_throws_for_malformed_known_attachment_types() {
    let cases = [
        ("base64-image", "base64"),
        ("local-image", "path"),
        ("stored-image", "path"),
        ("remote-image", "url"),
        ("provider-image", "id"),
        ("base64-document", "base64"),
        ("local-document", "path"),
        ("stored-document", "path"),
        ("remote-document", "url"),
        ("provider-document", "id"),
        ("s3-document", "url"),
        ("base64-audio", "base64"),
        ("local-audio", "path"),
        ("stored-audio", "path"),
        ("remote-audio", "url"),
        ("base64-video", "base64"),
        ("local-video", "path"),
        ("stored-video", "path"),
        ("remote-video", "url"),
    ];

    for (ty, field) in cases {
        match File::from_value(&json!({"type": ty})) {
            Err(Error::InvalidArgument(message)) => assert!(message.contains(&format!("[{field}] is missing or invalid")), "{ty}: {message}"),
            other => panic!("{ty}: expected an InvalidArgumentException, got {other:?}"),
        }
    }
}

#[test]
fn file_fromarray_restores_the_name_even_when_toarray_emits_null() {
    let rehydrated = File::from_value(&json!({
        "type": "remote-image",
        "url": "https://example.com/x.png",
        "mime": "image/png",
        "name": null,
    }))
    .unwrap()
    .unwrap();

    // Equal to an unnamed remote image: the explicit name stays unset.
    assert_eq!(rehydrated, Image::from_url("https://example.com/x.png").with_mime_type("image/png"));
}

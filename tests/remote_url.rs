//! Ported from tests/Unit/Files/RemoteUrlTest.php.
//!
//! PHP's constructors throw; Rust's constructors are infallible, and `File::validate()` runs
//! the same checks.

use laravel_ai_rs::Error;
use laravel_ai_rs::files::{Audio, Document, File, Image, Video};

fn assert_invalid(file: File, message: &str) {
    match file.validate() {
        Err(Error::InvalidArgument(actual)) => assert_eq!(actual, message),
        other => panic!("expected an InvalidArgument error, got {other:?}"),
    }
}

#[test]
fn remote_document_rejects_empty_url() {
    assert_invalid(Document::from_url(""), "Remote document URL cannot be empty.");
}

#[test]
fn remote_document_rejects_whitespace_only_url() {
    assert_invalid(Document::from_url("  \t\n"), "Remote document URL cannot be empty.");
}

#[test]
fn remote_image_rejects_empty_url() {
    assert_invalid(Image::from_url(""), "Remote image URL cannot be empty.");
}

#[test]
fn remote_image_rejects_whitespace_only_url() {
    assert_invalid(Image::from_url("  \t\n"), "Remote image URL cannot be empty.");
}

#[test]
fn remote_audio_rejects_empty_url() {
    assert_invalid(Audio::from_url(""), "Remote audio URL cannot be empty.");
}

#[test]
fn remote_audio_rejects_whitespace_only_url() {
    assert_invalid(Audio::from_url("  \t\n"), "Remote audio URL cannot be empty.");
}

#[test]
fn remote_video_rejects_empty_url() {
    assert_invalid(Video::from_url(""), "Remote video URL cannot be empty.");
}

#[test]
fn remote_video_rejects_whitespace_only_url() {
    assert_invalid(Video::from_url("  \t\n"), "Remote video URL cannot be empty.");
}

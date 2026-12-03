//! Ported from tests/Unit/Files/VideoPathTest.php.
//!
//! PHP's constructors throw; Rust's constructors are infallible, and `File::validate()` runs
//! the same checks.

use laravel_ai_rs::Error;
use laravel_ai_rs::files::{Video, File};

fn assert_invalid(file: File, message: &str) {
    match file.validate() {
        Err(Error::InvalidArgument(actual)) => assert_eq!(actual, message),
        other => panic!("expected an InvalidArgument error, got {other:?}"),
    }
}

#[test]
fn local_video_rejects_empty_path() {
    assert_invalid(Video::from_path(""), "Video file path cannot be empty.");
}

#[test]
fn local_video_rejects_whitespace_only_path() {
    assert_invalid(Video::from_path("  \t\n"), "Video file path cannot be empty.");
}

#[test]
fn stored_video_rejects_empty_path() {
    assert_invalid(Video::from_storage("", None), "Video file path cannot be empty.");
}

#[test]
fn stored_video_rejects_whitespace_only_path() {
    assert_invalid(Video::from_storage("  \t\n", None), "Video file path cannot be empty.");
}

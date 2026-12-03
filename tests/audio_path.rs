//! Ported from tests/Unit/Files/AudioPathTest.php.
//!
//! PHP's constructors throw; Rust's constructors are infallible, and `File::validate()` runs
//! the same checks.

use laravel_ai_rs::Error;
use laravel_ai_rs::files::{Audio, File};

fn assert_invalid(file: File, message: &str) {
    match file.validate() {
        Err(Error::InvalidArgument(actual)) => assert_eq!(actual, message),
        other => panic!("expected an InvalidArgument error, got {other:?}"),
    }
}

#[test]
fn local_audio_rejects_empty_path() {
    assert_invalid(Audio::from_path(""), "Audio file path cannot be empty.");
}

#[test]
fn local_audio_rejects_whitespace_only_path() {
    assert_invalid(Audio::from_path("  \t\n"), "Audio file path cannot be empty.");
}

#[test]
fn stored_audio_rejects_empty_path() {
    assert_invalid(Audio::from_storage("", None), "Audio file path cannot be empty.");
}

#[test]
fn stored_audio_rejects_whitespace_only_path() {
    assert_invalid(Audio::from_storage("  \t\n", None), "Audio file path cannot be empty.");
}

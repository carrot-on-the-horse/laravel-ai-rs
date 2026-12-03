//! Ported from tests/Unit/Files/ImagePathTest.php.
//!
//! PHP's constructors throw; Rust's constructors are infallible, and `File::validate()` runs
//! the same checks.

use laravel_ai_rs::Error;
use laravel_ai_rs::files::{Image, File};

fn assert_invalid(file: File, message: &str) {
    match file.validate() {
        Err(Error::InvalidArgument(actual)) => assert_eq!(actual, message),
        other => panic!("expected an InvalidArgument error, got {other:?}"),
    }
}

#[test]
fn local_image_rejects_empty_path() {
    assert_invalid(Image::from_path(""), "Image file path cannot be empty.");
}

#[test]
fn local_image_rejects_whitespace_only_path() {
    assert_invalid(Image::from_path("  \t\n"), "Image file path cannot be empty.");
}

#[test]
fn stored_image_rejects_empty_path() {
    assert_invalid(Image::from_storage("", None), "Image file path cannot be empty.");
}

#[test]
fn stored_image_rejects_whitespace_only_path() {
    assert_invalid(Image::from_storage("  \t\n", None), "Image file path cannot be empty.");
}

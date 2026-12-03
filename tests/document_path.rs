//! Ported from tests/Unit/Files/DocumentPathTest.php.
//!
//! PHP's constructors throw; Rust's constructors are infallible, and `File::validate()` runs
//! the same checks.

use laravel_ai_rs::Error;
use laravel_ai_rs::files::{Document, File};

fn assert_invalid(file: File, message: &str) {
    match file.validate() {
        Err(Error::InvalidArgument(actual)) => assert_eq!(actual, message),
        other => panic!("expected an InvalidArgument error, got {other:?}"),
    }
}

#[test]
fn local_document_rejects_empty_path() {
    assert_invalid(Document::from_path(""), "Document file path cannot be empty.");
}

#[test]
fn local_document_rejects_whitespace_only_path() {
    assert_invalid(Document::from_path("  \t\n"), "Document file path cannot be empty.");
}

#[test]
fn stored_document_rejects_empty_path() {
    assert_invalid(Document::from_storage("", None), "Document file path cannot be empty.");
}

#[test]
fn stored_document_rejects_whitespace_only_path() {
    assert_invalid(Document::from_storage("  \t\n", None), "Document file path cannot be empty.");
}

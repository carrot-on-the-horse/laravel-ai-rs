//! Ported from tests/Unit/Files/Base64DocumentTest.php.
//!
//! PHP's constructor throws; Rust's constructor is infallible, and `File::validate()` runs the
//! same check.

use laravel_ai_rs::Error;
use laravel_ai_rs::files::{Document, File};

fn assert_invalid(file: File, message: &str) {
    match file.validate() {
        Err(Error::InvalidArgument(actual)) => assert_eq!(actual, message),
        other => panic!("expected an InvalidArgument error, got {other:?}"),
    }
}

#[test]
fn base64_document_rejects_empty_content() {
    assert_invalid(Document::from_base64("", None), "Base64 document content cannot be empty.");
}

//! Ported from tests/Unit/Files/LocalDocumentTest.php.
//!
//! Skipped: "a document created from an upload can be serialized". PHP round-trips the whole
//! object through `serialize()`/`unserialize()`, provider options included. Rust has no
//! equivalent object serialization: a `File` serializes to its provider-facing array, which
//! leaves out provider options, so there is nothing to round-trip.

//! Ported from tests/Unit/Responses/Data/StructuredStepTest.php.
//!
//! Skipped: "structured step stores structured data", "structured step to array includes
//! structured data" and "structured step jsonSerialize includes structured data". Rust has no
//! `StructuredStep`: every step is a `Step`, and the decoded structured output lives on the
//! agent response, so there is no structured step to construct.

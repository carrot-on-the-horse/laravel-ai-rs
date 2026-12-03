//! Ported from tests/Feature/Providers/OpenAiCompatible, one module per PHP test file.

#[path = "../common/mod.rs"]
mod common;

mod helpers;

mod classification;
mod embeddings;
mod open_ai_compatible;
mod reasoning;
mod transcription;

//! Ported from tests/Feature/Providers/OpenRouter, one module per PHP test file.

#[path = "../common/mod.rs"]
mod common;

mod helpers;

mod agent_fake;
mod audio;
mod base_url;
mod classification;
mod embeddings;
mod error_handling;
mod file_gateway;
mod image_generation;
mod message_mapping;
mod prompt_cache;
mod provider_options;
mod raw_response;
mod reasoning;
mod request_mapping;
mod reranking;
mod streaming;
mod tool_call_loop;
mod tool_mapping;
mod transcription;

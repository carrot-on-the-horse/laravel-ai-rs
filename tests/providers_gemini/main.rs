//! Ported from tests/Feature/Providers/Gemini, one module per PHP test file.

#[path = "../common/mod.rs"]
mod common;

mod agent_fake;
mod classification;
mod audio;
mod error_handling;
mod file_gateway;
mod image_generation;
mod base_url;
mod embedding;
mod provider_options;
mod provider_tool_calls;
mod raw_response;
mod reasoning;
mod store_gateway;
mod request_mapping;
mod message_mapping;
mod streaming;
mod tool_call_loop;
mod tool_mapping;
mod transcription;

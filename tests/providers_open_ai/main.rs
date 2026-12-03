//! Ported from tests/Feature/Providers/OpenAi, one module per PHP test file.

#[path = "../common/mod.rs"]
mod common;

mod agent_fake;
mod audio;
mod base_url;
mod classification;
mod embedding;
mod encrypted_reasoning;
mod error_handling;
mod file_gateway;
mod image_edit;
mod image_generation;
mod message_mapping;
mod provider_options;
mod provider_tool_calls;
mod raw_response;
mod reasoning;
mod streaming;
mod request_mapping;
mod store_gateway;
mod tool_call_loop;
mod tool_mapping;
mod tool_search;
mod transcription;

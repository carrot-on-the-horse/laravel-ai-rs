//! Ported from tests/Feature/Providers/AzureOpenAi, one module per PHP test file.

#[path = "../common/mod.rs"]
mod common;

mod helpers;

mod agent_fake;
mod base_url;
mod embedding;
mod error_handling;
mod file_gateway;
mod image_generation;
mod message_mapping;
mod provider_options;
mod reasoning;
mod request_mapping;
mod store_gateway;
mod streaming;
mod tool_call_loop;
mod tool_mapping;

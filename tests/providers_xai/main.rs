//! Ported from tests/Feature/Providers/Xai, one module per PHP test file.

#[path = "../common/mod.rs"]
mod common;

mod helpers;

mod agent_fake;
mod base_url;
mod error_handling;
mod image_generation;
mod message_mapping;
mod provider_options;
mod provider_tool_calls;
mod raw_response;
mod reasoning;
mod request_mapping;
mod streaming;
mod tool_call_loop;
mod tool_mapping;

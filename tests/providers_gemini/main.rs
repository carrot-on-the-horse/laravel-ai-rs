//! Ported from tests/Feature/Providers/Gemini, one module per PHP test file.

#[path = "../common/mod.rs"]
mod common;

mod agent_fake;
mod base_url;
mod provider_tool_calls;
mod raw_response;
mod reasoning;
mod request_mapping;
mod message_mapping;
mod tool_mapping;

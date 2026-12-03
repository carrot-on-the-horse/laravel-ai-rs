//! Ported from tests/Feature/Providers/Anthropic, one module per PHP test file.

#[path = "../common/mod.rs"]
mod common;

mod agent_fake;
mod base_url;
mod error_handling;
mod file_gateway;
mod prompt_cache;
mod provider_options;
mod provider_tool_calls;
mod message_mapping;
mod on_demand_provider;
mod raw_response;
mod reasoning;
mod request_mapping;
mod streaming;
mod tool_call_loop;
mod tool_approval_guard;
mod tool_mapping;
mod tool_search;

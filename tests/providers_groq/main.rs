//! Ported from tests/Feature/Providers/Groq, one module per PHP test file.

#[path = "../common/mod.rs"]
mod common;

mod helpers;

mod agent_fake;
mod base_url;
mod error_handling;
mod message_mapping;
mod provider_options;
mod raw_response;
mod reasoning;
mod request_mapping;
mod streaming;
mod tool_call_loop;
mod tool_mapping;
mod transcription;

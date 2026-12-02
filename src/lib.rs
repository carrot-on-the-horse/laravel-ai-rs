//! A test-first port of the Laravel AI SDK to Laravel for Rust.

pub mod agent;
pub mod anonymous_agent;
pub mod approvals;
pub mod config;
mod drivers;
pub mod embeddings;
pub mod error;
pub mod files;
pub mod gateway;
pub mod json_schema;
pub mod lab;
pub mod manager;
pub mod messages;
pub mod object_schema;
pub mod prompt;
pub mod promptable;
pub mod provider_options;
pub mod provider_tools;
pub mod providers;
pub mod responses;
pub mod schema;
pub mod streaming;
mod service_provider;
pub mod support;
pub mod testing;
pub mod tool;
pub mod tool_choice;

pub use agent::Agent;
pub use anonymous_agent::{AnonymousAgent, agent};
pub use embeddings::Embeddings;
pub use error::Error;
pub use lab::Lab;
pub use promptable::Promptable;
pub use service_provider::AiServiceProvider;
pub use tool::{Tool, ToolError, ToolRequest};
pub use tool_choice::ToolChoice;

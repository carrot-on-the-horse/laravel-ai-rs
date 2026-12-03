//! A test-first port of the Laravel AI SDK to Laravel for Rust.

#[cfg(not(any(feature = "database-postgres", feature = "database-mysql", feature = "database-sqlite")))]
compile_error!("laravel-ai-rs needs a database driver: enable `database-postgres`, `database-mysql` or `database-sqlite`.");

pub mod agent;
pub mod anonymous_agent;
pub mod approvals;
pub mod classification;
pub mod config;
pub mod conversations;
mod drivers;
pub mod audio;
pub mod embeddings;
pub mod error;
pub mod files;
pub mod image;
pub mod gateway;
pub mod json_schema;
pub mod lab;
pub mod events;
pub mod manager;
pub mod middleware;
pub mod messages;
pub mod object_schema;
pub mod prompt;
pub mod promptable;
pub mod provider_options;
pub mod provider_tools;
pub mod providers;
pub mod queued;
pub mod reranking;
pub mod responses;
pub mod schema;
pub mod stores;
pub mod streaming;
mod service_provider;
pub mod support;
pub mod testing;
pub mod tool;
pub mod transcription;
pub mod tool_choice;

pub use agent::{Agent, AgentExt};
pub use anonymous_agent::{AnonymousAgent, agent};
pub use audio::Audio;
pub use classification::Classification;
pub use embeddings::Embeddings;
pub use reranking::Reranking;
pub use stores::Stores;
pub use transcription::Transcription;
pub use error::Error;
pub use image::Image;
pub use lab::Lab;
pub use promptable::{AgentInput, Promptable};
pub use service_provider::AiServiceProvider;
pub use tool::{AgentTool, Tool, ToolApprovalExt, ToolError, ToolRequest};
pub use tool_choice::ToolChoice;

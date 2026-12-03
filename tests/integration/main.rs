//! Live tests ported from tests/Integration: opt-in runs against the real providers.
//!
//! Every test is `#[ignore]` and also returns early unless `AI_LIVE=1`, so `cargo test` makes
//! no network calls. See docs/live-tests.md for the variables and the command.

#[path = "../common/mod.rs"]
mod common;
mod live;

mod agent;
mod agent_fake_isolation;
mod agent_reasoning;
mod ai_provider_enum;
mod audio;
mod classification;
mod code_execution;
mod embeddings;
mod file;
mod image;
mod mcp_client;
mod multi_agent;
mod reranking;
mod store;
mod tool_approval_resume_order;
mod tool_search;

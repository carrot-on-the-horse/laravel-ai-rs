//! Ready-made tools (PHP's `Laravel\Ai\Tools`).

pub mod filesystem;
pub mod mcp;

pub use filesystem::FileStorage;
pub use mcp::{McpServerTool, McpTool};

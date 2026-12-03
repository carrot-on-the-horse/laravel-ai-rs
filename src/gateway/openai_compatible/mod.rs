//! OpenAI-compatible Chat Completions APIs (PHP's `Laravel\Ai\Gateway\OpenAiCompatible`).
//!
//! [`chat`] holds the Chat Completions concerns that the DeepSeek, Groq, xAI, Azure and
//! OpenAI-compatible gateways share.

pub(crate) mod chat;
pub(crate) mod chat_stream;
mod classification;
mod gateway;

pub use classification::OpenAiCompatibleClassificationGateway;
pub use gateway::OpenAiCompatibleGateway;

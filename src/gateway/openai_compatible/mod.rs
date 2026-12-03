//! OpenAI-compatible Chat Completions APIs (PHP's `Laravel\Ai\Gateway\OpenAiCompatible`).
//!
//! [`chat`] holds the Chat Completions concerns that the DeepSeek, Groq, xAI, Azure and
//! OpenAI-compatible gateways share.

pub(crate) mod chat;
pub(crate) mod chat_stream;
mod gateway;

pub use crate::gateway::openai::OpenAiCompatibleClassificationGateway;
pub use gateway::OpenAiCompatibleGateway;

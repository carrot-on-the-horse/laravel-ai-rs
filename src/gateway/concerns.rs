//! PHP's shared gateway concerns (`Laravel\Ai\Gateway\Concerns`): failover error handling and
//! schema instructions for providers without native structured output.

pub use super::http::{FailoverErrors, with_error_handling};
pub use super::openai_compatible::chat::compose_instructions;

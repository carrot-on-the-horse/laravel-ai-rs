//! PHP's shared gateway concerns (`Laravel\Ai\Gateway\Concerns`): failover error handling and
//! schema instructions for providers without native structured output.

pub use super::http::{FailoverErrors, create_client, with_error_handling};
pub use super::openai_compatible::chat::compose_instructions;
/// PHP's `MapsChatCompletionTools::mapTool()`: a chat completions function definition.
pub use super::openai_compatible::chat::map_tool as map_chat_completion_tool;

/// PHP's `JoinsReasoning::joinReasoning()`: the blocks that hold text, separated by a blank line.
pub fn join_reasoning<'a>(blocks: impl IntoIterator<Item = &'a str>) -> String {
    super::text_loop::join_reasoning(blocks)
}

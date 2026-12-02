//! Helpers for streamed responses (OpenAiHelpers::collectStreamEvents, toolInputEvents).

use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::{Agent, Error, Promptable};
use serde_json::{Value, json};

/// Stream "Hello" to the agent on the given provider and collect every event.
pub async fn collect_stream_events(agent: impl Agent, provider: &str) -> Result<Vec<StreamEvent>, Error> {
    let mut response = agent.stream("Hello").provider(provider).await?;
    response.collect_events().await
}

/// `toolInputEvents()`: the tool input lifecycle of a stream, as tuples.
pub fn tool_input_events(events: &[StreamEvent]) -> Vec<Value> {
    events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::ToolInputStart(e) => Some(json!(["start", e.tool_id, e.tool_name])),
            StreamEvent::ToolInputDelta(e) => Some(json!(["delta", e.tool_id, e.delta])),
            StreamEvent::ToolInputError(e) => Some(json!(["error", e.tool_id, e.input])),
            StreamEvent::ToolCall(e) => Some(json!(["call", e.tool_call.id, e.tool_call.arguments])),
            _ => None,
        })
        .collect()
}

/// The first event of the given kind.
pub fn first<'a>(events: &'a [StreamEvent], kind: &str) -> &'a StreamEvent {
    events.iter().find(|e| e.kind() == kind).unwrap_or_else(|| panic!("no {kind} event"))
}

pub fn of_kind<'a>(events: &'a [StreamEvent], kind: &str) -> Vec<&'a StreamEvent> {
    events.iter().filter(|e| e.kind() == kind).collect()
}

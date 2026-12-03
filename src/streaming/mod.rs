//! Streaming: events, the step stream gateways produce, and the response an agent's
//! `stream()` returns.

pub mod broadcast;
pub mod events;
pub mod protocols;
pub(crate) mod response;
pub(crate) mod sse;

pub use broadcast::{IntoChannels, WithoutBroadcasting};
pub use events::StreamEvent;
pub use protocols::{AgentUserInteractionProtocol, StreamProtocol, VercelDataProtocol};
pub use response::{StreamableAgentResponse, StreamedAgentResponse};

use crate::gateway::StepResponse;

/// What a gateway's step stream yields: events as they arrive, then how the step ended.
#[derive(Debug, Clone)]
pub enum StepItem {
    Event(StreamEvent),
    /// The step streamed its events and finished with this response, or ended without one.
    Finished(Option<StepResponse>),
    /// The gateway does not stream; the loop describes this response with events itself.
    Unstreamed(StepResponse),
}

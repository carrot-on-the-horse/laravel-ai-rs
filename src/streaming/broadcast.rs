//! Broadcasting stream events (PHP's `StreamEvent::broadcast()` and the
//! `#[WithoutBroadcasting]` attribute).

use laravel::broadcast::{Channel, ChannelKind};
use serde::{Deserialize, Serialize};

use super::events::StreamEvent;
use crate::Error;

/// The names [`WithoutBroadcasting`] takes: one per stream event type.
pub const EVENT_NAMES: [&str; 17] = [
    "stream_start",
    "stream_end",
    "text_start",
    "text_delta",
    "text_end",
    "reasoning_start",
    "reasoning_delta",
    "reasoning_end",
    "tool_input_start",
    "tool_input_delta",
    "tool_input_error",
    "tool_call",
    "tool_result",
    "tool_approval_request",
    "citation",
    "provider_tool_event",
    "error",
];

impl StreamEvent {
    /// The event's type name, as [`WithoutBroadcasting`] lists it (PHP's event class). Unlike
    /// [`kind`](Self::kind), it doesn't vary with a provider tool event's or an error's own type.
    pub fn event_name(&self) -> &'static str {
        match self {
            StreamEvent::StreamStart(_) => "stream_start",
            StreamEvent::StreamEnd(_) => "stream_end",
            StreamEvent::TextStart(_) => "text_start",
            StreamEvent::TextDelta(_) => "text_delta",
            StreamEvent::TextEnd(_) => "text_end",
            StreamEvent::ReasoningStart(_) => "reasoning_start",
            StreamEvent::ReasoningDelta(_) => "reasoning_delta",
            StreamEvent::ReasoningEnd(_) => "reasoning_end",
            StreamEvent::ToolInputStart(_) => "tool_input_start",
            StreamEvent::ToolInputDelta(_) => "tool_input_delta",
            StreamEvent::ToolInputError(_) => "tool_input_error",
            StreamEvent::ToolCall(_) => "tool_call",
            StreamEvent::ToolResult(_) => "tool_result",
            StreamEvent::ToolApprovalRequest(_) => "tool_approval_request",
            StreamEvent::Citation(_) => "citation",
            StreamEvent::ProviderToolEvent(_) => "provider_tool_event",
            StreamEvent::Error(_) => "error",
        }
    }

    /// The name the event is broadcast under: its type, except that an error other than
    /// `stream_failed` is broadcast as `error`.
    pub fn broadcast_as(&self) -> &str {
        match self {
            StreamEvent::Error(e) if e.kind != "stream_failed" => "error",
            _ => self.kind(),
        }
    }

    /// Send the event to each channel, through a queued delivery job (PHP's `broadcast()`).
    ///
    /// Each channel gets its own message. Unlike PHP, which reports a failed publish and carries
    /// on, this returns the error: the SDK's own broadcasts report it and carry on.
    pub async fn broadcast(&self, channels: &[Channel]) -> Result<(), Error> {
        self.send(channels, false).await
    }

    /// Publish the event to each channel right away (PHP's `broadcastNow()`).
    pub async fn broadcast_now(&self, channels: &[Channel]) -> Result<(), Error> {
        self.send(channels, true).await
    }

    async fn send(&self, channels: &[Channel], now: bool) -> Result<(), Error> {
        let payload = self.to_value();
        for channel in channels {
            let pending = match channel.kind() {
                ChannelKind::Public => laravel::broadcast::public(channel.name()),
                ChannelKind::Private => laravel::broadcast::private(channel.name()),
                ChannelKind::Presence => laravel::broadcast::presence(channel.name()),
            };
            if now {
                pending.send_now(self.broadcast_as(), &payload).await?;
            } else {
                pending.send(self.broadcast_as(), &payload).await?;
            }
        }
        Ok(())
    }

    /// Broadcast the event, reporting a failure instead of returning it, so that one failed
    /// frame doesn't end the stream.
    pub(crate) async fn broadcast_or_report(&self, channels: &[Channel], now: bool) {
        if let Err(error) = self.send(channels, now).await {
            laravel::report(error);
        }
    }
}

/// The stream event types an agent doesn't broadcast (PHP's `#[WithoutBroadcasting]`). Its
/// stream still holds them, so its response is complete.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WithoutBroadcasting {
    pub events: Vec<String>,
}

impl WithoutBroadcasting {
    /// Fails for a name that isn't one of [`EVENT_NAMES`].
    pub fn new<S: Into<String>>(events: impl IntoIterator<Item = S>) -> Result<Self, Error> {
        let events: Vec<String> = events.into_iter().map(Into::into).collect();
        if let Some(event) = events.iter().find(|e| !EVENT_NAMES.contains(&e.as_str())) {
            return Err(Error::invalid(format!("[{event}] is not a valid stream event to exclude from broadcasting.")));
        }
        Ok(Self { events })
    }

    /// Whether `event` is one of the withheld types.
    pub fn excludes(events: &[String], event: &StreamEvent) -> bool {
        events.iter().any(|e| e == event.event_name())
    }

    /// The types `agent` withholds; none without an agent.
    pub fn events_for(agent: Option<&dyn crate::Agent>) -> Vec<String> {
        agent.and_then(crate::Agent::without_broadcasting).map(|w| w.events).unwrap_or_default()
    }
}

/// The channel or channels to broadcast on.
pub trait IntoChannels {
    fn into_channels(self) -> Vec<Channel>;
}

impl IntoChannels for Channel {
    fn into_channels(self) -> Vec<Channel> {
        vec![self]
    }
}

impl IntoChannels for Vec<Channel> {
    fn into_channels(self) -> Vec<Channel> {
        self
    }
}

impl<const N: usize> IntoChannels for [Channel; N] {
    fn into_channels(self) -> Vec<Channel> {
        self.into()
    }
}

impl IntoChannels for &[Channel] {
    fn into_channels(self) -> Vec<Channel> {
        self.to_vec()
    }
}

/// A channel as a queued job stores it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct StoredChannel {
    kind: String,
    name: String,
}

impl StoredChannel {
    pub(crate) fn from_channel(channel: &Channel) -> Self {
        let kind = match channel.kind() {
            ChannelKind::Public => "public",
            ChannelKind::Private => "private",
            ChannelKind::Presence => "presence",
        };
        Self { kind: kind.into(), name: channel.name().into() }
    }

    pub(crate) fn channel(&self) -> Result<Channel, Error> {
        Ok(match self.kind.as_str() {
            "private" => Channel::private(&self.name)?,
            "presence" => Channel::presence(&self.name)?,
            _ => Channel::public(&self.name)?,
        })
    }
}

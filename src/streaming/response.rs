//! PHP's `StreamableAgentResponse` and `StreamedAgentResponse`.

use std::pin::Pin;
use std::task::{Context, Poll};

use laravel::stream::{BoxStream, Stream, StreamExt};

use super::events::{self, StreamEvent};
use crate::responses::data::{Meta, Step, TextUsage, UrlCitation};
use crate::responses::{AgentResponse, TextResponse};
use crate::Error;

/// A completed stream, as an agent response built from its events.
#[derive(Debug, Clone)]
pub struct StreamedAgentResponse {
    pub response: AgentResponse,
    pub events: Vec<StreamEvent>,
}

impl std::ops::Deref for StreamedAgentResponse {
    type Target = AgentResponse;

    fn deref(&self) -> &AgentResponse {
        &self.response
    }
}

impl StreamedAgentResponse {
    pub fn new(invocation_id: impl Into<String>, events: Vec<StreamEvent>, meta: Meta) -> Self {
        let mut meta = meta;
        // A streamed run only ever sees its citations as events, not on the parsed body...
        meta.citations = events::combine_citations(&events);

        let tool_calls = events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::ToolCall(c) => Some(c.tool_call.clone()),
                _ => None,
            })
            .collect();
        let tool_results = events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::ToolResult(r) if !r.preliminary => Some(r.tool_result.clone()),
                _ => None,
            })
            .collect();
        let pending = events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::ToolApprovalRequest(r) => Some(r.pending_approvals.clone()),
                _ => None,
            })
            .flatten()
            .collect();
        let steps: Vec<Step> = events
            .iter()
            .rev()
            .find_map(|e| match e {
                StreamEvent::StreamEnd(end) => Some(end.steps.clone()),
                StreamEvent::ToolApprovalRequest(r) => Some(r.steps.clone()),
                _ => None,
            })
            .unwrap_or_default();

        let response = TextResponse::new(events::combine_text(&events), events::combine_usage(&events), meta)
            .with_tool_calls_and_results(tool_calls, tool_results)
            .with_reasoning(events::combine_reasoning(&events))
            .with_pending_approvals(pending)
            .with_steps(steps);

        Self { response: AgentResponse::new(invocation_id, response), events }
    }
}

type ThenCallback = Box<dyn FnOnce(&mut StreamedAgentResponse) + Send>;
type CatchCallback = Box<dyn FnOnce(&Error) + Send>;

/// The response of `agent.stream(..)`: a stream of events that, once read to the end, also
/// holds the combined text, reasoning and usage.
pub struct StreamableAgentResponse {
    pub invocation_id: String,
    /// The conversation the stream is remembered in, for remembering agents.
    pub conversation_id: Option<String>,
    /// Who the conversation belongs to (PHP's `conversationUser`).
    pub conversation_participant: Option<crate::conversations::Participant>,
    /// The rows a remembered stream wrote, once it has been read to its end.
    pub user_message_id: Option<String>,
    pub assistant_message_id: Option<String>,
    pub events: Vec<StreamEvent>,
    pub text: Option<String>,
    pub reasoning: String,
    pub usage: Option<TextUsage>,
    pub citations: Vec<UrlCitation>,
    pub meta: Meta,
    inner: Option<BoxStream<'static, Result<StreamEvent, Error>>>,
    then_callbacks: Vec<ThenCallback>,
    catch_callbacks: Vec<CatchCallback>,
    streamed: Option<StreamedAgentResponse>,
    has_yielded: bool,
    stored: StoredTurn,
}

/// Where a remembered stream reports the rows it wrote, from inside the stream.
#[derive(Debug, Clone, Default)]
pub(crate) struct StoredTurn(std::sync::Arc<std::sync::Mutex<Option<StoredIds>>>);

#[derive(Debug, Clone, Default)]
pub(crate) struct StoredIds {
    pub conversation_id: Option<String>,
    pub participant: Option<crate::conversations::Participant>,
    pub user_message_id: Option<String>,
    pub assistant_message_id: Option<String>,
}

impl StoredTurn {
    pub(crate) fn set(&self, ids: StoredIds) {
        *self.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(ids);
    }

    fn take(&self) -> Option<StoredIds> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
}

impl std::fmt::Debug for StreamableAgentResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StreamableAgentResponse")
            .field("invocation_id", &self.invocation_id)
            .field("events", &self.events.len())
            .field("text", &self.text)
            .finish_non_exhaustive()
    }
}

impl StreamableAgentResponse {
    pub fn new(invocation_id: impl Into<String>, events: BoxStream<'static, Result<StreamEvent, Error>>, meta: Meta) -> Self {
        Self {
            invocation_id: invocation_id.into(),
            conversation_id: None,
            conversation_participant: None,
            user_message_id: None,
            assistant_message_id: None,
            events: Vec::new(),
            text: None,
            reasoning: String::new(),
            usage: None,
            citations: Vec::new(),
            meta,
            inner: Some(events),
            then_callbacks: Vec::new(),
            catch_callbacks: Vec::new(),
            streamed: None,
            has_yielded: false,
            stored: StoredTurn::default(),
        }
    }

    /// Read the rows a remembered stream stored from `stored` once the stream completes.
    pub(crate) fn with_stored_turn(mut self, stored: StoredTurn) -> Self {
        self.stored = stored;
        self
    }

    /// Run a callback once the stream completes (at once, if it already has). The conversation
    /// the callback places the response in is reported on this response too.
    pub fn then(mut self, callback: impl FnOnce(&mut StreamedAgentResponse) + Send + 'static) -> Self {
        match self.streamed.take() {
            Some(mut streamed) => {
                callback(&mut streamed);
                self.sync_conversation(&streamed);
                self.streamed = Some(streamed);
            }
            None => self.then_callbacks.push(Box::new(callback)),
        }
        self
    }

    /// Say which conversation the stream belongs to (PHP's `withinConversation()`).
    pub fn within_conversation(mut self, conversation_id: impl Into<String>, participant: Option<crate::conversations::Participant>) -> Self {
        self.conversation_id = Some(conversation_id.into());
        self.conversation_participant = participant;
        self
    }

    fn sync_conversation(&mut self, streamed: &StreamedAgentResponse) {
        self.conversation_id = streamed.response.conversation_id.clone();
        self.conversation_participant = streamed.response.conversation_participant.clone();
        self.user_message_id = streamed.response.user_message_id.clone();
        self.assistant_message_id = streamed.response.assistant_message_id.clone();
    }

    /// Run a callback when the stream fails.
    pub fn catch(mut self, callback: impl FnOnce(&Error) + Send + 'static) -> Self {
        self.catch_callbacks.push(Box::new(callback));
        self
    }

    /// Read the stream to its end, calling the callback with each event; returning `false`
    /// stops early.
    pub async fn each(&mut self, mut callback: impl FnMut(&StreamEvent) -> bool) -> Result<(), Error> {
        while let Some(event) = self.next().await {
            if !callback(&event?) {
                break;
            }
        }
        Ok(())
    }

    /// Read the stream to its end and return every event.
    pub async fn collect_events(&mut self) -> Result<Vec<StreamEvent>, Error> {
        while let Some(event) = self.next().await {
            event?;
        }
        Ok(self.events.clone())
    }

    /// The completed response, once the stream has been read to its end.
    pub fn streamed(&self) -> Option<&StreamedAgentResponse> {
        self.streamed.as_ref()
    }

    /// Whether at least one event has reached a consumer.
    pub fn has_yielded(&self) -> bool {
        self.has_yielded
    }

    fn complete(&mut self) {
        self.text = Some(events::combine_text(&self.events));
        self.reasoning = events::combine_reasoning(&self.events);
        self.citations = events::combine_citations(&self.events);
        self.usage = Some(events::combine_usage(&self.events));
        if let Some(StreamEvent::StreamStart(start)) = self.events.iter().rev().find(|e| matches!(e, StreamEvent::StreamStart(_))) {
            self.meta.model = Some(start.model.clone());
        }
        let mut streamed = StreamedAgentResponse::new(self.invocation_id.clone(), self.events.clone(), self.meta.clone());
        streamed.response.conversation_id = self.conversation_id.clone();
        streamed.response.conversation_participant = self.conversation_participant.clone();
        // A remembered stream knows, once it ends, whether and where it was stored...
        if let Some(stored) = self.stored.take() {
            streamed.response.conversation_id = stored.conversation_id;
            streamed.response.conversation_participant = stored.participant;
            streamed.response.user_message_id = stored.user_message_id;
            streamed.response.assistant_message_id = stored.assistant_message_id;
        }
        for callback in std::mem::take(&mut self.then_callbacks) {
            callback(&mut streamed);
        }
        self.sync_conversation(&streamed);
        self.streamed = Some(streamed);
    }
}

impl Stream for StreamableAgentResponse {
    type Item = Result<StreamEvent, Error>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let Some(inner) = this.inner.as_mut() else { return Poll::Ready(None) };
        match inner.poll_next_unpin(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Some(Ok(event))) => {
                this.events.push(event.clone());
                this.has_yielded = true;
                Poll::Ready(Some(Ok(event)))
            }
            Poll::Ready(Some(Err(error))) => {
                this.inner = None;
                for callback in std::mem::take(&mut this.catch_callbacks) {
                    callback(&error);
                }
                Poll::Ready(Some(Err(error)))
            }
            Poll::Ready(None) => {
                this.inner = None;
                this.complete();
                Poll::Ready(None)
            }
        }
    }
}

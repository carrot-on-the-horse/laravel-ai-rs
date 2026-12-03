//! PHP's `Promptable` trait: prompting an agent, and faking it in tests.

use std::any::TypeId;
use std::future::{Future, IntoFuture};
use std::pin::Pin;
use std::sync::Arc;

use laravel::stream::{BoxStream, StreamExt, try_stream};

use crate::agent::{Agent, ProviderSelection};
use crate::files::Attachment;
use crate::gateway::fake::{FakeResponses, FakeTextGateway};
use crate::approvals::Decisions;
use crate::gateway::approvals::{ApprovalRecorder, Resume, paused_for_approval, validate_approval};
use crate::gateway::text_loop::{LoopInput, TextGenerationLoop};
use crate::gateway::TextGenerationOptions;
use crate::manager::AiManager;
use crate::messages::{Message, UserMessage};
use crate::prompt::AgentPrompt;
use crate::providers::Provider;
use crate::responses::AgentResponse;
use crate::responses::data::Meta;
use crate::conversations::remember::Remembering;
use crate::queued::{BroadcastAgent, InvokeAgent, PendingAgentBroadcast, QueuedAgentPrompt, QueuedAgentResponse};
use crate::streaming::{IntoChannels, StreamEvent, StreamableAgentResponse, StreamedAgentResponse};
use crate::Error;

/// Methods every [`Agent`] gets: `prompt`, and `fake` with its assertions.
pub trait Promptable: Agent + Sized {
    /// Prompt the agent. Await the returned builder to send it.
    ///
    /// Pass [`Decisions`] instead of text to resume a run paused for tool approvals.
    fn prompt(self, prompt: impl Into<PromptInput>) -> PendingAgentPrompt {
        PendingAgentPrompt::from_input(Arc::new(self), prompt.into())
    }

    /// Stream the agent's response. Await the returned builder to start the stream.
    fn stream(self, prompt: impl Into<PromptInput>) -> PendingAgentStream {
        PendingAgentStream(PendingAgentPrompt::from_input(Arc::new(self), prompt.into()))
    }

    /// Send `messages` ahead of the next prompt as its history (PHP's `withMessages()`). Each is
    /// a [`Message`], or a `{"role": ..., "content": ...}` value. A conversational agent sends its
    /// own history, so it may not be given one.
    fn with_messages<M: IntoHistoryMessage>(self, messages: impl IntoIterator<Item = M>) -> Result<WithMessages<Self>, Error> {
        if self.conversational() {
            return Err(Error::Logic("Ad-hoc message history may not be combined with a conversational agent.".into()));
        }
        let messages = messages.into_iter().map(IntoHistoryMessage::into_history_messages).collect::<Result<Vec<_>, _>>()?.into_iter().flatten().collect();
        Ok(WithMessages { agent: self, messages })
    }

    /// Queue the prompt: a job prompts the agent (PHP's `queue()`). Await the returned builder to
    /// dispatch the job.
    fn queue(self, prompt: impl Into<PromptInput>) -> QueuedAgentResponse<InvokeAgent>
    where
        Self: serde::Serialize + serde::de::DeserializeOwned,
    {
        QueuedAgentResponse::new(InvokeAgent::new(self, prompt))
    }

    /// Queue a job that streams the agent and publishes each event to `channels` (PHP's
    /// `broadcastOnQueue()`).
    fn broadcast_on_queue(self, prompt: impl Into<PromptInput>, channels: impl IntoChannels) -> QueuedAgentResponse<BroadcastAgent>
    where
        Self: serde::Serialize + serde::de::DeserializeOwned,
    {
        QueuedAgentResponse::new(BroadcastAgent::new(self, prompt, channels))
    }

    /// Stream the agent, sending each event it doesn't withhold to `channels` through the
    /// queued broadcast delivery (PHP's `broadcast()`). Await it for the fully read stream.
    fn broadcast(self, prompt: impl Into<PromptInput>, channels: impl IntoChannels) -> PendingAgentBroadcast {
        broadcasting(self, prompt.into(), channels, false)
    }

    /// Like [`broadcast`](Self::broadcast), publishing each event right away (PHP's
    /// `broadcastNow()`).
    fn broadcast_now(self, prompt: impl Into<PromptInput>, channels: impl IntoChannels) -> PendingAgentBroadcast {
        broadcasting(self, prompt.into(), channels, true)
    }

    /// Fake every prompt to this agent type in the running application.
    #[track_caller]
    fn fake(responses: impl Into<FakeResponses>) -> AgentFake {
        let manager = AiManager::current();
        let gateway = manager.fake_agent(TypeId::of::<Self>(), FakeTextGateway::new(responses.into()));
        AgentFake { manager, agent: TypeId::of::<Self>(), gateway }
    }

    /// The fake of this agent type, for its assertions, when the type is faked (PHP's static
    /// `Agent::assertPrompted()` and friends, as on an agent the SDK faked itself).
    fn faked() -> Option<AgentFake> {
        let manager = AiManager::current();
        let gateway = manager.fake_gateway_for(TypeId::of::<Self>())?;
        Some(AgentFake { manager, agent: TypeId::of::<Self>(), gateway })
    }
}

impl<A: Agent + Sized> Promptable for A {}

fn broadcasting(agent: impl Agent, prompt: PromptInput, channels: impl IntoChannels, now: bool) -> PendingAgentBroadcast {
    let agent: Arc<dyn Agent> = Arc::new(agent);
    let stream = PendingAgentStream(PendingAgentPrompt::from_input(agent.clone(), prompt));
    PendingAgentBroadcast::new(stream, agent, channels.into_channels(), now)
}

/// What an agent is prompted with: text, a user message with attachments, or the decisions
/// that resume a run paused for tool approvals.
#[derive(Debug, Clone)]
pub enum PromptInput {
    Text(String),
    Message(UserMessage),
    Decisions(Decisions),
    /// [`AgentInput`] that holds neither a message nor decisions: prompting with it fails.
    Empty,
}

/// PHP's `AgentInput` contract: something that resolves to the prompt's user message or to the
/// approval decisions that resume a paused run. Decisions win when it holds both.
pub trait AgentInput {
    fn message(&self) -> Option<UserMessage>;

    fn decisions(&self) -> Option<Decisions>;
}

impl<T: AgentInput> From<&T> for PromptInput {
    fn from(input: &T) -> Self {
        match (input.decisions(), input.message()) {
            (Some(decisions), _) => PromptInput::Decisions(decisions),
            (None, Some(message)) => PromptInput::Message(message),
            (None, None) => PromptInput::Empty,
        }
    }
}

/// A message for [`Promptable::with_messages`]: a [`Message`], a raw `role`/`content` value, or
/// a Vercel UI message (a value with `parts`), which may stand for more than one message.
pub trait IntoHistoryMessage {
    fn into_history_messages(self) -> Result<Vec<Message>, Error>;
}

impl IntoHistoryMessage for Message {
    fn into_history_messages(self) -> Result<Vec<Message>, Error> {
        Ok(vec![self])
    }
}

impl IntoHistoryMessage for UserMessage {
    fn into_history_messages(self) -> Result<Vec<Message>, Error> {
        Ok(vec![Message::User(self)])
    }
}

impl IntoHistoryMessage for crate::messages::AssistantMessage {
    fn into_history_messages(self) -> Result<Vec<Message>, Error> {
        Ok(vec![Message::Assistant(self)])
    }
}

impl IntoHistoryMessage for crate::messages::ToolResultMessage {
    fn into_history_messages(self) -> Result<Vec<Message>, Error> {
        Ok(vec![Message::ToolResult(self)])
    }
}

impl IntoHistoryMessage for serde_json::Value {
    fn into_history_messages(self) -> Result<Vec<Message>, Error> {
        if self.get("parts").is_some_and(|parts| !parts.is_null()) {
            return Ok(crate::vercel::Vercel::from_ui_messages([&self]));
        }
        Ok(vec![Message::try_from_value(&self)?])
    }
}

/// An agent with ad-hoc history for its next prompt, from [`Promptable::with_messages`]. The
/// history goes with that one prompt only.
pub struct WithMessages<A> {
    agent: A,
    messages: Vec<Message>,
}

impl<A: Agent + Sized> WithMessages<A> {
    pub fn prompt(self, prompt: impl Into<PromptInput>) -> PendingAgentPrompt {
        let mut pending = PendingAgentPrompt::from_input(Arc::new(self.agent), prompt.into());
        pending.messages = Some(self.messages);
        pending
    }

    pub fn stream(self, prompt: impl Into<PromptInput>) -> PendingAgentStream {
        let mut pending = PendingAgentPrompt::from_input(Arc::new(self.agent), prompt.into());
        pending.messages = Some(self.messages);
        PendingAgentStream(pending)
    }
}

impl From<&str> for PromptInput {
    fn from(text: &str) -> Self {
        PromptInput::Text(text.to_string())
    }
}

impl From<String> for PromptInput {
    fn from(text: String) -> Self {
        PromptInput::Text(text)
    }
}

impl From<&String> for PromptInput {
    fn from(text: &String) -> Self {
        PromptInput::Text(text.clone())
    }
}

impl From<UserMessage> for PromptInput {
    fn from(message: UserMessage) -> Self {
        PromptInput::Message(message)
    }
}

impl From<Decisions> for PromptInput {
    fn from(decisions: Decisions) -> Self {
        PromptInput::Decisions(decisions)
    }
}

/// A prompt waiting to be sent: set the provider, model, timeout or attachments, then `.await` it.
#[must_use = "a prompt does nothing until it is awaited"]
pub struct PendingAgentPrompt {
    agent: Arc<dyn Agent>,
    prompt: String,
    attachments: Vec<Attachment>,
    provider: Option<ProviderSelection>,
    model: Option<String>,
    timeout: Option<u64>,
    decisions: Option<Decisions>,
    messages: Option<Vec<Message>>,
    empty_input: bool,
}

impl PendingAgentPrompt {
    pub fn new(agent: Arc<dyn Agent>, prompt: String) -> Self {
        Self { agent, prompt, attachments: Vec::new(), provider: None, model: None, timeout: None, decisions: None, messages: None, empty_input: false }
    }

    pub fn from_input(agent: Arc<dyn Agent>, input: PromptInput) -> Self {
        match input {
            PromptInput::Text(text) => Self::new(agent, text),
            PromptInput::Message(message) => Self { attachments: message.attachments, ..Self::new(agent, message.content) },
            PromptInput::Decisions(decisions) => Self { decisions: Some(decisions), ..Self::new(agent, String::new()) },
            PromptInput::Empty => Self { empty_input: true, ..Self::new(agent, String::new()) },
        }
    }

    pub fn provider(mut self, provider: impl Into<ProviderSelection>) -> Self {
        self.provider = Some(provider.into());
        self
    }

    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    pub fn timeout(mut self, seconds: u64) -> Self {
        self.timeout = Some(seconds);
        self
    }

    pub fn attachments(mut self, attachments: impl IntoIterator<Item = Attachment>) -> Self {
        self.attachments.extend(attachments);
        self
    }

    pub async fn send(self) -> Result<AgentResponse, Error> {
        let manager = AiManager::current();
        let providers = self.providers_and_models(&manager)?;
        let invocation_id = crate::support::uuid();
        let remembering = Remembering::begin(&self.agent).await?;
        let attempts = providers.len();
        let mut last_error = None;
        for (index, (name, model)) in providers.into_iter().enumerate() {
            let prompt = self.agent_prompt(&manager, &name, model, &invocation_id)?;
            let will_retry = index + 1 < attempts;
            let (provider, model) = (prompt.provider.clone(), prompt.model.clone());
            let resolved = ResolvedApprovals::default();
            let context = run_context(&prompt);
            match run_prompt(&manager, prompt.clone(), will_retry, resolved.clone(), context.clone()).await {
                Ok(mut response) => {
                    if let Some(remembering) = &remembering {
                        remembering.finish(&prompt, &mut response).await?;
                    }
                    dispatch_approval_events(&prompt, &response, &resolved).await?;
                    return Ok(response);
                }
                Err(error) if error.is_failoverable() && will_retry => {
                    crate::events::dispatch(crate::events::AgentFailedOver {
                        invocation_id: invocation_id.clone(),
                        agent: self.agent.clone(),
                        provider,
                        model,
                        failure: (&error).into(),
                    })
                    .await?;
                    last_error = Some(error);
                }
                Err(error) => {
                    if let Some(remembering) = &remembering {
                        remembering.fail(&prompt, &error, &context).await?;
                    }
                    return Err(error);
                }
            }
        }
        Err(last_error.unwrap_or_else(|| Error::Runtime("No AI providers were configured.".into())))
    }

    fn providers_and_models(&self, manager: &AiManager) -> Result<Vec<(String, Option<String>)>, Error> {
        if self.empty_input {
            return Err(Error::invalid("The agent input contains no user message or approval decisions."));
        }
        let selection = self.provider.clone().or_else(|| self.agent.provider());
        let model = self.model.clone().or_else(|| match &selection {
            Some(ProviderSelection::Failover(_)) => None,
            _ => self.agent.model(),
        });
        let mut providers = match selection {
            None => vec![(manager.config().default.clone(), model)],
            Some(ProviderSelection::One(name)) => vec![(name, model)],
            Some(ProviderSelection::Failover(list)) => list,
        };
        // A resume may not fail over, or another provider would run the approved tools again...
        if self.decisions.is_some() {
            providers.truncate(1);
        }
        if providers.is_empty() {
            return Err(Error::Runtime("No AI providers were configured.".into()));
        }
        Ok(providers)
    }

    fn default_model_for(&self, provider: &Provider) -> String {
        if self.agent.use_smartest_model() {
            provider.smartest_text_model()
        } else if self.agent.use_cheapest_model() {
            provider.cheapest_text_model()
        } else {
            provider.default_text_model()
        }
    }
}

impl PendingAgentPrompt {
    /// The prompt for one provider in the failover list.
    fn agent_prompt(&self, manager: &AiManager, name: &str, model: Option<String>, invocation_id: &str) -> Result<AgentPrompt, Error> {
        let provider = manager.text_provider_for(self.agent.agent_type_id(), name)?;
        let model = model.unwrap_or_else(|| self.default_model_for(&provider));
        let (parent_invocation_id, parent_tool_invocation_id) = crate::support::parent_invocation();
        Ok(AgentPrompt {
            agent: self.agent.clone(),
            prompt: self.prompt.clone(),
            attachments: self.attachments.clone(),
            provider,
            model,
            timeout: self.timeout.or_else(|| self.agent.timeout()).unwrap_or(60),
            invocation_id: invocation_id.to_string(),
            parent_invocation_id,
            parent_tool_invocation_id,
            approval_decisions: self.decisions.clone(),
            messages: self.messages.clone(),
            tools: None,
        })
    }
}

impl IntoFuture for PendingAgentPrompt {
    type Output = Result<AgentResponse, Error>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.send())
    }
}

/// A streamed prompt waiting to start: set the provider, model, timeout or attachments, then
/// `.await` it for a [`StreamableAgentResponse`] to read events from.
#[must_use = "a stream does nothing until it is awaited"]
pub struct PendingAgentStream(PendingAgentPrompt);

impl From<PendingAgentPrompt> for PendingAgentStream {
    fn from(prompt: PendingAgentPrompt) -> Self {
        Self(prompt)
    }
}

impl PendingAgentStream {
    pub fn provider(self, provider: impl Into<ProviderSelection>) -> Self {
        Self(self.0.provider(provider))
    }

    pub fn model(self, model: impl Into<String>) -> Self {
        Self(self.0.model(model))
    }

    pub fn timeout(self, seconds: u64) -> Self {
        Self(self.0.timeout(seconds))
    }

    pub fn attachments(self, attachments: impl IntoIterator<Item = Attachment>) -> Self {
        Self(self.0.attachments(attachments))
    }

    /// PHP's `Promptable::stream()` and `StreamsText::stream()`.
    pub async fn start(self) -> Result<StreamableAgentResponse, Error> {
        let pending = self.0;
        if pending.agent.schema().is_some() {
            return Err(Error::invalid("Streaming structured output is not currently supported."));
        }
        let manager = AiManager::current();
        let invocation_id = crate::support::uuid();
        let mut prompts = Vec::new();
        for (name, model) in pending.providers_and_models(&manager)? {
            prompts.push(pending.agent_prompt(&manager, &name, model, &invocation_id)?);
        }
        let meta = Meta::new(prompts[0].provider.name(), prompts[0].model.clone());
        let remembering = Remembering::begin(&pending.agent).await?;
        let conversation_id = remembering.as_ref().and_then(Remembering::conversation_id);
        let streamed_invocation_id = invocation_id.clone();
        let stored_turn = crate::streaming::response::StoredTurn::default();
        let reported_turn = stored_turn.clone();
        // Mismatched decisions fail before the stream begins...
        let validated = match &prompts[0].approval_decisions {
            Some(decisions) => {
                let messages = prompt_messages(&prompts[0]);
                let tools = prompts[0].tools();
                if resumes_approval(&manager, &prompts[0], &messages, &tools) {
                    Some(validate_approval(decisions, &messages, &tools)?)
                } else {
                    None
                }
            }
            None => None,
        };

        let events = try_stream! {
            let attempts = prompts.len();
            for (index, prompt) in prompts.into_iter().enumerate() {
                use crate::events::{AgentFailed, AgentFailedOver, AgentStreamed, StreamingAgent, dispatch};

                dispatch(StreamingAgent { invocation_id: prompt.invocation_id.clone(), prompt: prompt.clone() }).await?;
                let resolved = ResolvedApprovals::default();
                let context = run_context(&prompt);
                let mut events = stream_prompt(&manager, prompt.clone(), validated.clone(), resolved.clone(), context.clone());
                let mut yielded = false;
                let mut failed_over = false;
                let mut text = String::new();
                let mut collected = Vec::new();
                while let Some(event) = events.next().await {
                    // A pause the agent can't resume fails before it reaches the client...
                    let event = match event {
                        Ok(StreamEvent::ToolApprovalRequest(_)) if !resumable(&prompt) => Err(Error::ApprovalNotResumable),
                        other => other,
                    };
                    match event {
                        Ok(event) => {
                            yielded = true;
                            if let StreamEvent::TextDelta(delta) = &event {
                                text.push_str(&delta.delta);
                            }
                            collected.push(event.clone());
                            yield event;
                        }
                        // Fail over only while nothing has reached the consumer...
                        Err(error) if !yielded && error.is_failoverable() && index + 1 < attempts => {
                            dispatch(AgentFailedOver {
                                invocation_id: prompt.invocation_id.clone(),
                                agent: prompt.agent.clone(),
                                provider: prompt.provider.clone(),
                                model: prompt.model.clone(),
                                failure: (&error).into(),
                            })
                            .await?;
                            failed_over = true;
                            break;
                        }
                        Err(error) => {
                            dispatch(AgentFailed { invocation_id: prompt.invocation_id.clone(), prompt: prompt.clone(), failure: (&error).into() }).await?;
                            if let Some(remembering) = &remembering {
                                remembering.fail(&prompt, &error, &context).await?;
                            }
                            Err(error)?;
                        }
                    }
                }
                if !failed_over {
                    let meta = Meta::new(prompt.provider.name(), prompt.model.clone());
                    let mut streamed = StreamedAgentResponse::new(streamed_invocation_id.clone(), collected, meta);
                    if streamed.response.has_pending_approvals() && !resumable(&prompt) {
                        Err(Error::ApprovalNotResumable)?;
                    }
                    if let Some(remembering) = &remembering {
                        remembering.finish(&prompt, &mut streamed.response).await?;
                        reported_turn.set(crate::streaming::response::StoredIds {
                            conversation_id: streamed.response.conversation_id.clone(),
                            participant: streamed.response.conversation_participant.clone(),
                            user_message_id: streamed.response.user_message_id.clone(),
                            assistant_message_id: streamed.response.assistant_message_id.clone(),
                        });
                    }
                    dispatch_approval_events(&prompt, &streamed.response, &resolved).await?;
                    dispatch(AgentStreamed { invocation_id: prompt.invocation_id.clone(), prompt, text }).await?;
                    break;
                }
            }
        };

        let mut response = StreamableAgentResponse::new(invocation_id, events.boxed(), meta).with_stored_turn(stored_turn);
        response.conversation_participant = conversation_id.as_ref().and_then(|_| pending.agent.conversation()).and_then(crate::conversations::Conversation::participant);
        response.conversation_id = conversation_id;
        Ok(response)
    }
}

impl IntoFuture for PendingAgentStream {
    type Output = Result<StreamableAgentResponse, Error>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.start())
    }
}

/// PHP's `throwIfNotResumable()`: a pause can be resumed from persisted history, or from an
/// ad-hoc history the client replays, even one that carried no messages on its first turn.
fn resumable(prompt: &AgentPrompt) -> bool {
    prompt.agent.conversational() || prompt.messages.is_some()
}

fn prompt_messages(prompt: &AgentPrompt) -> Vec<Message> {
    // A remembering agent sends its stored conversation instead (PHP's trait overrides `messages()`)...
    let mut history = prompt.messages.clone().unwrap_or_default();
    history.extend(match prompt.agent.conversation() {
        Some(conversation) => conversation.history(),
        None => prompt.agent.messages(),
    });
    // Replay blocks only make sense to the provider that made them...
    let mut messages: Vec<Message> = history
        .into_iter()
        .map(|message| match message {
            Message::Assistant(mut assistant)
                if !assistant.replay_blocks.is_empty()
                    && assistant.replay_blocks_provider.as_deref().is_some_and(|p| p != prompt.provider.name()) =>
            {
                assistant.replay_blocks.clear();
                assistant.replay_blocks_provider = None;
                Message::Assistant(assistant)
            }
            message => message,
        })
        .collect();
    // A resume answers the paused turn, so it adds no user message...
    if !prompt.has_approval_decisions() {
        messages.push(Message::User(UserMessage { content: prompt.prompt.clone(), attachments: prompt.attachments.clone() }));
    }
    messages
}

fn run_context(prompt: &AgentPrompt) -> crate::events::RunContext {
    crate::events::RunContext::new(prompt.invocation_id.clone(), prompt.agent.clone(), prompt.provider.clone(), prompt.model.clone())
}

/// PHP's `StreamsText::stream()` for one provider.
fn stream_prompt(
    manager: &AiManager,
    prompt: AgentPrompt,
    validated: Option<Vec<crate::gateway::approvals::PendingCall>>,
    resolved: ResolvedApprovals,
    context: crate::events::RunContext,
) -> BoxStream<'static, Result<StreamEvent, Error>> {
    if manager.has_fake_gateway_for(prompt.agent.agent_type_id()) {
        manager.record_prompt(prompt.clone());
    }
    let agent = prompt.agent.clone();
    let resume = resume_for(manager, &prompt, &prompt_messages(&prompt), &prompt.tools(), resolved).map(|mut resume| {
        resume.validated = validated;
        resume
    });
    TextGenerationLoop::new(prompt.provider.gateway()).stream_resuming(
        prompt.invocation_id.clone(),
        LoopInput {
            provider: prompt.provider.clone(),
            model: prompt.model.clone(),
            instructions: Some(agent.instructions()),
            messages: prompt_messages(&prompt),
            tools: prompt.tools(),
            schema: None,
            options: Some(TextGenerationOptions::for_agent(agent.clone())),
            timeout: Some(prompt.timeout),
            context: Some(context),
        },
        resume,
    )
}

/// PHP's `GeneratesText::prompt()`, with its events: `PromptingAgent`, then `AgentPrompted`,
/// or `AgentFailed` unless another provider will be tried.
async fn run_prompt(
    manager: &AiManager,
    prompt: AgentPrompt,
    will_retry: bool,
    resolved: ResolvedApprovals,
    context: crate::events::RunContext,
) -> Result<AgentResponse, Error> {
    use crate::events::{AgentFailed, AgentPrompted, PromptingAgent, dispatch};

    if manager.has_fake_gateway_for(prompt.agent.agent_type_id()) {
        manager.record_prompt(prompt.clone());
    }
    let invocation_id = prompt.invocation_id.clone();
    let result = async {
        dispatch(PromptingAgent { invocation_id: invocation_id.clone(), prompt: prompt.clone() }).await?;
        generate_prompt(manager, prompt.clone(), resolved, context).await
    }
    .await;
    match result {
        Ok(response) => {
            dispatch(AgentPrompted { invocation_id, prompt, text: response.text.clone() }).await?;
            Ok(response)
        }
        Err(error) => {
            if !(will_retry && error.is_failoverable()) {
                dispatch(AgentFailed { invocation_id, prompt, failure: (&error).into() }).await?;
            }
            Err(error)
        }
    }
}

async fn generate_prompt(
    manager: &AiManager,
    prompt: AgentPrompt,
    resolved: ResolvedApprovals,
    context: crate::events::RunContext,
) -> Result<AgentResponse, Error> {
    let agent = prompt.agent.clone();
    let messages = prompt_messages(&prompt);
    let schema = agent.schema();
    let has_schema = schema.as_ref().is_some_and(|properties| !properties.is_empty());
    let tools = prompt.tools();
    let resume = resume_for(manager, &prompt, &messages, &tools, resolved);

    let response = TextGenerationLoop::new(prompt.provider.gateway())
        .generate_resuming(LoopInput {
            provider: prompt.provider.clone(),
            model: prompt.model.clone(),
            instructions: Some(agent.instructions()),
            messages,
            tools: tools.clone(),
            schema,
            options: Some(TextGenerationOptions::for_agent(agent.clone())),
            timeout: Some(prompt.timeout),
            context: Some(context),
        }, resume)
        .await?;

    if response.has_pending_approvals() && !resumable(&prompt) {
        return Err(Error::ApprovalNotResumable);
    }

    let mut response = response;
    if !has_schema {
        response.structured = None;
    } else if response.structured.is_none() {
        response.structured = Some(serde_json::Value::Object(Default::default()));
    }
    Ok(AgentResponse::new(prompt.invocation_id, response))
}

/// The handle `Agent::fake()` returns, with PHP's prompt assertions.
pub struct AgentFake {
    manager: AiManager,
    agent: TypeId,
    gateway: Arc<FakeTextGateway>,
}

impl AgentFake {
    pub fn prevent_stray_prompts(self) -> Self {
        self.gateway.prevent_stray_prompts(true);
        self
    }

    pub fn prompts(&self) -> Vec<AgentPrompt> {
        self.manager.recorded_prompts(self.agent)
    }

    #[track_caller]
    pub fn assert_prompted(&self, expected: impl PromptMatcher) {
        assert!(
            self.prompts().iter().any(|p| expected.matches(p)),
            "An expected prompt was not received."
        );
    }

    #[track_caller]
    pub fn assert_not_prompted(&self, unexpected: impl PromptMatcher) {
        assert!(
            !self.prompts().iter().any(|p| unexpected.matches(p)),
            "An unexpected prompt was received."
        );
    }

    #[track_caller]
    pub fn assert_prompted_times(&self, times: usize) {
        let count = self.prompts().len();
        assert_eq!(count, times, "Expected [{times}] prompts, but [{count}] were received.");
    }

    #[track_caller]
    pub fn assert_never_prompted(&self) {
        assert!(self.prompts().is_empty(), "Unexpected prompts were received.");
    }

    /// The prompts this agent type was queued with.
    pub fn queued_prompts(&self) -> Vec<QueuedAgentPrompt> {
        self.manager.recorded_queued_prompts(self.agent)
    }

    #[track_caller]
    pub fn assert_queued(&self, expected: impl QueuedPromptMatcher) {
        assert!(
            self.queued_prompts().iter().any(|p| expected.matches(p)),
            "An expected queued prompt was not received."
        );
    }

    #[track_caller]
    pub fn assert_not_queued(&self, unexpected: impl QueuedPromptMatcher) {
        assert!(
            !self.queued_prompts().iter().any(|p| unexpected.matches(p)),
            "An unexpected queued prompt was received."
        );
    }

    #[track_caller]
    pub fn assert_never_queued(&self) {
        assert!(self.queued_prompts().is_empty(), "An unexpected queued prompt was received.");
    }
}

/// A queued prompt string to match exactly, or a predicate.
pub trait QueuedPromptMatcher {
    fn matches(&self, prompt: &QueuedAgentPrompt) -> bool;
}

impl QueuedPromptMatcher for &str {
    fn matches(&self, prompt: &QueuedAgentPrompt) -> bool {
        prompt.prompt == *self
    }
}

impl<F: Fn(&QueuedAgentPrompt) -> bool> QueuedPromptMatcher for F {
    fn matches(&self, prompt: &QueuedAgentPrompt) -> bool {
        self(prompt)
    }
}

/// A prompt string to match exactly, or a predicate.
pub trait PromptMatcher {
    fn matches(&self, prompt: &AgentPrompt) -> bool;
}

impl PromptMatcher for &str {
    fn matches(&self, prompt: &AgentPrompt) -> bool {
        prompt.prompt == *self
    }
}

impl<F: Fn(&AgentPrompt) -> bool> PromptMatcher for F {
    fn matches(&self, prompt: &AgentPrompt) -> bool {
        self(prompt)
    }
}

/// The results of the calls a resume decided, for `ToolApprovalResolved`.
#[derive(Clone, Default)]
struct ResolvedApprovals(Arc<std::sync::Mutex<Option<Vec<crate::responses::data::ToolResult>>>>);

impl ResolvedApprovals {
    fn take(&self) -> Option<Vec<crate::responses::data::ToolResult>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).take()
    }
}

/// PHP's `resumesApproval()`: a faked agent resumes like a real one only once it actually
/// paused; decisions sent to a fake with nothing paused just take its next response.
fn resumes_approval(manager: &AiManager, prompt: &AgentPrompt, messages: &[Message], tools: &[Arc<dyn crate::Tool>]) -> bool {
    prompt.has_approval_decisions()
        && (!manager.has_fake_gateway_for(prompt.agent.agent_type_id()) || paused_for_approval(messages, tools))
}

/// How the loop resumes `prompt`, recording the decided results on the remembered conversation.
fn resume_for(
    manager: &AiManager,
    prompt: &AgentPrompt,
    messages: &[Message],
    tools: &[Arc<dyn crate::Tool>],
    resolved: ResolvedApprovals,
) -> Option<Resume> {
    if !resumes_approval(manager, prompt, messages, tools) {
        return None;
    }
    let conversation_id = prompt.agent.conversation().and_then(crate::conversations::Conversation::current);
    let recorder: ApprovalRecorder = Arc::new(move |results| {
        let resolved = resolved.clone();
        let conversation_id = conversation_id.clone();
        Box::pin(async move {
            *resolved.0.lock().unwrap_or_else(|e| e.into_inner()) = Some(results.clone());
            if let Some(conversation_id) = conversation_id {
                crate::conversations::store().store_approval_results(&conversation_id, &results).await?;
            }
            Ok(())
        })
    });
    let mut resume = Resume::new(prompt.approval_decisions.clone().expect("a resume has decisions"));
    resume.recorder = Some(recorder);
    Some(resume)
}

/// `ToolApprovalRequested` when the run paused, and `ToolApprovalResolved` when it resumed.
async fn dispatch_approval_events(prompt: &AgentPrompt, response: &AgentResponse, resolved: &ResolvedApprovals) -> Result<(), Error> {
    use crate::events::{ToolApprovalRequested, ToolApprovalResolved, dispatch};

    if response.has_pending_approvals() {
        dispatch(ToolApprovalRequested {
            invocation_id: prompt.invocation_id.clone(),
            agent: prompt.agent.clone(),
            pending_approvals: response.pending_approvals.clone(),
            conversation_id: response.conversation_id.clone(),
            participant: response.conversation_participant.clone(),
        })
        .await?;
    }
    if let Some(tool_results) = resolved.take() {
        dispatch(ToolApprovalResolved {
            invocation_id: prompt.invocation_id.clone(),
            agent: prompt.agent.clone(),
            tool_results,
            conversation_id: response.conversation_id.clone(),
            participant: response.conversation_participant.clone(),
        })
        .await?;
    }
    Ok(())
}

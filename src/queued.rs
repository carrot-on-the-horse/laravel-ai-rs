//! Queued and broadcast prompts: PHP's `queue()`, `broadcast()`, `broadcastNow()` and
//! `broadcastOnQueue()`, with the `InvokeAgent` and `BroadcastAgent` jobs and the
//! `QueuedAgentPrompt` a faked agent records.
//!
//! A queued job stores its agent by type name and serialized state, so a queued agent must be
//! `Serialize + DeserializeOwned` ([`QueueableAgent`]). Queueing an agent registers its type; a
//! worker in another process registers the agent types it runs with [`register_agent`].
//!
//! PHP serializes `then()` and `catch()` closures into the job. Rust closures can't be
//! serialized, so they are kept in this process under an id the job stores: they run when the
//! job runs in the process that queued it, such as on the `sync` connection, and not on a worker
//! elsewhere.

use std::collections::HashMap;
use std::future::{Future, IntoFuture};
use std::pin::Pin;
use std::sync::{Arc, LazyLock, Mutex};

use laravel::broadcast::Channel;
use laravel::stream::StreamExt;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::agent::{Agent, ProviderSelection};
use crate::approvals::Decisions;
use crate::files::{Attachment, File};
use crate::manager::AiManager;
use crate::promptable::{PendingAgentPrompt, PendingAgentStream, PromptInput};
use crate::responses::AgentResponse;
use crate::streaming::broadcast::StoredChannel;
use crate::streaming::{IntoChannels, StreamEvent, StreamableAgentResponse, StreamedAgentResponse, WithoutBroadcasting};
use crate::Error;

/// An agent a job can store: the `queue()` and `broadcast_on_queue()` methods need it.
pub trait QueueableAgent: Agent + Serialize + DeserializeOwned {}

impl<T: Agent + Serialize + DeserializeOwned> QueueableAgent for T {}

type Restore = fn(&Value) -> Result<Arc<dyn Agent>, Error>;

static AGENTS: LazyLock<Mutex<HashMap<String, Restore>>> = LazyLock::new(Default::default);

fn agent_name<A: 'static>() -> String {
    std::any::type_name::<A>().to_string()
}

/// Let this process run queued prompts for agents of type `A`. Queueing an agent registers its
/// type, so only a worker that never queues one needs this.
pub fn register_agent<A: QueueableAgent>() {
    fn restore<A: QueueableAgent>(state: &Value) -> Result<Arc<dyn Agent>, Error> {
        let agent: A = serde_json::from_value(state.clone())
            .map_err(|e| Error::invalid(format!("The queued agent [{}] could not be restored: {e}", agent_name::<A>())))?;
        Ok(Arc::new(agent))
    }
    AGENTS.lock().unwrap_or_else(|e| e.into_inner()).insert(agent_name::<A>(), restore::<A>);
}

/// What a queued job prompts: the agent, the prompt or decisions, attachments, provider and
/// model.
#[doc(hidden)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueuedRun {
    agent: String,
    state: Value,
    prompt: String,
    decisions: Option<Decisions>,
    attachments: Vec<Value>,
    provider: Option<ProviderSelection>,
    /// The encrypted configurations of the on-demand providers in a failover list, rebuilt by the
    /// worker. A single provider travels by name, as PHP coerces it to its name.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    on_demand: Vec<String>,
    model: Option<String>,
}

impl QueuedRun {
    /// PHP's `queueablePrompt()`: decisions win over text, and a message's attachments come first.
    fn new<A: QueueableAgent>(agent: A, input: PromptInput) -> Result<Self, Error> {
        register_agent::<A>();
        let (prompt, decisions, attachments) = match input {
            PromptInput::Text(text) => (text, None, Vec::new()),
            PromptInput::Message(message) => (message.content, None, message.attachments),
            PromptInput::Decisions(decisions) => (String::new(), Some(decisions), Vec::new()),
            PromptInput::Empty => return Err(Error::invalid("The agent input contains no user message or approval decisions.")),
        };
        let state = serde_json::to_value(&agent).map_err(|e| Error::invalid(format!("The agent could not be queued: {e}")))?;
        Ok(Self {
            agent: agent_name::<A>(),
            state,
            prompt,
            decisions,
            attachments: attachments.iter().map(File::to_value).collect(),
            provider: None,
            on_demand: Vec::new(),
            model: None,
        })
    }

    fn agent(&self) -> Result<Arc<dyn Agent>, Error> {
        let restore = AGENTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&self.agent)
            .copied()
            .ok_or_else(|| Error::invalid(format!("The queued agent [{}] is not registered in this process.", self.agent)))?;
        restore(&self.state)
    }

    fn attachments(&self) -> Result<Vec<Attachment>, Error> {
        self.attachments
            .iter()
            .map(|value| File::from_value(value)?.ok_or_else(|| Error::invalid("A queued attachment could not be restored.")))
            .collect()
    }

    /// Set the provider, keeping the configurations of the on-demand providers in a failover list.
    /// One whose configuration can't be encrypted (the application has no key) is left for the
    /// worker to report as not built in its process.
    fn set_provider(&mut self, provider: ProviderSelection) {
        self.on_demand.clear();
        if let ProviderSelection::Failover(list) = &provider {
            let manager = AiManager::current();
            for (name, _) in list {
                if let Ok(instance) = manager.text_provider(name)
                    && instance.is_on_demand()
                    && let Ok(config) = instance.encrypted_config()
                {
                    self.on_demand.push(config);
                }
            }
        }
        self.provider = Some(provider);
    }

    fn pending(&self, agent: Arc<dyn Agent>) -> Result<PendingAgentPrompt, Error> {
        for config in &self.on_demand {
            crate::providers::Provider::rebuild(config)?;
        }
        let input = match &self.decisions {
            Some(decisions) => PromptInput::Decisions(decisions.clone()),
            None => PromptInput::Text(self.prompt.clone()),
        };
        let mut pending = PendingAgentPrompt::from_input(agent, input).attachments(self.attachments()?);
        if let Some(provider) = &self.provider {
            pending = pending.provider(provider.clone());
        }
        if let Some(model) = &self.model {
            pending = pending.model(model.clone());
        }
        Ok(pending)
    }

    /// Record the prompt on a faked agent (PHP's `Ai::recordPrompt(new QueuedAgentPrompt(..))`).
    fn record_if_faked(&self) -> Result<(), Error> {
        let agent = self.agent()?;
        let manager = AiManager::current();
        if manager.has_fake_gateway_for(agent.agent_type_id()) {
            manager.record_queued_prompt(QueuedAgentPrompt {
                agent,
                prompt: self.prompt.clone(),
                attachments: self.attachments()?,
                provider: self.provider.clone(),
                model: self.model.clone(),
                approval_decisions: self.decisions.clone(),
            });
        }
        Ok(())
    }
}

/// A prompt a faked agent was queued with (PHP's `QueuedAgentPrompt`).
#[derive(Clone)]
pub struct QueuedAgentPrompt {
    pub agent: Arc<dyn Agent>,
    /// The prompt, or empty for a resume.
    pub prompt: String,
    pub attachments: Vec<Attachment>,
    pub provider: Option<ProviderSelection>,
    pub model: Option<String>,
    pub approval_decisions: Option<Decisions>,
}

impl QueuedAgentPrompt {
    pub fn contains(&self, text: &str) -> bool {
        self.prompt.contains(text)
    }

    pub fn has_approval_decisions(&self) -> bool {
        self.approval_decisions.is_some()
    }
}

impl std::fmt::Debug for QueuedAgentPrompt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueuedAgentPrompt")
            .field("prompt", &self.prompt)
            .field("provider", &self.provider)
            .field("model", &self.model)
            .field("approval_decisions", &self.approval_decisions)
            .finish_non_exhaustive()
    }
}

type ThenCallback<R> = Box<dyn FnOnce(&R) + Send>;
type CatchCallback = Box<dyn FnOnce(&laravel::Error) + Send>;

struct Callbacks<R> {
    then: Vec<ThenCallback<R>>,
    catch: Vec<CatchCallback>,
}

/// The `then()` and `catch()` callbacks of the jobs queued in this process, by job.
struct CallbackRegistry<R>(Mutex<Vec<(String, Callbacks<R>)>>);

impl<R> CallbackRegistry<R> {
    const fn new() -> Self {
        Self(Mutex::new(Vec::new()))
    }

    fn with(&self, id: &str, add: impl FnOnce(&mut Callbacks<R>)) {
        let mut all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let index = match all.iter().position(|(key, _)| key == id) {
            Some(index) => index,
            None => {
                all.push((id.to_string(), Callbacks { then: Vec::new(), catch: Vec::new() }));
                all.len() - 1
            }
        };
        add(&mut all[index].1);
    }

    fn take(&self, id: &str) -> Callbacks<R> {
        let mut all = self.0.lock().unwrap_or_else(|e| e.into_inner());
        match all.iter().position(|(key, _)| key == id) {
            Some(index) => all.swap_remove(index).1,
            None => Callbacks { then: Vec::new(), catch: Vec::new() },
        }
    }

    /// PHP's `withCallbacks()`: run the `then` callbacks with the response.
    fn then(&self, id: &str, response: &R) {
        for callback in self.take(id).then {
            callback(response);
        }
    }

    /// PHP's `failed()`: run the `catch` callbacks with the error.
    fn catch(&self, id: &str, error: &laravel::Error) {
        for callback in self.take(id).catch {
            callback(error);
        }
    }
}

static INVOKE_CALLBACKS: CallbackRegistry<AgentResponse> = CallbackRegistry::new();
static BROADCAST_CALLBACKS: CallbackRegistry<StreamedAgentResponse> = CallbackRegistry::new();

/// The job `queue()` dispatches: prompts the agent (PHP's `InvokeAgent`).
#[derive(Clone, laravel::queue::Queueable)]
pub struct InvokeAgent {
    run: QueuedRun,
    callbacks: String,
}

#[laravel::queue::job(name = "laravel_ai.invoke_agent")]
impl InvokeAgent {
    /// Prompt the agent, then run the `then` callbacks with its response.
    pub async fn handle(self) -> laravel::Result<()> {
        let response = self.run.pending(self.run.agent()?)?.send().await?;
        INVOKE_CALLBACKS.then(&self.callbacks, &response);
        Ok(())
    }

    /// Run the `catch` callbacks.
    pub async fn failed(self, error: &laravel::Error) {
        INVOKE_CALLBACKS.catch(&self.callbacks, error);
    }
}

impl InvokeAgent {
    pub fn new<A: QueueableAgent>(agent: A, prompt: impl Into<PromptInput>) -> Result<Self, Error> {
        Ok(Self { run: QueuedRun::new(agent, prompt.into())?, callbacks: crate::support::uuid() })
    }

    pub fn attachments(mut self, attachments: impl IntoIterator<Item = Attachment>) -> Self {
        self.run.attachments.extend(attachments.into_iter().map(|a| a.to_value()));
        self
    }

    pub fn provider(mut self, provider: impl Into<ProviderSelection>) -> Self {
        self.run.set_provider(provider.into());
        self
    }

    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.run.model = Some(model.into());
        self
    }

    /// Run `callback` with the agent's response once the job has prompted it.
    pub fn then(self, callback: impl FnOnce(&AgentResponse) + Send + 'static) -> Self {
        INVOKE_CALLBACKS.with(&self.callbacks, |c| c.then.push(Box::new(callback)));
        self
    }

    /// Run `callback` with the error when the job fails.
    pub fn catch(self, callback: impl FnOnce(&laravel::Error) + Send + 'static) -> Self {
        INVOKE_CALLBACKS.with(&self.callbacks, |c| c.catch.push(Box::new(callback)));
        self
    }
}

/// The job `broadcast_on_queue()` dispatches: streams the agent and publishes each event to the
/// channels (PHP's `BroadcastAgent`).
#[derive(laravel::queue::Queueable)]
pub struct BroadcastAgent {
    run: QueuedRun,
    channels: Vec<StoredChannel>,
    /// The id every event this job broadcasts carries, the failure event included.
    pub invocation_id: String,
    callbacks: String,
}

#[laravel::queue::job(name = "laravel_ai.broadcast_agent", tries = 1)]
impl BroadcastAgent {
    /// Stream the agent, publishing each event the agent doesn't withhold; then run the `then`
    /// callbacks with the streamed response. A failed publish is reported, not fatal.
    pub async fn handle(self) -> laravel::Result<()> {
        let agent = self.run.agent()?;
        let without = WithoutBroadcasting::events_for(Some(&*agent));
        let channels = self.channels()?;
        let mut stream = PendingAgentStream::from(self.run.pending(agent)?).start().await?;
        while let Some(event) = stream.next().await {
            let event = event?;
            if WithoutBroadcasting::excludes(&without, &event) {
                continue;
            }
            event.with_invocation_id(&self.invocation_id).broadcast_or_report(&channels, true).await;
        }
        if let Some(streamed) = stream.streamed() {
            BROADCAST_CALLBACKS.then(&self.callbacks, streamed);
        }
        Ok(())
    }

    /// Publish a `stream_failed` error to the channels, then run the `catch` callbacks. A failed
    /// publish is returned once the callbacks have run.
    pub async fn failed(self, error: &laravel::Error) -> laravel::Result<()> {
        let event = StreamEvent::Error(crate::streaming::events::Error {
            id: crate::streaming::events::event_id(),
            invocation_id: Some(self.invocation_id.clone()),
            kind: "stream_failed".into(),
            message: "The stream failed.".into(),
            recoverable: false,
            metadata: None,
            usage: None,
            timestamp: crate::streaming::events::now(),
        });
        let published = match self.channels() {
            Ok(channels) => event.broadcast_now(&channels).await,
            Err(error) => Err(error),
        };
        BROADCAST_CALLBACKS.catch(&self.callbacks, error);
        Ok(published?)
    }
}

impl BroadcastAgent {
    pub fn new<A: QueueableAgent>(agent: A, prompt: impl Into<PromptInput>, channels: impl IntoChannels) -> Result<Self, Error> {
        Ok(Self {
            run: QueuedRun::new(agent, prompt.into())?,
            channels: channels.into_channels().iter().map(StoredChannel::from_channel).collect(),
            invocation_id: crate::support::uuid(),
            callbacks: crate::support::uuid(),
        })
    }

    fn channels(&self) -> Result<Vec<Channel>, Error> {
        self.channels.iter().map(StoredChannel::channel).collect()
    }

    pub fn attachments(mut self, attachments: impl IntoIterator<Item = Attachment>) -> Self {
        self.run.attachments.extend(attachments.into_iter().map(|a| a.to_value()));
        self
    }

    pub fn provider(mut self, provider: impl Into<ProviderSelection>) -> Self {
        self.run.set_provider(provider.into());
        self
    }

    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.run.model = Some(model.into());
        self
    }

    /// Run `callback` with the streamed response once the job has streamed the agent.
    pub fn then(self, callback: impl FnOnce(&StreamedAgentResponse) + Send + 'static) -> Self {
        BROADCAST_CALLBACKS.with(&self.callbacks, |c| c.then.push(Box::new(callback)));
        self
    }

    /// Run `callback` with the error when the job fails.
    pub fn catch(self, callback: impl FnOnce(&laravel::Error) + Send + 'static) -> Self {
        BROADCAST_CALLBACKS.with(&self.callbacks, |c| c.catch.push(Box::new(callback)));
        self
    }
}

/// A job a [`QueuedAgentResponse`] dispatches: [`InvokeAgent`] or [`BroadcastAgent`].
pub trait QueuedAgentJob: Sized + Send + 'static {
    #[doc(hidden)]
    fn map_run(self, change: impl FnOnce(&mut QueuedRun)) -> Self;

    #[doc(hidden)]
    fn push(self, connection: Option<String>, queue: Option<String>) -> Pin<Box<dyn Future<Output = laravel::Result<()>> + Send>>;
}

macro_rules! queued_job {
    ($job:ty) => {
        impl QueuedAgentJob for $job {
            fn map_run(mut self, change: impl FnOnce(&mut QueuedRun)) -> Self {
                change(&mut self.run);
                self
            }

            fn push(self, connection: Option<String>, queue: Option<String>) -> Pin<Box<dyn Future<Output = laravel::Result<()>> + Send>> {
                Box::pin(async move {
                    self.run.record_if_faked()?;
                    let mut dispatch = self.dispatch();
                    if let Some(connection) = connection {
                        dispatch = dispatch.on_connection(connection);
                    }
                    if let Some(queue) = queue {
                        dispatch = dispatch.on_queue(queue);
                    }
                    dispatch.await?;
                    Ok(())
                })
            }
        }
    };
}

queued_job!(InvokeAgent);
queued_job!(BroadcastAgent);

/// What `queue()` and `broadcast_on_queue()` return (PHP's `QueuedAgentResponse`): set the
/// provider, model, attachments, callbacks and queue, then await it to dispatch the job.
#[must_use = "a queued prompt is dispatched only when awaited"]
pub struct QueuedAgentResponse<J> {
    job: Result<J, Error>,
    connection: Option<String>,
    queue: Option<String>,
}

impl<J: QueuedAgentJob> QueuedAgentResponse<J> {
    pub(crate) fn new(job: Result<J, Error>) -> Self {
        Self { job, connection: None, queue: None }
    }

    fn map_run(self, change: impl FnOnce(&mut QueuedRun)) -> Self {
        Self { job: self.job.map(|job| job.map_run(change)), ..self }
    }

    pub fn attachments(self, attachments: impl IntoIterator<Item = Attachment>) -> Self {
        let attachments: Vec<Value> = attachments.into_iter().map(|a| a.to_value()).collect();
        self.map_run(|run| run.attachments.extend(attachments))
    }

    pub fn provider(self, provider: impl Into<ProviderSelection>) -> Self {
        let provider = provider.into();
        self.map_run(|run| run.set_provider(provider))
    }

    pub fn model(self, model: impl Into<String>) -> Self {
        let model = model.into();
        self.map_run(|run| run.model = Some(model))
    }

    /// Push the job to this queue connection.
    pub fn on_connection(mut self, connection: impl Into<String>) -> Self {
        self.connection = Some(connection.into());
        self
    }

    /// Push the job to this queue.
    pub fn on_queue(mut self, queue: impl Into<String>) -> Self {
        self.queue = Some(queue.into());
        self
    }
}

impl QueuedAgentResponse<InvokeAgent> {
    /// Run `callback` with the agent's response once the job has run.
    pub fn then(self, callback: impl FnOnce(&AgentResponse) + Send + 'static) -> Self {
        Self { job: self.job.map(|job| job.then(callback)), ..self }
    }

    /// Run `callback` with the error when the job fails.
    pub fn catch(self, callback: impl FnOnce(&laravel::Error) + Send + 'static) -> Self {
        Self { job: self.job.map(|job| job.catch(callback)), ..self }
    }
}

impl QueuedAgentResponse<BroadcastAgent> {
    /// Run `callback` with the streamed response once the job has run.
    pub fn then(self, callback: impl FnOnce(&StreamedAgentResponse) + Send + 'static) -> Self {
        Self { job: self.job.map(|job| job.then(callback)), ..self }
    }

    /// Run `callback` with the error when the job fails.
    pub fn catch(self, callback: impl FnOnce(&laravel::Error) + Send + 'static) -> Self {
        Self { job: self.job.map(|job| job.catch(callback)), ..self }
    }
}

impl<J: QueuedAgentJob> IntoFuture for QueuedAgentResponse<J> {
    type Output = Result<(), Error>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(async move {
            let job = self.job?;
            job.push(self.connection, self.queue).await?;
            Ok(())
        })
    }
}

/// What `broadcast()` and `broadcast_now()` return: await it to stream the agent, publishing
/// each event it doesn't withhold, and get the fully read response.
#[must_use = "a broadcast does nothing until it is awaited"]
pub struct PendingAgentBroadcast {
    stream: PendingAgentStream,
    agent: Arc<dyn Agent>,
    channels: Vec<Channel>,
    now: bool,
}

impl PendingAgentBroadcast {
    pub(crate) fn new(stream: PendingAgentStream, agent: Arc<dyn Agent>, channels: Vec<Channel>, now: bool) -> Self {
        Self { stream, agent, channels, now }
    }

    pub fn provider(self, provider: impl Into<ProviderSelection>) -> Self {
        Self { stream: self.stream.provider(provider), ..self }
    }

    pub fn model(self, model: impl Into<String>) -> Self {
        Self { stream: self.stream.model(model), ..self }
    }

    pub fn timeout(self, seconds: u64) -> Self {
        Self { stream: self.stream.timeout(seconds), ..self }
    }

    pub fn attachments(self, attachments: impl IntoIterator<Item = Attachment>) -> Self {
        Self { stream: self.stream.attachments(attachments), ..self }
    }

    async fn run(self) -> Result<StreamableAgentResponse, Error> {
        let without = WithoutBroadcasting::events_for(Some(&*self.agent));
        let mut response = self.stream.start().await?;
        while let Some(event) = response.next().await {
            let event = event?;
            if !WithoutBroadcasting::excludes(&without, &event) {
                event.broadcast_or_report(&self.channels, self.now).await;
            }
        }
        Ok(response)
    }
}

impl IntoFuture for PendingAgentBroadcast {
    type Output = Result<StreamableAgentResponse, Error>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.run())
    }
}

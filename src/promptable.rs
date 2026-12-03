//! PHP's `Promptable` trait: prompting an agent, and faking it in tests.

use std::any::TypeId;
use std::future::{Future, IntoFuture};
use std::pin::Pin;
use std::sync::Arc;

use laravel::stream::{BoxStream, StreamExt, try_stream};

use crate::agent::{Agent, ProviderSelection};
use crate::files::Attachment;
use crate::gateway::fake::{FakeResponses, FakeTextGateway};
use crate::gateway::text_loop::{LoopInput, TextGenerationLoop};
use crate::gateway::TextGenerationOptions;
use crate::manager::AiManager;
use crate::messages::{Message, UserMessage};
use crate::prompt::AgentPrompt;
use crate::providers::Provider;
use crate::responses::AgentResponse;
use crate::responses::data::Meta;
use crate::conversations::remember::Remembering;
use crate::streaming::{StreamEvent, StreamableAgentResponse, StreamedAgentResponse};
use crate::Error;

/// Methods every [`Agent`] gets: `prompt`, and `fake` with its assertions.
pub trait Promptable: Agent + Sized {
    /// Prompt the agent. Await the returned builder to send it.
    fn prompt(self, prompt: impl Into<String>) -> PendingAgentPrompt {
        PendingAgentPrompt::new(Arc::new(self), prompt.into())
    }

    /// Stream the agent's response. Await the returned builder to start the stream.
    fn stream(self, prompt: impl Into<String>) -> PendingAgentStream {
        PendingAgentStream(PendingAgentPrompt::new(Arc::new(self), prompt.into()))
    }

    /// Fake every prompt to this agent type in the running application.
    #[track_caller]
    fn fake(responses: impl Into<FakeResponses>) -> AgentFake {
        let manager = AiManager::current();
        let gateway = manager.fake_agent(TypeId::of::<Self>(), FakeTextGateway::new(responses.into()));
        AgentFake { manager, agent: TypeId::of::<Self>(), gateway }
    }
}

impl<A: Agent + Sized> Promptable for A {}

/// A prompt waiting to be sent: set the provider, model, timeout or attachments, then `.await` it.
#[must_use = "a prompt does nothing until it is awaited"]
pub struct PendingAgentPrompt {
    agent: Arc<dyn Agent>,
    prompt: String,
    attachments: Vec<Attachment>,
    provider: Option<ProviderSelection>,
    model: Option<String>,
    timeout: Option<u64>,
}

impl PendingAgentPrompt {
    pub fn new(agent: Arc<dyn Agent>, prompt: String) -> Self {
        Self { agent, prompt, attachments: Vec::new(), provider: None, model: None, timeout: None }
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
            match run_prompt(&manager, prompt.clone(), will_retry).await {
                Ok(mut response) => {
                    if let Some(remembering) = &remembering {
                        remembering.finish(&prompt, &mut response).await?;
                    }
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
                Err(error) => return Err(error),
            }
        }
        Err(last_error.unwrap_or_else(|| Error::Runtime("No AI providers were configured.".into())))
    }

    fn providers_and_models(&self, manager: &AiManager) -> Result<Vec<(String, Option<String>)>, Error> {
        let selection = self.provider.clone().or_else(|| self.agent.provider());
        let model = self.model.clone().or_else(|| match &selection {
            Some(ProviderSelection::Failover(_)) => None,
            _ => self.agent.model(),
        });
        let providers = match selection {
            None => vec![(manager.config().default.clone(), model)],
            Some(ProviderSelection::One(name)) => vec![(name, model)],
            Some(ProviderSelection::Failover(list)) => list,
        };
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
            approval_decisions: None,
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

        let events = try_stream! {
            let attempts = prompts.len();
            for (index, prompt) in prompts.into_iter().enumerate() {
                use crate::events::{AgentFailed, AgentFailedOver, AgentStreamed, StreamingAgent, dispatch};

                dispatch(StreamingAgent { invocation_id: prompt.invocation_id.clone(), prompt: prompt.clone() }).await?;
                let mut events = stream_prompt(&manager, prompt.clone());
                let mut yielded = false;
                let mut failed_over = false;
                let mut text = String::new();
                let mut collected = Vec::new();
                while let Some(event) = events.next().await {
                    match event {
                        Ok(event) => {
                            yielded = true;
                            if let StreamEvent::TextDelta(delta) = &event {
                                text.push_str(&delta.delta);
                            }
                            if remembering.is_some() {
                                collected.push(event.clone());
                            }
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
                            Err(error)?;
                        }
                    }
                }
                if !failed_over {
                    if let Some(remembering) = &remembering {
                        let meta = Meta::new(prompt.provider.name(), prompt.model.clone());
                        let mut streamed = StreamedAgentResponse::new(streamed_invocation_id.clone(), collected, meta);
                        remembering.finish(&prompt, &mut streamed.response).await?;
                    }
                    dispatch(AgentStreamed { invocation_id: prompt.invocation_id.clone(), prompt, text }).await?;
                    break;
                }
            }
        };

        let mut response = StreamableAgentResponse::new(invocation_id, events.boxed(), meta);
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

fn prompt_messages(prompt: &AgentPrompt) -> Vec<Message> {
    // A remembering agent sends its stored conversation instead (PHP's trait overrides `messages()`)...
    let mut messages: Vec<Message> = match prompt.agent.conversation() {
        Some(conversation) => conversation.history(),
        None => prompt.agent.messages(),
    };
    messages.push(Message::User(UserMessage { content: prompt.prompt.clone(), attachments: prompt.attachments.clone() }));
    messages
}

fn run_context(prompt: &AgentPrompt) -> crate::events::RunContext {
    crate::events::RunContext::new(prompt.invocation_id.clone(), prompt.agent.clone(), prompt.provider.clone(), prompt.model.clone())
}

/// PHP's `StreamsText::stream()` for one provider.
fn stream_prompt(manager: &AiManager, prompt: AgentPrompt) -> BoxStream<'static, Result<StreamEvent, Error>> {
    if manager.has_fake_gateway_for(prompt.agent.agent_type_id()) {
        manager.record_prompt(prompt.clone());
    }
    let agent = prompt.agent.clone();
    TextGenerationLoop::new(prompt.provider.gateway()).stream(
        prompt.invocation_id.clone(),
        LoopInput {
            provider: prompt.provider.clone(),
            model: prompt.model.clone(),
            instructions: Some(agent.instructions()),
            messages: prompt_messages(&prompt),
            tools: agent.tools(),
            schema: None,
            options: Some(TextGenerationOptions::for_agent(agent.clone())),
            timeout: Some(prompt.timeout),
            context: Some(run_context(&prompt)),
        },
    )
}

/// PHP's `GeneratesText::prompt()`, with its events: `PromptingAgent`, then `AgentPrompted`,
/// or `AgentFailed` unless another provider will be tried.
async fn run_prompt(manager: &AiManager, prompt: AgentPrompt, will_retry: bool) -> Result<AgentResponse, Error> {
    use crate::events::{AgentFailed, AgentPrompted, PromptingAgent, dispatch};

    if manager.has_fake_gateway_for(prompt.agent.agent_type_id()) {
        manager.record_prompt(prompt.clone());
    }
    let invocation_id = prompt.invocation_id.clone();
    let result = async {
        dispatch(PromptingAgent { invocation_id: invocation_id.clone(), prompt: prompt.clone() }).await?;
        generate_prompt(prompt.clone()).await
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

async fn generate_prompt(prompt: AgentPrompt) -> Result<AgentResponse, Error> {
    let agent = prompt.agent.clone();
    let messages = prompt_messages(&prompt);
    let schema = agent.schema();
    let has_schema = schema.as_ref().is_some_and(|properties| !properties.is_empty());

    let response = TextGenerationLoop::new(prompt.provider.gateway())
        .generate(LoopInput {
            provider: prompt.provider.clone(),
            model: prompt.model.clone(),
            instructions: Some(agent.instructions()),
            messages,
            tools: agent.tools(),
            schema,
            options: Some(TextGenerationOptions::for_agent(agent.clone())),
            timeout: Some(prompt.timeout),
            context: Some(run_context(&prompt)),
        })
        .await?;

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

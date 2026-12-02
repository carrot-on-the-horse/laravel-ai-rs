//! PHP's `Promptable` trait: prompting an agent, and faking it in tests.

use std::any::TypeId;
use std::future::{Future, IntoFuture};
use std::pin::Pin;
use std::sync::Arc;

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
use crate::Error;

/// Methods every [`Agent`] gets: `prompt`, and `fake` with its assertions.
pub trait Promptable: Agent + Sized {
    /// Prompt the agent. Await the returned builder to send it.
    fn prompt(self, prompt: impl Into<String>) -> PendingAgentPrompt {
        PendingAgentPrompt::new(Arc::new(self), prompt.into())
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
        let attempts = providers.len();
        let mut last_error = None;
        for (index, (name, model)) in providers.into_iter().enumerate() {
            let provider = manager.text_provider_for(self.agent.agent_type_id(), &name)?;
            let model = model.unwrap_or_else(|| self.default_model_for(&provider));
            let prompt = AgentPrompt {
                agent: self.agent.clone(),
                prompt: self.prompt.clone(),
                attachments: self.attachments.clone(),
                provider,
                model,
                timeout: self.timeout.or_else(|| self.agent.timeout()).unwrap_or(60),
                invocation_id: invocation_id.clone(),
            };
            match run_prompt(&manager, prompt).await {
                Ok(response) => return Ok(response),
                Err(error) if error.is_failoverable() && index + 1 < attempts => last_error = Some(error),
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

impl IntoFuture for PendingAgentPrompt {
    type Output = Result<AgentResponse, Error>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.send())
    }
}

/// PHP's `GeneratesText::prompt()`.
async fn run_prompt(manager: &AiManager, prompt: AgentPrompt) -> Result<AgentResponse, Error> {
    if manager.has_fake_gateway_for(prompt.agent.agent_type_id()) {
        manager.record_prompt(prompt.clone());
    }
    let agent = prompt.agent.clone();
    let mut messages: Vec<Message> = agent.messages();
    messages.push(Message::User(UserMessage { content: prompt.prompt.clone(), attachments: prompt.attachments.clone() }));
    let schema = agent.schema().map(|properties| {
        let object = crate::json_schema::JsonSchema::object(properties).to_value();
        object.get("properties").and_then(|p| p.as_object()).cloned().unwrap_or_default()
    });
    let has_schema = agent.schema().is_some_and(|properties| !properties.is_empty());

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

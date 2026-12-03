//! The agent contract. PHP spreads it over `Agent`, optional interfaces
//! (`HasTools`, `Conversational`, `HasStructuredOutput`, ...) and class
//! attributes (`#[MaxSteps]`, `#[Provider]`, ...); in Rust each of those is a
//! trait method with a default, so an agent overrides only what it declares.

use std::sync::Arc;

use serde_json::{Map, Value};

use crate::json_schema::Type;
use crate::lab::Lab;
use crate::providers::Provider;
use crate::messages::Message;
use crate::middleware::StepMiddleware;
use crate::tool::Tool;
use crate::tool_choice::ToolChoice;

/// `#[CacheInstructions]` / `#[CacheToolDefinitions]`: opt into prompt caching, with an optional TTL.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CacheControl {
    pub ttl: Option<String>,
}

/// Which provider(s) an agent uses: one, or a failover list, each optionally pinned to a model.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum ProviderSelection {
    One(String),
    Failover(Vec<(String, Option<String>)>),
}

/// A built or configured provider, by name (PHP coerces a single provider to its name).
impl From<&Provider> for ProviderSelection {
    fn from(provider: &Provider) -> Self {
        ProviderSelection::One(provider.name().into())
    }
}

impl From<&Arc<Provider>> for ProviderSelection {
    fn from(provider: &Arc<Provider>) -> Self {
        provider.as_ref().into()
    }
}

/// A failover list of built or configured providers.
impl<const N: usize> From<[&Arc<Provider>; N]> for ProviderSelection {
    fn from(providers: [&Arc<Provider>; N]) -> Self {
        ProviderSelection::Failover(providers.into_iter().map(|p| (p.name().to_string(), None)).collect())
    }
}

impl From<Lab> for ProviderSelection {
    fn from(lab: Lab) -> Self {
        ProviderSelection::One(lab.as_str().into())
    }
}

impl From<&str> for ProviderSelection {
    fn from(name: &str) -> Self {
        ProviderSelection::One(name.into())
    }
}

impl From<String> for ProviderSelection {
    fn from(name: String) -> Self {
        ProviderSelection::One(name)
    }
}

impl<const N: usize> From<[Lab; N]> for ProviderSelection {
    fn from(labs: [Lab; N]) -> Self {
        ProviderSelection::Failover(labs.into_iter().map(|l| (l.as_str().to_string(), None)).collect())
    }
}

impl<const N: usize> From<[&str; N]> for ProviderSelection {
    fn from(names: [&str; N]) -> Self {
        ProviderSelection::Failover(names.into_iter().map(|n| (n.to_string(), None)).collect())
    }
}

impl<const N: usize> From<[(Lab, &str); N]> for ProviderSelection {
    fn from(pairs: [(Lab, &str); N]) -> Self {
        ProviderSelection::Failover(pairs.into_iter().map(|(l, m)| (l.as_str().to_string(), Some(m.to_string()))).collect())
    }
}

pub trait Agent: Send + Sync + 'static {
    /// The system instructions.
    fn instructions(&self) -> String;

    /// PHP's `class_basename($agent)`.
    fn name(&self) -> String {
        short_type_name::<Self>()
    }

    /// `CanActAsTool::description()`: what the agent does, used when it is offered to another
    /// agent as a tool. Without one, [`crate::tool::AgentTool`] uses a generic description that
    /// never leaks the instructions.
    fn description(&self) -> Option<String> {
        None
    }

    #[doc(hidden)]
    fn agent_type_id(&self) -> std::any::TypeId {
        std::any::TypeId::of::<Self>()
    }

    /// The name stored with remembered messages (PHP stores the agent's class). Override it to
    /// keep reading conversations a PHP application stored, such as `App\Ai\Agents\Support`.
    fn stored_name(&self) -> String {
        std::any::type_name::<Self>().to_string()
    }

    /// The conversation this agent remembers (PHP's `RemembersConversations`). Return
    /// `Some(&self.conversation)` from an agent holding a [`crate::conversations::Conversation`].
    fn conversation(&self) -> Option<&crate::conversations::Conversation> {
        None
    }

    /// Whether a paused run can be resumed from this agent's history (PHP's `Conversational`).
    fn conversational(&self) -> bool {
        self.conversation().is_some()
    }

    /// `Conversational::messages()`: prior conversation to send before the prompt.
    fn messages(&self) -> Vec<Message> {
        Vec::new()
    }

    /// `HasTools::tools()`.
    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        Vec::new()
    }

    /// `HasSkills::skills()`: the skills the agent may load, offered through a
    /// [`crate::tools::LoadSkill`] tool.
    fn skills(&self) -> Vec<crate::skills::SkillSource> {
        Vec::new()
    }

    /// `HasStructuredOutput::schema()`: the properties of the structured response object.
    fn schema(&self) -> Option<Vec<(String, Type)>> {
        None
    }

    /// `HasProviderOptions::providerOptions()`: extra request fields per provider.
    fn provider_options(&self, _provider: &str) -> Option<Map<String, Value>> {
        None
    }

    /// `#[Provider]`.
    fn provider(&self) -> Option<ProviderSelection> {
        None
    }

    /// `#[Model]`.
    fn model(&self) -> Option<String> {
        None
    }

    /// `#[Timeout]`, in seconds.
    fn timeout(&self) -> Option<u64> {
        None
    }

    /// `#[MaxSteps]`.
    fn max_steps(&self) -> Option<u32> {
        None
    }

    /// `#[MaxTokens]`.
    fn max_tokens(&self) -> Option<u32> {
        None
    }

    /// `#[Temperature]`.
    fn temperature(&self) -> Option<f64> {
        None
    }

    /// `#[TopP]`.
    fn top_p(&self) -> Option<f64> {
        None
    }

    /// `#[ToolChoice]`.
    fn tool_choice(&self) -> Option<ToolChoice> {
        None
    }

    /// `#[CacheInstructions]`.
    fn cache_instructions(&self) -> Option<CacheControl> {
        None
    }

    /// `#[CacheToolDefinitions]`.
    fn cache_tool_definitions(&self) -> Option<CacheControl> {
        None
    }

    /// `#[UseCheapestModel]`.
    fn use_cheapest_model(&self) -> bool {
        false
    }

    /// `#[UseSmartestModel]`.
    fn use_smartest_model(&self) -> bool {
        false
    }

    /// `#[Strict]`: strict structured output / tool schemas.
    fn strict(&self) -> bool {
        false
    }

    /// `#[RepairToolCalls]`.
    fn repair_tool_calls(&self) -> bool {
        false
    }

    /// `#[WithoutBroadcasting]`: the stream event types `broadcast()` withholds.
    fn without_broadcasting(&self) -> Option<crate::streaming::WithoutBroadcasting> {
        None
    }

    /// `HasMiddleware::middleware()`: wraps every step of a run, outermost first.
    fn middleware(&self) -> Vec<Arc<dyn StepMiddleware>> {
        Vec::new()
    }
}

/// An agent with tools or middleware set on the instance, like the PHP fixtures'
/// `withTools()` / `withMiddleware()`. Fakes and recorded prompts still apply to the inner
/// agent's type.
#[derive(Clone)]
pub struct Configured<A: Agent> {
    inner: A,
    tools: Option<RuntimeTools>,
    middleware: Option<Vec<Arc<dyn StepMiddleware>>>,
}

/// Runtime tools: given the tools the agent declares, the tools it runs with.
type RuntimeTools = Arc<dyn Fn(Vec<Arc<dyn Tool>>) -> Vec<Arc<dyn Tool>> + Send + Sync>;

fn replacing(tools: impl IntoIterator<Item = Arc<dyn Tool>>) -> RuntimeTools {
    let tools: Vec<Arc<dyn Tool>> = tools.into_iter().collect();
    Arc::new(move |_| tools.clone())
}

/// `with_tools` / `with_middleware` on any agent.
pub trait AgentExt: Agent + Sized {
    /// Replace the tools the agent declares (PHP's `withTools([...])`).
    fn with_tools(self, tools: impl IntoIterator<Item = Arc<dyn Tool>>) -> Configured<Self> {
        Configured { inner: self, tools: Some(replacing(tools)), middleware: None }
    }

    /// Derive the tools from the ones the agent declares (PHP's `withTools(fn (array $tools) => ...)`).
    fn with_tools_from(self, tools: impl Fn(Vec<Arc<dyn Tool>>) -> Vec<Arc<dyn Tool>> + Send + Sync + 'static) -> Configured<Self> {
        Configured { inner: self, tools: Some(Arc::new(tools)), middleware: None }
    }

    fn with_middleware(self, middleware: impl IntoIterator<Item = Arc<dyn StepMiddleware>>) -> Configured<Self> {
        Configured { inner: self, tools: None, middleware: Some(middleware.into_iter().collect()) }
    }
}

impl<A: Agent + Sized> AgentExt for A {}

impl<A: Agent> Configured<A> {
    pub fn with_tools(mut self, tools: impl IntoIterator<Item = Arc<dyn Tool>>) -> Self {
        self.tools = Some(replacing(tools));
        self
    }

    pub fn with_tools_from(mut self, tools: impl Fn(Vec<Arc<dyn Tool>>) -> Vec<Arc<dyn Tool>> + Send + Sync + 'static) -> Self {
        self.tools = Some(Arc::new(tools));
        self
    }

    pub fn with_middleware(mut self, middleware: impl IntoIterator<Item = Arc<dyn StepMiddleware>>) -> Self {
        self.middleware = Some(middleware.into_iter().collect());
        self
    }

    pub fn inner(&self) -> &A {
        &self.inner
    }
}

impl<A: Agent> Agent for Configured<A> {
    fn instructions(&self) -> String {
        self.inner.instructions()
    }
    fn name(&self) -> String {
        self.inner.name()
    }
    fn description(&self) -> Option<String> {
        self.inner.description()
    }
    fn agent_type_id(&self) -> std::any::TypeId {
        self.inner.agent_type_id()
    }
    fn stored_name(&self) -> String {
        self.inner.stored_name()
    }
    fn conversation(&self) -> Option<&crate::conversations::Conversation> {
        self.inner.conversation()
    }
    fn conversational(&self) -> bool {
        self.inner.conversational()
    }
    fn messages(&self) -> Vec<Message> {
        self.inner.messages()
    }
    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        match &self.tools {
            Some(tools) => tools(declared_tools(&self.inner)),
            None => self.inner.tools(),
        }
    }
    /// Runtime tools already hold the tool that loads the skills.
    fn skills(&self) -> Vec<crate::skills::SkillSource> {
        if self.tools.is_some() { Vec::new() } else { self.inner.skills() }
    }
    fn schema(&self) -> Option<Vec<(String, Type)>> {
        self.inner.schema()
    }
    fn provider_options(&self, provider: &str) -> Option<Map<String, Value>> {
        self.inner.provider_options(provider)
    }
    fn provider(&self) -> Option<ProviderSelection> {
        self.inner.provider()
    }
    fn model(&self) -> Option<String> {
        self.inner.model()
    }
    fn timeout(&self) -> Option<u64> {
        self.inner.timeout()
    }
    fn max_steps(&self) -> Option<u32> {
        self.inner.max_steps()
    }
    fn max_tokens(&self) -> Option<u32> {
        self.inner.max_tokens()
    }
    fn temperature(&self) -> Option<f64> {
        self.inner.temperature()
    }
    fn top_p(&self) -> Option<f64> {
        self.inner.top_p()
    }
    fn tool_choice(&self) -> Option<ToolChoice> {
        self.inner.tool_choice()
    }
    fn cache_instructions(&self) -> Option<CacheControl> {
        self.inner.cache_instructions()
    }
    fn cache_tool_definitions(&self) -> Option<CacheControl> {
        self.inner.cache_tool_definitions()
    }
    fn use_cheapest_model(&self) -> bool {
        self.inner.use_cheapest_model()
    }
    fn use_smartest_model(&self) -> bool {
        self.inner.use_smartest_model()
    }
    fn strict(&self) -> bool {
        self.inner.strict()
    }
    fn repair_tool_calls(&self) -> bool {
        self.inner.repair_tool_calls()
    }
    fn without_broadcasting(&self) -> Option<crate::streaming::WithoutBroadcasting> {
        self.inner.without_broadcasting()
    }
    fn middleware(&self) -> Vec<Arc<dyn StepMiddleware>> {
        self.middleware.clone().unwrap_or_else(|| self.inner.middleware())
    }
}

/// PHP's `declaredTools()`: the agent's tools, with the tool that loads its skills.
pub fn declared_tools(agent: &dyn Agent) -> Vec<Arc<dyn Tool>> {
    crate::tools::LoadSkill::merge_into(agent.tools(), agent)
}

pub(crate) fn short_type_name<T: ?Sized>() -> String {
    let full = std::any::type_name::<T>();
    let base = full.split('<').next().unwrap_or(full);
    base.rsplit("::").next().unwrap_or(base).to_string()
}

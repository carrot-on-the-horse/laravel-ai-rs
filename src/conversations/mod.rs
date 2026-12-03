//! Remembered conversations: PHP's `RemembersConversations`, `ConversationStore`,
//! `DatabaseConversationStore` and the `RememberConversation` middleware.
//!
//! An agent remembers its conversations by holding a [`Conversation`] and returning it from
//! [`Agent::conversation`](crate::Agent::conversation):
//!
//! ```ignore
//! #[derive(Default)]
//! struct SupportAgent {
//!     conversation: Conversation,
//! }
//!
//! impl Agent for SupportAgent {
//!     fn instructions(&self) -> String { "You help customers.".into() }
//!     fn conversation(&self) -> Option<&Conversation> { Some(&self.conversation) }
//! }
//!
//! let response = SupportAgent::default().for_user(&user).prompt("Hello").await?;
//! let next = SupportAgent::default().continue_conversation(response.conversation_id.unwrap(), Some(&user));
//! ```
//!
//! The tables come from this crate's migration, which [`crate::AiServiceProvider`] registers.

mod database;
pub(crate) mod remember;
mod stored_message;

use std::fmt;
use std::sync::{Arc, Mutex};

use crate::messages::{Message, UserMessage};
use crate::prompt::AgentPrompt;
use crate::responses::AgentResponse;
use crate::responses::data::ToolResult;
use crate::{Agent, Error};

pub use database::{ConversationPage, DatabaseConversationStore};
pub use stored_message::{MessageStatus, StoredMessage};

/// A participant's key: PHP's `string|int`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ParticipantKey {
    Int(i64),
    String(String),
}

impl ParticipantKey {
    /// A numeric string is the same key as the number, as PHP compares them.
    pub(crate) fn normalized(&self) -> ParticipantKey {
        match self {
            ParticipantKey::String(value) => value.parse::<i64>().map(ParticipantKey::Int).unwrap_or_else(|_| self.clone()),
            ParticipantKey::Int(_) => self.clone(),
        }
    }
}

impl fmt::Display for ParticipantKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParticipantKey::Int(value) => write!(f, "{value}"),
            ParticipantKey::String(value) => f.write_str(value),
        }
    }
}

impl From<i64> for ParticipantKey {
    fn from(value: i64) -> Self {
        ParticipantKey::Int(value)
    }
}

impl From<i32> for ParticipantKey {
    fn from(value: i32) -> Self {
        ParticipantKey::Int(value.into())
    }
}

impl From<u64> for ParticipantKey {
    fn from(value: u64) -> Self {
        i64::try_from(value).map(ParticipantKey::Int).unwrap_or_else(|_| ParticipantKey::String(value.to_string()))
    }
}

impl From<&str> for ParticipantKey {
    fn from(value: &str) -> Self {
        ParticipantKey::String(value.to_string())
    }
}

impl From<String> for ParticipantKey {
    fn from(value: String) -> Self {
        ParticipantKey::String(value)
    }
}

/// Who a conversation belongs to: PHP's participant morph type and key, such as a user.
///
/// Implement `From<&YourModel> for Participant` to pass models straight to
/// [`RemembersConversations::for_user`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Participant {
    kind: String,
    key: ParticipantKey,
}

impl Participant {
    /// `kind` is PHP's morph class (such as `App\Models\User`, or a morph map alias).
    pub fn new(kind: impl Into<String>, key: impl Into<ParticipantKey>) -> Self {
        Self { kind: kind.into(), key: key.into() }
    }

    pub fn kind(&self) -> &str {
        &self.kind
    }

    pub fn key(&self) -> &ParticipantKey {
        &self.key
    }
}

impl From<&Participant> for Participant {
    fn from(participant: &Participant) -> Self {
        participant.clone()
    }
}

#[derive(Debug, Default)]
struct ConversationState {
    id: Option<String>,
    participant: Option<Participant>,
    history: Vec<Message>,
}

/// The conversation an agent remembers: which one it continues, and for whom.
///
/// Clones share the same state, so the conversation a prompt starts is visible on the agent
/// afterwards.
#[derive(Debug, Clone)]
pub struct Conversation {
    state: Arc<Mutex<ConversationState>>,
    max_messages: usize,
}

impl Default for Conversation {
    fn default() -> Self {
        Self { state: Arc::default(), max_messages: 100 }
    }
}

impl Conversation {
    pub fn new() -> Self {
        Self::default()
    }

    /// How many stored messages are sent with each prompt (PHP's `maxConversationMessages()`).
    pub fn with_max_messages(mut self, max_messages: usize) -> Self {
        self.max_messages = max_messages;
        self
    }

    pub fn max_messages(&self) -> usize {
        self.max_messages
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ConversationState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Start a new conversation for `participant` on the next prompt.
    pub fn for_participant(&self, participant: impl Into<Participant>) {
        let mut state = self.lock();
        state.id = None;
        state.participant = Some(participant.into());
    }

    /// Continue `conversation_id`, as `participant`.
    pub fn continue_with(&self, conversation_id: impl Into<String>, participant: Option<Participant>) {
        let mut state = self.lock();
        state.id = Some(conversation_id.into());
        state.participant = participant;
    }

    /// The conversation being continued, if any.
    pub fn current(&self) -> Option<String> {
        self.lock().id.clone()
    }

    pub fn participant(&self) -> Option<Participant> {
        self.lock().participant.clone()
    }

    pub fn has_participant(&self) -> bool {
        self.lock().participant.is_some()
    }

    /// The stored messages loaded for the prompt being sent.
    pub fn history(&self) -> Vec<Message> {
        self.lock().history.clone()
    }

    pub(crate) async fn load_history(&self) -> Result<(), Error> {
        let history = match self.current() {
            Some(id) => store().latest_conversation_messages(&id, self.max_messages).await?,
            None => Vec::new(),
        };
        self.lock().history = history;
        Ok(())
    }
}

/// PHP's `RemembersConversations` methods, for agents that return a [`Conversation`] from
/// [`Agent::conversation`].
#[async_trait::async_trait]
pub trait RemembersConversations: Agent + Sized {
    /// The agent's conversation. Panics when the agent doesn't remember conversations.
    #[track_caller]
    fn remembered(&self) -> &Conversation {
        self.conversation().unwrap_or_else(|| {
            panic!("The [{}] agent does not remember conversations; return Some(&self.conversation) from Agent::conversation.", self.name())
        })
    }

    /// Start a new conversation for `participant`.
    #[track_caller]
    fn for_participant(self, participant: impl Into<Participant>) -> Self {
        self.remembered().for_participant(participant);
        self
    }

    /// Start a new conversation for `user`.
    #[track_caller]
    fn for_user(self, user: impl Into<Participant>) -> Self {
        self.for_participant(user)
    }

    /// PHP's `continue($conversationId, as: $participant)`.
    #[track_caller]
    fn continue_conversation(self, conversation_id: impl Into<String>, participant: Option<Participant>) -> Self {
        self.remembered().continue_with(conversation_id, participant);
        self
    }

    /// Continue `conversation_id` when given one, else start a new conversation.
    #[track_caller]
    fn continue_or_start(self, conversation_id: Option<impl Into<String>>, participant: impl Into<Participant>) -> Self {
        match conversation_id {
            Some(id) => self.continue_conversation(id, Some(participant.into())),
            None => self.for_participant(participant),
        }
    }

    /// Continue the participant's latest conversation with this agent.
    async fn continue_last_conversation(self, participant: impl Into<Participant> + Send) -> Result<Self, Error> {
        let participant = participant.into();
        let key = participant.key().normalized();
        let id = store().latest_conversation_id(participant.kind(), &key, &self.stored_name()).await?;
        let conversation = self.remembered();
        let mut state = conversation.lock();
        state.participant = Some(participant);
        state.id = id;
        drop(state);
        Ok(self)
    }

    fn current_conversation(&self) -> Option<String> {
        self.conversation().and_then(Conversation::current)
    }

    fn conversation_participant(&self) -> Option<Participant> {
        self.conversation().and_then(Conversation::participant)
    }

    fn has_conversation_participant(&self) -> bool {
        self.conversation().is_some_and(Conversation::has_participant)
    }
}

impl<A: Agent + Sized> RemembersConversations for A {}

/// PHP's `ConversationStore` contract.
#[async_trait::async_trait]
pub trait ConversationStore: Send + Sync + 'static {
    /// The participant's latest conversation with `agent` (the agent's stored name).
    async fn latest_conversation_id(&self, participant_type: &str, participant_id: &ParticipantKey, agent: &str) -> Result<Option<String>, Error>;

    /// Store a new conversation and return its id (`id`, or a new one).
    async fn store_conversation(
        &self,
        participant_type: Option<&str>,
        participant_id: Option<&ParticipantKey>,
        title: &str,
        id: Option<String>,
    ) -> Result<String, Error>;

    async fn store_user_message(
        &self,
        conversation_id: &str,
        participant_type: Option<&str>,
        participant_id: Option<&ParticipantKey>,
        agent: &str,
        message: &UserMessage,
    ) -> Result<String, Error>;

    async fn store_assistant_message(
        &self,
        conversation_id: &str,
        participant_type: Option<&str>,
        participant_id: Option<&ParticipantKey>,
        prompt: &AgentPrompt,
        response: &AgentResponse,
        error: Option<&Error>,
    ) -> Result<Option<String>, Error>;

    /// The conversation's latest `limit` messages, oldest first, ready to send to a model.
    async fn latest_conversation_messages(&self, conversation_id: &str, limit: usize) -> Result<Vec<Message>, Error>;

    async fn store_approval_results(&self, conversation_id: &str, tool_results: &[ToolResult]) -> Result<(), Error>;
}

/// The conversation store prompts remember through: the one passed to [`use_store`], else a
/// [`DatabaseConversationStore`] on `ai.conversations.connection`.
pub fn store() -> Arc<dyn ConversationStore> {
    let manager = crate::manager::AiManager::current();
    manager.conversation_store().unwrap_or_else(|| Arc::new(DatabaseConversationStore::new(manager.config().conversations.connection.clone())))
}

/// Remember conversations through `store` in the running application (PHP's
/// `app()->instance(ConversationStore::class, $store)`).
pub fn use_store(store: Arc<dyn ConversationStore>) {
    crate::manager::AiManager::current().use_conversation_store(Some(store));
}

/// The conversation tables (PHP's `create_agent_conversations_table` migration).
pub async fn migrate(tx: &mut laravel::db::AnyTransaction<'_>) -> laravel::Result<()> {
    let config = crate::manager::AiManager::current().config().conversations.clone();
    tx.schema()
        .create(&config.conversations_table, |table| {
            table.string("id").length(36).primary();
            table.string("participant_type").nullable();
            table.big_integer("participant_id").unsigned().nullable();
            table.string("title");
            table.timestamps();
            table.index(["participant_type", "participant_id", "updated_at"]).name("participant_updated_at_index");
        })
        .await?;
    tx.schema()
        .create(&config.messages_table, |table| {
            table.string("id").length(36).primary();
            table.string("conversation_id").length(36).index();
            table.string("participant_type").nullable();
            table.big_integer("participant_id").unsigned().nullable();
            table.string("agent");
            table.string("role").length(25);
            table.text("content");
            table.text("attachments");
            table.long_text("steps");
            table.text("usage");
            table.text("meta");
            table.string("status").length(25);
            table.timestamps();
            table.index(["conversation_id", "participant_type", "participant_id", "updated_at"]).name("conversation_index");
            table.index(["participant_type", "participant_id", "agent"]).name("participant_index");
        })
        .await
}

/// Makes the agent that titles new conversations.
pub type TitleAgentFactory = Arc<dyn Fn() -> Arc<dyn Agent> + Send + Sync>;

/// Title new conversations with `A` instead of [`ConversationTitleAgent`] in the running
/// application (PHP's `app()->bind(ConversationTitleAgent::class, ...)`).
pub fn use_title_agent<A: Agent + Default + 'static>() {
    crate::manager::AiManager::current().use_title_agent(Some(Arc::new(|| Arc::new(A::default()) as Arc<dyn Agent>)));
}

/// The agent that titles a new conversation: the one bound with [`use_title_agent`], else
/// [`ConversationTitleAgent`].
pub(crate) fn title_agent() -> Arc<dyn Agent> {
    match crate::manager::AiManager::current().title_agent() {
        Some(factory) => factory(),
        None => Arc::new(ConversationTitleAgent),
    }
}

/// PHP's `ConversationTitleAgent`: titles a new conversation from its first message.
#[derive(Debug, Default, Clone, Copy)]
pub struct ConversationTitleAgent;

impl Agent for ConversationTitleAgent {
    fn instructions(&self) -> String {
        "Generate a concise 3-5 word title for a conversation that starts with the following message. Use the same language as the message. Respond with only the title, no quotes or punctuation.".into()
    }

    fn use_cheapest_model(&self) -> bool {
        true
    }
}

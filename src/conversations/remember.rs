//! PHP's `RememberConversation` middleware, run around every prompt of an agent that holds a
//! [`Conversation`](super::Conversation).

use std::sync::Arc;

use super::{Participant, ParticipantKey, store};
use crate::agent::Agent;
use crate::messages::UserMessage;
use crate::prompt::AgentPrompt;
use crate::responses::AgentResponse;
use crate::Error;

/// One prompt's conversation bookkeeping.
pub(crate) struct Remembering {
    agent: Arc<dyn Agent>,
    /// The id a new conversation will get, decided before the run so a stream can report it.
    pending_conversation_id: Option<String>,
}

impl Remembering {
    /// Load the conversation's history for the prompt. `None` when the agent doesn't remember.
    pub(crate) async fn begin(agent: &Arc<dyn Agent>) -> Result<Option<Self>, Error> {
        let Some(conversation) = agent.conversation() else {
            return Ok(None);
        };
        conversation.load_history().await?;
        let pending_conversation_id = conversation.current().is_none().then(crate::support::ordered_uuid);
        Ok(Some(Self { agent: agent.clone(), pending_conversation_id }))
    }

    /// The conversation a stream will be remembered in, for stream protocols.
    pub(crate) fn conversation_id(&self) -> Option<String> {
        self.pending_conversation_id.clone().or_else(|| self.conversation().current())
    }

    fn conversation(&self) -> &super::Conversation {
        self.agent.conversation().expect("a remembering agent has a conversation")
    }

    /// Record a completed turn, and say on the response which conversation it belongs to.
    pub(crate) async fn finish(&self, prompt: &AgentPrompt, response: &mut AgentResponse) -> Result<(), Error> {
        if !self.should_remember_turn(prompt) && response.pending_approvals.is_empty() {
            if self.pending_conversation_id.is_some() {
                response.conversation_id = None;
                response.conversation_participant = None;
            }
            return Ok(());
        }
        let user_message_id = self.open_turn(prompt).await?;
        let participant = self.conversation().participant();
        let (participant_type, participant_id) = participant_keys(participant.as_ref());
        let conversation_id = self.conversation().current().expect("an opened turn has a conversation");
        let assistant_message_id = store()
            .store_assistant_message(&conversation_id, participant_type.as_deref(), participant_id.as_ref(), prompt, response, None)
            .await?;
        response.conversation_id = Some(conversation_id);
        response.conversation_participant = participant;
        response.user_message_id = user_message_id;
        response.assistant_message_id = assistant_message_id;
        Ok(())
    }

    /// PHP's `rememberFailedTurn()`: record the steps a run completed before it died, so the
    /// tools it already ran are not lost with it. The caller skips an attempt another provider
    /// will retry, which writes the turn itself.
    pub(crate) async fn fail(&self, prompt: &AgentPrompt, error: &Error, context: &crate::events::RunContext) -> Result<(), Error> {
        if !self.should_remember_turn(prompt) {
            return Ok(());
        }
        let response = context.recorded_response();
        // A resume that died before its first step still has to fail the row its approvals were written to...
        if response.steps.is_empty() && !prompt.has_approval_decisions() {
            return Ok(());
        }
        self.open_turn(prompt).await?;
        let (participant_type, participant_id) = participant_keys(self.conversation().participant().as_ref());
        let conversation_id = self.conversation().current().expect("an opened turn has a conversation");
        store()
            .store_assistant_message(&conversation_id, participant_type.as_deref(), participant_id.as_ref(), prompt, &response, Some(error))
            .await?;
        Ok(())
    }

    fn should_remember_turn(&self, prompt: &AgentPrompt) -> bool {
        let conversation = self.conversation();
        conversation.has_participant() || conversation.current().is_some() || prompt.has_approval_decisions()
    }

    /// Start the conversation when this is its first turn, and store the user's message.
    async fn open_turn(&self, prompt: &AgentPrompt) -> Result<Option<String>, Error> {
        let conversation = self.conversation();
        let participant = conversation.participant();
        let (participant_type, participant_id) = participant_keys(participant.as_ref());
        if self.pending_conversation_id.is_some() || conversation.current().is_none() {
            let title = generate_title(prompt).await;
            let id = store()
                .store_conversation(participant_type.as_deref(), participant_id.as_ref(), &title, self.pending_conversation_id.clone())
                .await?;
            conversation.continue_with(id, participant);
        }
        // A resume continues the turn its decisions answer, so it adds no message of its own...
        if prompt.has_approval_decisions() {
            return Ok(None);
        }
        let conversation_id = conversation.current().expect("an opened turn has a conversation");
        let message = UserMessage { content: prompt.prompt.clone(), attachments: prompt.attachments.clone() };
        store()
            .store_user_message(&conversation_id, participant_type.as_deref(), participant_id.as_ref(), &self.agent.stored_name(), &message)
            .await
            .map(Some)
    }
}

fn participant_keys(participant: Option<&Participant>) -> (Option<String>, Option<ParticipantKey>) {
    match participant {
        Some(participant) => (Some(participant.kind().to_string()), Some(participant.key().clone())),
        None => (None, None),
    }
}

/// A title for a new conversation: written by [`ConversationTitleAgent`] on the cheapest model
/// of the prompt's provider, or cut from the message when that is off or fails.
async fn generate_title(prompt: &AgentPrompt) -> String {
    let manager = crate::manager::AiManager::current();
    if !manager.config().conversations.generate_title {
        return crate::support::str_limit(&prompt.prompt, 50, true);
    }
    let agent = super::title_agent();
    // A faked conversation must not reach a real provider for its title...
    let title_agent = agent.agent_type_id();
    if manager.has_fake_gateway_for(prompt.agent.agent_type_id()) && !manager.has_fake_gateway_for(title_agent) {
        manager.fake_agent(title_agent, crate::gateway::fake::FakeTextGateway::new(().into()));
    }
    let run = crate::promptable::PendingAgentPrompt::new(agent, crate::support::str_limit(&prompt.prompt, 500, false))
        .provider(prompt.provider.name());
    let response = crate::support::within_parent_invocation(prompt.invocation_id.clone(), None, run.into_future()).await;
    match response {
        Ok(response) => crate::support::str_limit(&response.text, 100, false),
        Err(_) => crate::support::str_limit(&prompt.prompt, 100, true),
    }
}

use std::future::IntoFuture;

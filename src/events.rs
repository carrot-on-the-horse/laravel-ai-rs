//! PHP's `Laravel\Ai\Events`: dispatched through Laravel for Rust's event dispatcher, so
//! applications listen with `Dispatcher::listen` and tests assert with `laravel::event::fake()`.
//!
//! PHP events carry the thrown exception. A Rust [`Error`](crate::Error) is not `Clone` and
//! is returned to the caller, so failure events carry a [`Failure`] describing it instead.

use std::sync::Arc;

use serde_json::{Map, Value};

use crate::agent::Agent;
use crate::audio::{AudioPrompt, AudioResponse};
use crate::classification::{ClassificationPrompt, ClassificationResponse};
use crate::embeddings::{EmbeddingsPrompt, EmbeddingsResponse};
use crate::gateway::{StepResponse, TextGenerationOptions};
use crate::image::{ImagePrompt, ImageResponse};
use crate::messages::Message;
use crate::prompt::AgentPrompt;
use crate::providers::Provider;
use crate::reranking::{RerankingPrompt, RerankingResponse};
use crate::responses::data::TextUsage;
use crate::tool::Tool;
use crate::transcription::{TranscriptionPrompt, TranscriptionResponse};
use crate::Error;

/// What an event knows about an error: its message, and whether it was failoverable.
#[derive(Debug, Clone, PartialEq)]
pub struct Failure {
    pub message: String,
    pub failoverable: bool,
    pub rate_limited: bool,
    pub stream_error: bool,
}

impl From<&Error> for Failure {
    fn from(error: &Error) -> Self {
        Self {
            message: error.to_string(),
            failoverable: error.is_failoverable(),
            rate_limited: matches!(error, Error::RateLimited(_)),
            stream_error: matches!(error, Error::Stream(_)),
        }
    }
}

/// Dispatch an event to the application's listeners.
pub(crate) async fn dispatch<E: Send + Sync + 'static>(event: E) -> Result<(), Error> {
    laravel::event::dispatch(event).await.map_err(Error::Laravel)
}

/// `PromptingAgent`: before an agent is prompted (once per failover attempt).
#[derive(Debug, Clone)]
pub struct PromptingAgent {
    pub invocation_id: String,
    pub prompt: AgentPrompt,
}

/// `AgentPrompted`: after an agent answered.
#[derive(Debug, Clone)]
pub struct AgentPrompted {
    pub invocation_id: String,
    pub prompt: AgentPrompt,
    pub text: String,
}

/// `StreamingAgent`: before an agent's stream starts.
#[derive(Debug, Clone)]
pub struct StreamingAgent {
    pub invocation_id: String,
    pub prompt: AgentPrompt,
}

/// `AgentStreamed`: after an agent's stream completed.
#[derive(Debug, Clone)]
pub struct AgentStreamed {
    pub invocation_id: String,
    pub prompt: AgentPrompt,
    pub text: String,
}

/// `AgentFailed`: the run failed, after every provider was tried.
#[derive(Debug, Clone)]
pub struct AgentFailed {
    pub invocation_id: String,
    pub prompt: AgentPrompt,
    pub failure: Failure,
}

/// `AgentFailedOver`: a provider failed and the next one in the list is tried.
pub struct AgentFailedOver {
    pub invocation_id: String,
    pub agent: Arc<dyn Agent>,
    pub provider: Arc<Provider>,
    pub model: String,
    pub failure: Failure,
}

/// `ProviderFailedOver`: a non-agent operation (embeddings, images, ...) failed over.
pub struct ProviderFailedOver {
    pub provider: Arc<Provider>,
    pub model: String,
    pub failure: Failure,
}

/// `StartingStep`: a step is about to be sent to the model.
pub struct StartingStep {
    pub invocation_id: String,
    pub step_number: usize,
    pub agent: Arc<dyn Agent>,
    pub provider: Arc<Provider>,
    pub model: String,
    pub is_final_step: bool,
    pub messages: Vec<Message>,
    pub options: Option<TextGenerationOptions>,
}

/// `StepCompleted`: the model answered a step.
pub struct StepCompleted {
    pub invocation_id: String,
    pub step_number: usize,
    pub agent: Arc<dyn Agent>,
    pub provider: Arc<Provider>,
    pub model: String,
    pub is_final_step: bool,
    pub response: StepResponse,
    /// Milliseconds.
    pub time: f64,
}

/// `StepFailed`: sending a step to the model failed.
pub struct StepFailed {
    pub invocation_id: String,
    pub step_number: usize,
    pub agent: Arc<dyn Agent>,
    pub provider: Arc<Provider>,
    pub model: String,
    pub is_final_step: bool,
    pub failure: Failure,
    /// Milliseconds.
    pub time: f64,
    /// The usage a stream reported before its error, if any.
    pub usage: Option<TextUsage>,
}

/// `InvokingTool`: a tool the model called is about to run.
pub struct InvokingTool {
    pub invocation_id: String,
    pub tool_invocation_id: String,
    pub agent: Arc<dyn Agent>,
    pub tool: Arc<dyn Tool>,
    pub arguments: Map<String, Value>,
}

/// `ToolInvoked`: a tool ran.
pub struct ToolInvoked {
    pub invocation_id: String,
    pub tool_invocation_id: String,
    pub agent: Arc<dyn Agent>,
    pub tool: Arc<dyn Tool>,
    pub arguments: Map<String, Value>,
    pub result: Value,
    /// Milliseconds.
    pub time: f64,
}

/// `ToolFailed`: a tool returned an error; the run continues with a failed tool result.
pub struct ToolFailed {
    pub invocation_id: String,
    pub tool_invocation_id: String,
    pub agent: Arc<dyn Agent>,
    pub tool: Arc<dyn Tool>,
    pub arguments: Map<String, Value>,
    pub error: String,
    /// Milliseconds.
    pub time: f64,
}

/// `ToolApprovalRequested`: a run paused because tool calls wait for a person's decision.
pub struct ToolApprovalRequested {
    pub invocation_id: String,
    pub agent: Arc<dyn Agent>,
    pub pending_approvals: Vec<crate::approvals::PendingApproval>,
    pub conversation_id: Option<String>,
    pub participant: Option<crate::conversations::Participant>,
}

/// `ToolApprovalResolved`: a paused run resumed with decisions for its tool calls.
pub struct ToolApprovalResolved {
    pub invocation_id: String,
    pub agent: Arc<dyn Agent>,
    pub tool_results: Vec<crate::responses::data::ToolResult>,
    pub conversation_id: Option<String>,
    pub participant: Option<crate::conversations::Participant>,
}

/// PHP's `RunContext`: who a loop runs for, so it can report its steps and tool calls.
#[derive(Clone)]
pub struct RunContext {
    pub invocation_id: String,
    pub agent: Arc<dyn Agent>,
    pub provider: Arc<Provider>,
    pub model: String,
    /// The steps the run completed so far, shared by clones of this context.
    steps: Arc<std::sync::Mutex<Vec<crate::responses::data::Step>>>,
}

impl RunContext {
    pub fn new(invocation_id: impl Into<String>, agent: Arc<dyn Agent>, provider: Arc<Provider>, model: impl Into<String>) -> Self {
        Self { invocation_id: invocation_id.into(), agent, provider, model: model.into(), steps: Arc::default() }
    }

    fn recorded_steps(&self) -> std::sync::MutexGuard<'_, Vec<crate::responses::data::Step>> {
        self.steps.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Keep the step the model just produced, so a run that dies later can still be recorded
    /// as far as it got.
    pub(crate) fn record_step(&self, step: crate::responses::data::Step) {
        self.recorded_steps().push(step);
    }

    /// Answer the step being worked on, one tool at a time, so a step that dies partway keeps
    /// the tools that ran.
    pub(crate) fn record_tool_result(&self, result: crate::responses::data::ToolResult) {
        if let Some(step) = self.recorded_steps().last_mut() {
            step.tool_results.push(result);
        }
    }

    /// The response the run had built by the time it ended, however it ended.
    pub(crate) fn recorded_response(&self) -> crate::responses::AgentResponse {
        use crate::responses::data::Meta;

        let steps = self.recorded_steps().clone();
        let usage = steps.iter().fold(TextUsage::default(), |total, step| total.add(&step.usage));
        let (text, meta) = match steps.last() {
            Some(last) => (last.text.clone(), last.meta.clone()),
            None => (String::new(), Meta::new(self.provider.name(), self.model.clone())),
        };
        crate::responses::AgentResponse::new(self.invocation_id.clone(), crate::responses::TextResponse::new(text, usage, meta).with_steps(steps))
    }

    pub(crate) async fn starting_step(
        &self,
        step_number: usize,
        is_final_step: bool,
        messages: &[Message],
        options: Option<&TextGenerationOptions>,
        model: &str,
    ) -> Result<(), Error> {
        dispatch(StartingStep {
            invocation_id: self.invocation_id.clone(),
            step_number,
            agent: self.agent.clone(),
            provider: self.provider.clone(),
            model: model.to_string(),
            is_final_step,
            messages: messages.to_vec(),
            options: options.cloned(),
        })
        .await
    }

    pub(crate) async fn step_completed(&self, step_number: usize, is_final_step: bool, response: &StepResponse, time: f64, model: &str) -> Result<(), Error> {
        dispatch(StepCompleted {
            invocation_id: self.invocation_id.clone(),
            step_number,
            agent: self.agent.clone(),
            provider: self.provider.clone(),
            model: model.to_string(),
            is_final_step,
            response: response.clone(),
            time,
        })
        .await
    }

    pub(crate) async fn step_failed(&self, step_number: usize, is_final_step: bool, error: &Error, time: f64, model: &str) -> Result<(), Error> {
        let usage = match error {
            Error::Stream(Some(event)) => event.usage,
            _ => None,
        };
        dispatch(StepFailed {
            invocation_id: self.invocation_id.clone(),
            step_number,
            agent: self.agent.clone(),
            provider: self.provider.clone(),
            model: model.to_string(),
            is_final_step,
            failure: error.into(),
            time,
            usage,
        })
        .await
    }

    pub(crate) async fn invoking_tool(&self, tool: &Arc<dyn Tool>, arguments: &Map<String, Value>, tool_invocation_id: &str) -> Result<(), Error> {
        dispatch(InvokingTool {
            invocation_id: self.invocation_id.clone(),
            tool_invocation_id: tool_invocation_id.to_string(),
            agent: self.agent.clone(),
            tool: tool.clone(),
            arguments: arguments.clone(),
        })
        .await
    }

    pub(crate) async fn tool_invoked(&self, tool: &Arc<dyn Tool>, arguments: &Map<String, Value>, result: &Value, tool_invocation_id: &str, time: f64) -> Result<(), Error> {
        dispatch(ToolInvoked {
            invocation_id: self.invocation_id.clone(),
            tool_invocation_id: tool_invocation_id.to_string(),
            agent: self.agent.clone(),
            tool: tool.clone(),
            arguments: arguments.clone(),
            result: result.clone(),
            time,
        })
        .await
    }

    pub(crate) async fn tool_failed(&self, tool: &Arc<dyn Tool>, arguments: &Map<String, Value>, error: &str, tool_invocation_id: &str, time: f64) -> Result<(), Error> {
        dispatch(ToolFailed {
            invocation_id: self.invocation_id.clone(),
            tool_invocation_id: tool_invocation_id.to_string(),
            agent: self.agent.clone(),
            tool: tool.clone(),
            arguments: arguments.clone(),
            error: error.to_string(),
            time,
        })
        .await
    }
}

/// Milliseconds since `started`.
pub(crate) fn elapsed_ms(started: std::time::Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1000.0
}

/// Defines an operation's events: one before each attempt, one after it succeeded, and one after
/// it failed (dispatched for every failed attempt, including those failover recovers from).
macro_rules! operation_events {
    ($prompt:ty, $response:ty, $starting:ident, $done:ident, $failed:ident, $what:literal) => {
        #[doc = concat!("`", stringify!($starting), "`: before a provider is asked for ", $what, ".")]
        #[derive(Debug, Clone)]
        pub struct $starting {
            pub invocation_id: String,
            pub provider: Arc<Provider>,
            pub model: String,
            pub prompt: $prompt,
        }

        #[doc = concat!("`", stringify!($done), "`: after a provider returned ", $what, ".")]
        #[derive(Debug, Clone)]
        pub struct $done {
            pub invocation_id: String,
            pub provider: Arc<Provider>,
            pub model: String,
            pub prompt: $prompt,
            pub response: $response,
        }

        #[doc = concat!("`", stringify!($failed), "`: a provider failed to return ", $what, ", once per failed attempt.")]
        #[derive(Debug, Clone)]
        pub struct $failed {
            pub invocation_id: String,
            pub provider: Arc<Provider>,
            pub model: String,
            pub prompt: $prompt,
            pub failure: Failure,
        }

        impl OperationEvents for $prompt {
            type Response = $response;

            async fn starting(&self, invocation_id: &str) -> Result<(), Error> {
                dispatch($starting { invocation_id: invocation_id.into(), provider: self.provider.clone(), model: self.model.clone(), prompt: self.clone() }).await
            }

            async fn done(&self, invocation_id: &str, response: &$response) -> Result<(), Error> {
                dispatch($done {
                    invocation_id: invocation_id.into(),
                    provider: self.provider.clone(),
                    model: self.model.clone(),
                    prompt: self.clone(),
                    response: response.clone(),
                })
                .await
            }

            async fn failed(&self, invocation_id: &str, error: &Error) -> Result<(), Error> {
                dispatch($failed {
                    invocation_id: invocation_id.into(),
                    provider: self.provider.clone(),
                    model: self.model.clone(),
                    prompt: self.clone(),
                    failure: error.into(),
                })
                .await
            }
        }
    };
}

/// The events an operation's prompt reports an attempt with.
pub(crate) trait OperationEvents: Sized {
    type Response;

    fn starting(&self, invocation_id: &str) -> impl std::future::Future<Output = Result<(), Error>> + Send;

    fn done(&self, invocation_id: &str, response: &Self::Response) -> impl std::future::Future<Output = Result<(), Error>> + Send;

    fn failed(&self, invocation_id: &str, error: &Error) -> impl std::future::Future<Output = Result<(), Error>> + Send;
}

/// PHP's `dispatchingFailure()` around one attempt: report it starting, then that it succeeded
/// or failed. A failing success listener's error is returned as is, never reported as the
/// operation failing.
pub(crate) async fn reporting<P, F>(prompt: &P, attempt: F) -> Result<P::Response, Error>
where
    P: OperationEvents,
    F: std::future::Future<Output = Result<P::Response, Error>>,
{
    let invocation_id = crate::support::uuid();
    prompt.starting(&invocation_id).await?;
    match attempt.await {
        Ok(response) => {
            prompt.done(&invocation_id, &response).await?;
            Ok(response)
        }
        Err(error) => {
            prompt.failed(&invocation_id, &error).await?;
            Err(error)
        }
    }
}

operation_events!(EmbeddingsPrompt, EmbeddingsResponse, GeneratingEmbeddings, EmbeddingsGenerated, EmbeddingsFailed, "embeddings");
operation_events!(ImagePrompt, ImageResponse, GeneratingImage, ImageGenerated, ImageFailed, "an image");
operation_events!(AudioPrompt, AudioResponse, GeneratingAudio, AudioGenerated, AudioFailed, "audio");
operation_events!(TranscriptionPrompt, TranscriptionResponse, GeneratingTranscription, TranscriptionGenerated, TranscriptionFailed, "a transcription");
operation_events!(RerankingPrompt, RerankingResponse, Reranking, Reranked, RerankingFailed, "a reranking");
operation_events!(ClassificationPrompt, ClassificationResponse, Classifying, Classified, ClassificationFailed, "a classification");

/// PHP's `dispatchingFailure()` for an operation without a prompt: dispatch `starting`, run the
/// attempt, then dispatch `done` with its result or `failed` with its error, which is returned.
pub(crate) async fn dispatching_failure<T, S, D, F>(
    starting: S,
    attempt: impl std::future::Future<Output = Result<T, Error>>,
    done: impl FnOnce(&T) -> D,
    failed: impl FnOnce(Failure) -> F,
) -> Result<T, Error>
where
    S: Send + Sync + 'static,
    D: Send + Sync + 'static,
    F: Send + Sync + 'static,
{
    dispatch(starting).await?;
    match attempt.await {
        Ok(result) => {
            dispatch(done(&result)).await?;
            Ok(result)
        }
        Err(error) => {
            dispatch(failed((&error).into())).await?;
            Err(error)
        }
    }
}

/// `StoringFile`: before a file is uploaded to a provider.
#[derive(Debug, Clone)]
pub struct StoringFile {
    pub invocation_id: String,
    pub provider: Arc<Provider>,
    pub file: crate::files::File,
}

/// `FileStored`: after a provider stored a file.
#[derive(Debug, Clone)]
pub struct FileStored {
    pub invocation_id: String,
    pub provider: Arc<Provider>,
    pub file: crate::files::File,
    pub response: crate::files::StoredFileResponse,
}

/// `StoringFileFailed`: a provider failed to store a file.
#[derive(Debug, Clone)]
pub struct StoringFileFailed {
    pub invocation_id: String,
    pub provider: Arc<Provider>,
    pub file: crate::files::File,
    pub failure: Failure,
}

/// `FileDeleted`: after a provider deleted a file.
#[derive(Debug, Clone)]
pub struct FileDeleted {
    pub invocation_id: String,
    pub provider: Arc<Provider>,
    pub file_id: String,
}

/// `CreatingStore`: before a provider is asked to create a vector store.
#[derive(Debug, Clone)]
pub struct CreatingStore {
    pub invocation_id: String,
    pub provider: Arc<Provider>,
    pub name: String,
    pub description: Option<String>,
    pub file_ids: Vec<String>,
    pub expires_when_idle_for: Option<std::time::Duration>,
}

/// `StoreCreated`: after a provider created a vector store.
#[derive(Debug, Clone)]
pub struct StoreCreated {
    pub invocation_id: String,
    pub provider: Arc<Provider>,
    pub name: String,
    pub description: Option<String>,
    pub file_ids: Vec<String>,
    pub expires_when_idle_for: Option<std::time::Duration>,
    pub store: crate::stores::Store,
}

/// `CreatingStoreFailed`: a provider failed to create a vector store.
#[derive(Debug, Clone)]
pub struct CreatingStoreFailed {
    pub invocation_id: String,
    pub provider: Arc<Provider>,
    pub name: String,
    pub description: Option<String>,
    pub file_ids: Vec<String>,
    pub expires_when_idle_for: Option<std::time::Duration>,
    pub failure: Failure,
}

/// `StoreDeleted`: after a provider deleted a vector store.
#[derive(Debug, Clone)]
pub struct StoreDeleted {
    pub invocation_id: String,
    pub provider: Arc<Provider>,
    pub store_id: String,
}

/// `AddingFileToStore`: before a file is added to a vector store.
#[derive(Debug, Clone)]
pub struct AddingFileToStore {
    pub invocation_id: String,
    pub provider: Arc<Provider>,
    pub store_id: String,
    pub file_id: String,
}

/// `FileAddedToStore`: after a file was added to a vector store as a document.
#[derive(Debug, Clone)]
pub struct FileAddedToStore {
    pub invocation_id: String,
    pub provider: Arc<Provider>,
    pub store_id: String,
    pub file_id: String,
    pub document_id: String,
}

/// `AddingFileToStoreFailed`: a provider failed to add a file to a vector store.
#[derive(Debug, Clone)]
pub struct AddingFileToStoreFailed {
    pub invocation_id: String,
    pub provider: Arc<Provider>,
    pub store_id: String,
    pub file_id: String,
    pub failure: Failure,
}

/// `RemovingFileFromStore`: before a document is removed from a vector store.
#[derive(Debug, Clone)]
pub struct RemovingFileFromStore {
    pub invocation_id: String,
    pub provider: Arc<Provider>,
    pub store_id: String,
    pub document_id: String,
}

/// `FileRemovedFromStore`: after a document was removed from a vector store.
#[derive(Debug, Clone)]
pub struct FileRemovedFromStore {
    pub invocation_id: String,
    pub provider: Arc<Provider>,
    pub store_id: String,
    pub document_id: String,
}

/// `RemovingFileFromStoreFailed`: a provider failed to remove a document from a vector store.
#[derive(Debug, Clone)]
pub struct RemovingFileFromStoreFailed {
    pub invocation_id: String,
    pub provider: Arc<Provider>,
    pub store_id: String,
    pub document_id: String,
    pub failure: Failure,
}

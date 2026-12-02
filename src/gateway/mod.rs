//! Gateways talk to a provider's API one step at a time; the [`text_loop`]
//! runs the tool loop on top of them.

pub mod fake;
pub mod options;
pub mod text_loop;

use std::sync::Arc;

use serde_json::{Map, Value};

pub use options::TextGenerationOptions;

use crate::approvals::PendingApproval;
use crate::messages::Message;
use crate::responses::RawResponse;
use crate::responses::data::{FinishReason, Meta, ProviderToolCall, TextUsage, ToolCall};
use crate::tool::Tool;
use crate::Error;

/// What a gateway returns for one step (PHP's `Laravel\Ai\Gateway\StepResponse`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StepResponse {
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: FinishReason,
    pub usage: TextUsage,
    pub meta: Meta,
    pub structured: Option<Value>,
    pub continuation_token: Option<String>,
    pub replay_blocks: Vec<Value>,
    pub pending_approvals: Vec<PendingApproval>,
    pub reasoning: String,
    pub provider_tool_calls: Vec<ProviderToolCall>,
    pub raw: Option<RawResponse>,
}

impl StepResponse {
    pub fn new(text: impl Into<String>, tool_calls: Vec<ToolCall>, finish_reason: FinishReason, usage: TextUsage, meta: Meta) -> Self {
        Self { text: text.into(), tool_calls, finish_reason, usage, meta, ..Default::default() }
    }
}

/// Where a step sits in the loop (PHP's `StepContext`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StepContext {
    pub step_number: usize,
    pub is_final_step: bool,
    pub continuation_token: Option<String>,
}

/// Everything a gateway needs to run one step.
#[derive(Clone)]
pub struct StepRequest {
    pub provider: Arc<crate::providers::Provider>,
    pub model: String,
    pub instructions: Option<String>,
    pub messages: Vec<Message>,
    pub tools: Vec<Arc<dyn Tool>>,
    /// The structured-output properties, as serialized JSON schema properties.
    pub schema: Option<Map<String, Value>>,
    pub options: Option<TextGenerationOptions>,
    pub timeout: Option<u64>,
    pub context: StepContext,
}

/// PHP's `StepTextGateway`.
#[async_trait::async_trait]
pub trait TextGateway: Send + Sync {
    async fn generate_text_step(&self, request: StepRequest) -> Result<StepResponse, Error>;
}

//! Gateways talk to a provider's API one step at a time; the [`text_loop`]
//! runs the tool loop on top of them.

pub mod fake;
pub(crate) mod http;
pub mod anthropic;
pub mod cohere;
pub mod elevenlabs;
pub mod deepseek;
pub mod voyageai;
pub mod gemini;
pub mod groq;
pub mod jina;
pub mod mistral;
pub mod ollama;
pub mod openai;
pub mod openai_compatible;
pub mod openrouter;
pub mod open_responses;
pub mod options;
mod structured;
pub mod approvals;
pub mod text_loop;
pub mod typesafe;
pub mod xai;
pub mod azure;
pub mod bedrock;
pub mod laravel_cloud;
pub mod concerns;

pub use structured::decode_structured_output;

use std::sync::Arc;

use laravel::stream::{BoxStream, StreamExt};
use serde_json::{Map, Value};

pub use options::TextGenerationOptions;

use crate::approvals::PendingApproval;
use crate::json_schema::Type;
use crate::messages::Message;
use crate::responses::RawResponse;
use crate::responses::data::{FinishReason, Meta, ProviderToolCall, TextUsage, ToolCall};
use crate::tool::Tool;
use crate::Error;
use crate::streaming::StepItem;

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
    /// The structured-output properties the agent declared.
    pub schema: Option<SchemaProperties>,
    pub options: Option<TextGenerationOptions>,
    pub timeout: Option<u64>,
    pub context: StepContext,
}

/// The properties of a structured-output schema, in declaration order.
pub type SchemaProperties = Vec<(String, Type)>;

/// Serialize schema properties to their JSON schema form, keyed by name.
pub fn serialize_properties(properties: &[(String, Type)]) -> Map<String, Value> {
    let object = crate::json_schema::JsonSchema::object(properties.iter().cloned()).to_value();
    object.get("properties").and_then(Value::as_object).cloned().unwrap_or_default()
}

/// PHP's `StepTextGateway`.
#[async_trait::async_trait]
pub trait TextGateway: Send + Sync + 'static {
    async fn generate_text_step(&self, request: StepRequest) -> Result<StepResponse, Error>;

    /// Stream one step. Gateways that cannot stream run the step whole, and the loop
    /// describes its response with events.
    fn generate_stream_step(self: Arc<Self>, _invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
        laravel::stream::try_stream! {
            let response = self.generate_text_step(request).await?;
            yield StepItem::Unstreamed(response);
        }
        .boxed()
    }

    /// Whether this gateway's provider runs `tool` itself (PHP's `Supports*` provider
    /// contracts). The built-in drivers answer through [`crate::providers::Provider`]; a gateway
    /// registered with `AiManager::extend` answers here.
    fn supports_provider_tool(&self, _tool: crate::provider_tools::ProviderTool<'_>) -> bool {
        false
    }
}

//! PHP's `FakeTextGateway`: canned responses for `Agent::fake()`.

use std::sync::{Arc, Mutex};

use serde_json::Value;

use super::{StepRequest, StepResponse, TextGateway};
use crate::messages::Message;
use crate::providers::Provider;
use crate::responses::data::{FinishReason, Meta, TextUsage, ToolCall};
use crate::responses::{AgentResponse, TextResponse};
use crate::{Error, files::Attachment};

type Responder = dyn Fn(&str, &[Attachment]) -> FakeResponse + Send + Sync;

/// One canned response. Strings become text, JSON values structured output.
#[derive(Clone)]
pub enum FakeResponse {
    Text(String),
    Structured(Value),
    Response(TextResponse),
    Agent(AgentResponse),
    ToolCall(ToolCall),
    Closure(Arc<Responder>),
}

impl From<&str> for FakeResponse {
    fn from(text: &str) -> Self {
        FakeResponse::Text(text.into())
    }
}

impl From<String> for FakeResponse {
    fn from(text: String) -> Self {
        FakeResponse::Text(text)
    }
}

impl From<Value> for FakeResponse {
    fn from(value: Value) -> Self {
        match value {
            Value::String(text) => FakeResponse::Text(text),
            other => FakeResponse::Structured(other),
        }
    }
}

impl From<TextResponse> for FakeResponse {
    fn from(response: TextResponse) -> Self {
        FakeResponse::Response(response)
    }
}

impl From<AgentResponse> for FakeResponse {
    fn from(response: AgentResponse) -> Self {
        FakeResponse::Agent(response)
    }
}

impl From<ToolCall> for FakeResponse {
    fn from(call: ToolCall) -> Self {
        FakeResponse::ToolCall(call)
    }
}

impl FakeResponse {
    /// A response computed from the prompt, like PHP's `fn (string $prompt) => ...`.
    pub fn using<R: Into<FakeResponse>>(f: impl Fn(&str) -> R + Send + Sync + 'static) -> Self {
        FakeResponse::Closure(Arc::new(move |prompt, _| f(prompt).into()))
    }

    /// Like [`FakeResponse::using`], with the prompt's attachments.
    pub fn using_attachments<R: Into<FakeResponse>>(f: impl Fn(&str, &[Attachment]) -> R + Send + Sync + 'static) -> Self {
        FakeResponse::Closure(Arc::new(move |prompt, attachments| f(prompt, attachments).into()))
    }
}

/// Responses in order, or one closure for every prompt.
#[derive(Clone)]
pub enum FakeResponses {
    List(Vec<FakeResponse>),
    Each(Arc<Responder>),
}

impl Default for FakeResponses {
    fn default() -> Self {
        FakeResponses::List(Vec::new())
    }
}

impl<R: Into<FakeResponse>, const N: usize> From<[R; N]> for FakeResponses {
    fn from(list: [R; N]) -> Self {
        FakeResponses::List(list.into_iter().map(Into::into).collect())
    }
}

impl<R: Into<FakeResponse>> From<Vec<R>> for FakeResponses {
    fn from(list: Vec<R>) -> Self {
        FakeResponses::List(list.into_iter().map(Into::into).collect())
    }
}

impl From<()> for FakeResponses {
    fn from(_: ()) -> Self {
        FakeResponses::default()
    }
}

impl FakeResponses {
    pub fn each<R: Into<FakeResponse>>(f: impl Fn(&str) -> R + Send + Sync + 'static) -> Self {
        FakeResponses::Each(Arc::new(move |prompt, _| f(prompt).into()))
    }
}

pub struct FakeTextGateway {
    responses: FakeResponses,
    index: Mutex<usize>,
    prevent_stray_prompts: Mutex<bool>,
}

impl FakeTextGateway {
    pub fn new(responses: FakeResponses) -> Self {
        Self { responses, index: Mutex::new(0), prevent_stray_prompts: Mutex::new(false) }
    }

    pub fn prevent_stray_prompts(&self, prevent: bool) {
        *self.prevent_stray_prompts.lock().unwrap() = prevent;
    }

    fn next_step(&self, provider: &Provider, model: &str, messages: &[Message], schema: Option<&serde_json::Map<String, Value>>) -> Result<StepResponse, Error> {
        let (prompt, attachments) = messages
            .iter()
            .rev()
            .find_map(|m| match m {
                Message::User(u) => Some((u.content.clone(), u.attachments.clone())),
                _ => None,
            })
            .unwrap_or_default();

        let response = {
            let mut index = self.index.lock().unwrap();
            let response = match &self.responses {
                FakeResponses::List(list) => list.get(*index).cloned(),
                FakeResponses::Each(f) => Some(f(&prompt, &attachments)),
            };
            *index += 1;
            response
        };

        let marshalled = self.marshal(response, provider, model, &prompt, &attachments, schema)?;
        Ok(to_step_response(marshalled, provider, model))
    }

    fn marshal(
        &self,
        response: Option<FakeResponse>,
        provider: &Provider,
        model: &str,
        prompt: &str,
        attachments: &[Attachment],
        schema: Option<&serde_json::Map<String, Value>>,
    ) -> Result<FakeResponse, Error> {
        let response = match response {
            Some(response) => response,
            None => {
                if *self.prevent_stray_prompts.lock().unwrap() {
                    return Err(Error::Runtime(format!(
                        "Attempted prompt [{}] without a fake agent response.",
                        crate::support::words(prompt, 10)
                    )));
                }
                match schema {
                    None => FakeResponse::Text(format!("Fake response for prompt: {}", crate::support::words(prompt, 10))),
                    Some(properties) => FakeResponse::Structured(crate::testing::fake_data_for_object(properties)),
                }
            }
        };
        let meta = Meta::new(provider.name(), model);
        Ok(match response {
            FakeResponse::Text(text) => FakeResponse::Response(TextResponse::new(text, TextUsage::default(), meta)),
            FakeResponse::Structured(value) => {
                let text = crate::support::json_encode(&value);
                FakeResponse::Response(TextResponse::structured(value, text, TextUsage::default(), meta))
            }
            FakeResponse::Closure(f) => {
                return self.marshal(Some(f(prompt, attachments)), provider, model, prompt, attachments, schema);
            }
            other => other,
        })
    }
}

fn to_step_response(response: FakeResponse, provider: &Provider, model: &str) -> StepResponse {
    let (response, is_agent) = match response {
        FakeResponse::ToolCall(call) => {
            return StepResponse::new("", vec![call], FinishReason::ToolCalls, TextUsage::default(), Meta::new(provider.name(), model));
        }
        FakeResponse::Agent(agent) => (agent.response, true),
        FakeResponse::Response(response) => (response, false),
        _ => unreachable!("marshalled responses are resolved"),
    };
    let raw = response.raw.clone();
    let step = if let Some(structured) = response.structured.clone() {
        StepResponse { structured: Some(structured), ..StepResponse::new(response.text, vec![], FinishReason::Stop, response.usage, response.meta) }
    } else if response.has_pending_approvals() {
        let calls = response
            .pending_approvals
            .iter()
            .map(|a| ToolCall::new(a.id.clone(), a.tool.clone(), a.arguments.clone()))
            .collect();
        StepResponse {
            pending_approvals: response.pending_approvals.clone(),
            ..StepResponse::new(response.text, calls, FinishReason::ToolCalls, response.usage, response.meta)
        }
    } else {
        StepResponse {
            reasoning: if is_agent { response.reasoning.clone() } else { String::new() },
            ..StepResponse::new(response.text, vec![], FinishReason::Stop, response.usage, response.meta)
        }
    };
    StepResponse { raw, ..step }
}

#[async_trait::async_trait]
impl TextGateway for FakeTextGateway {
    async fn generate_text_step(&self, request: StepRequest) -> Result<StepResponse, Error> {
        self.next_step(&request.provider, &request.model, &request.messages, request.schema.as_deref().map(super::serialize_properties).as_ref())
    }
}

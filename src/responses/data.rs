//! Ports of `Laravel\Ai\Responses\Data`. Serialized field order matches PHP's `toArray()`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Token usage for any operation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

impl Usage {
    pub fn total_tokens(&self) -> u64 {
        self.input_tokens + self.output_tokens
    }
}

/// Token usage for text generation, including cache and reasoning tokens.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextUsage {
    #[serde(default)]
    pub input_tokens: u64,
    #[serde(default)]
    pub output_tokens: u64,
    #[serde(default)]
    pub cache_read_input_tokens: Option<u64>,
    #[serde(default)]
    pub cache_write_input_tokens: Option<u64>,
    #[serde(default)]
    pub reasoning_tokens: Option<u64>,
}

impl TextUsage {
    pub fn new(input_tokens: u64, output_tokens: u64) -> Self {
        Self { input_tokens, output_tokens, ..Self::default() }
    }

    pub fn total_tokens(&self) -> u64 {
        self.input_tokens + self.output_tokens
    }

    pub fn uncached_input_tokens(&self) -> i64 {
        self.input_tokens as i64
            - self.cache_read_input_tokens.unwrap_or(0) as i64
            - self.cache_write_input_tokens.unwrap_or(0) as i64
    }

    pub fn add(&self, other: &TextUsage) -> TextUsage {
        fn sum(a: Option<u64>, b: Option<u64>) -> Option<u64> {
            if a.is_none() && b.is_none() { None } else { Some(a.unwrap_or(0) + b.unwrap_or(0)) }
        }
        TextUsage {
            input_tokens: self.input_tokens + other.input_tokens,
            output_tokens: self.output_tokens + other.output_tokens,
            cache_read_input_tokens: sum(self.cache_read_input_tokens, other.cache_read_input_tokens),
            cache_write_input_tokens: sum(self.cache_write_input_tokens, other.cache_write_input_tokens),
            reasoning_tokens: sum(self.reasoning_tokens, other.reasoning_tokens),
        }
    }

    pub fn from_value(data: &Value) -> Self {
        serde_json::from_value(data.clone()).unwrap_or_default()
    }

    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).expect("usage serializes")
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UrlCitation {
    pub url: String,
    pub title: Option<String>,
    pub start_index: Option<u64>,
    pub end_index: Option<u64>,
}

impl UrlCitation {
    pub fn new(url: impl Into<String>, title: Option<&str>) -> Self {
        Self { url: url.into(), title: title.map(str::to_string), start_index: None, end_index: None }
    }
}

/// Which provider and model produced a response, and what it cited.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Meta {
    pub provider: Option<String>,
    pub model: Option<String>,
    #[serde(default)]
    pub citations: Vec<UrlCitation>,
}

impl Meta {
    pub fn new(provider: impl Into<String>, model: impl Into<String>) -> Self {
        Self { provider: Some(provider.into()), model: Some(model.into()), citations: Vec::new() }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    #[default]
    Stop,
    ToolCalls,
    Continue,
    Length,
    ContentFilter,
    Error,
    Cancelled,
    Unknown,
}

impl FinishReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::ToolCalls => "tool_calls",
            FinishReason::Continue => "continue",
            FinishReason::Length => "length",
            FinishReason::ContentFilter => "content_filter",
            FinishReason::Error => "error",
            FinishReason::Cancelled => "cancelled",
            FinishReason::Unknown => "unknown",
        }
    }
}

/// A function call the model asked for.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Map<String, Value>,
    #[serde(default)]
    pub result_id: Option<String>,
    #[serde(default)]
    pub reasoning_id: Option<String>,
    #[serde(default)]
    pub reasoning_summary: Option<Value>,
    #[serde(default)]
    pub reasoning_encrypted_content: Option<String>,
    #[serde(default)]
    pub thought_signature: Option<String>,
}

impl ToolCall {
    pub fn new(id: impl Into<String>, name: impl Into<String>, arguments: Map<String, Value>) -> Self {
        Self { id: id.into(), name: name.into(), arguments, ..Self::default() }
    }

    pub fn with_result_id(mut self, result_id: impl Into<String>) -> Self {
        self.result_id = Some(result_id.into());
        self
    }

    /// The reasoning item that preceded this call, as OpenAI reports it.
    pub fn with_reasoning(mut self, id: impl Into<String>, summary: Value) -> Self {
        self.reasoning_id = Some(id.into());
        self.reasoning_summary = Some(summary);
        self
    }
}

/// The outcome of running a tool call.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ToolResult {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub arguments: Map<String, Value>,
    pub result: Value,
    #[serde(default)]
    pub result_id: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub denied: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub failed: bool,
}

impl ToolResult {
    pub fn new(id: impl Into<String>, name: impl Into<String>, arguments: Map<String, Value>, result: impl Into<Value>) -> Self {
        Self { id: id.into(), name: name.into(), arguments, result: result.into(), ..Self::default() }
    }

    pub fn with_result_id(mut self, result_id: impl Into<String>) -> Self {
        self.result_id = Some(result_id.into());
        self
    }

    pub fn successful(&self) -> bool {
        !self.denied && !self.failed
    }

    pub fn error(&self) -> Option<&str> {
        if self.successful() { None } else { self.result.as_str() }
    }

    /// The result as text, as providers receive it.
    pub fn text(&self) -> String {
        match &self.result {
            Value::String(s) => s.clone(),
            Value::Array(_) | Value::Object(_) => crate::support::json_encode(&self.result),
            Value::Null => String::new(),
            Value::Bool(b) => if *b { "1".into() } else { String::new() },
            Value::Number(n) => n.to_string(),
        }
    }
}

/// A built-in provider tool call, such as a web search the provider ran itself.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub data: Map<String, Value>,
}

/// One round trip with the model, with the tools it ran.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Step {
    pub text: String,
    pub tool_calls: Vec<ToolCall>,
    pub tool_results: Vec<ToolResult>,
    pub finish_reason: FinishReason,
    pub usage: TextUsage,
    pub meta: Meta,
    pub reasoning: String,
    pub replay_blocks: Vec<Value>,
    #[serde(default)]
    pub provider_tool_calls: Vec<ProviderToolCall>,
    /// The provider's HTTP response for this step; never serialized.
    #[serde(skip)]
    pub raw: Option<super::RawResponse>,
}

/// PHP's `StructuredStep`: a step that also carries the structured output it produced. It reads
/// as its [`Step`], and serializes as the step with a `structured` key.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StructuredStep {
    #[serde(flatten)]
    pub step: Step,
    pub structured: Map<String, Value>,
}

impl StructuredStep {
    pub fn new(step: Step, structured: Map<String, Value>) -> Self {
        Self { step, structured }
    }
}

impl std::ops::Deref for StructuredStep {
    type Target = Step;

    fn deref(&self) -> &Step {
        &self.step
    }
}

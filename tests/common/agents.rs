//! Ports of tests/Fixtures/Agents. PHP attributes become trait method overrides.

use std::sync::Arc;

use laravel_ai_rs::agent::ProviderSelection;
use laravel_ai_rs::json_schema::{JsonSchema, Type};
use laravel_ai_rs::{Agent, Lab, Tool, ToolChoice};
use serde_json::{Map, Value, json};

use super::tools::{ApprovableNumberGenerator, FixedNumberGenerator, NamedTool, RandomNumberGenerator};

fn options(value: Value) -> Option<Map<String, Value>> {
    value.as_object().cloned()
}

#[derive(Default, Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct AssistantAgent;

impl Agent for AssistantAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that responds extremely concisely to all queries.".into()
    }
}

/// `#[ToolChoice(ToolChoice::required)]`
pub struct AttributeToolChoiceAgent;

impl Agent for AttributeToolChoiceAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(RandomNumberGenerator::default())]
    }

    fn tool_choice(&self) -> Option<ToolChoice> {
        Some(ToolChoice::required())
    }
}

#[derive(Default)]
pub struct ToolChoiceAgent {
    pub choice: Option<ToolChoice>,
}

impl ToolChoiceAgent {
    pub fn new(choice: ToolChoice) -> Self {
        Self { choice: Some(choice) }
    }
}

impl Agent for ToolChoiceAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn tool_choice(&self) -> Option<ToolChoice> {
        self.choice.clone()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(RandomNumberGenerator::default()), Arc::new(NamedTool::new("custom_named_tool"))]
    }
}

/// `#[MaxSteps(10)] #[MaxTokens(4096)] #[Temperature(0.7)] #[TopP(0.8)] #[Provider('anthropic')]`
pub struct AttributeAgent;

impl Agent for AttributeAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn max_steps(&self) -> Option<u32> {
        Some(10)
    }

    fn max_tokens(&self) -> Option<u32> {
        Some(4096)
    }

    fn temperature(&self) -> Option<f64> {
        Some(0.7)
    }

    fn top_p(&self) -> Option<f64> {
        Some(0.8)
    }

    fn provider(&self) -> Option<ProviderSelection> {
        Some("anthropic".into())
    }
}

/// `#[Strict]`
pub struct StructuredAgent;

impl Agent for StructuredAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that uses structured output and knows about periodic table element symbols.".into()
    }

    fn schema(&self) -> Option<Vec<(String, laravel_ai_rs::json_schema::Type)>> {
        Some(vec![("symbol".into(), laravel_ai_rs::json_schema::JsonSchema::string().required())])
    }

    fn strict(&self) -> bool {
        true
    }
}

pub struct EmptySchemaStructuredAgent;

impl Agent for EmptySchemaStructuredAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn schema(&self) -> Option<Vec<(String, laravel_ai_rs::json_schema::Type)>> {
        Some(vec![])
    }
}

pub struct NestedStructuredAgent;

impl Agent for NestedStructuredAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that knows about periodic table elements.".into()
    }

    fn schema(&self) -> Option<Vec<(String, Type)>> {
        Some(vec![(
            "elements".into(),
            JsonSchema::array().required().items(JsonSchema::object([
                ("atomicNumber", JsonSchema::integer().required()),
                ("symbol", JsonSchema::string().required()),
            ])),
        )])
    }
}

#[derive(Default)]
pub struct ToolUsingAgent {
    pub fixed: bool,
    pub tool_throws_exception: bool,
}

impl ToolUsingAgent {
    pub fn fixed() -> Self {
        Self { fixed: true, tool_throws_exception: false }
    }
}

impl Agent for ToolUsingAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that uses structured output and generates random numbers using the tool available to you. Always use the tool to get a cryptographically secure random number.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        if self.fixed {
            vec![Arc::new(FixedNumberGenerator { throws_exception: self.tool_throws_exception })]
        } else {
            vec![Arc::new(RandomNumberGenerator { throws_exception: self.tool_throws_exception })]
        }
    }

    fn schema(&self) -> Option<Vec<(String, Type)>> {
        Some(vec![("number".into(), JsonSchema::integer().required())])
    }
}

/// `#[MaxSteps(10)]`
pub struct MultiStepToolAgent;

impl Agent for MultiStepToolAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that generates numbers.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(FixedNumberGenerator::default())]
    }

    fn max_steps(&self) -> Option<u32> {
        Some(10)
    }
}

pub struct ProviderOptionsAgent;

impl Agent for ProviderOptionsAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn provider_options(&self, provider: &str) -> Option<Map<String, Value>> {
        let penalties = json!({"frequency_penalty": 0.5, "presence_penalty": 0.3});
        options(match Lab::try_from_str(provider)? {
            Lab::OpenAI => json!({"reasoning": {"effort": "high"}, "frequency_penalty": 0.5, "presence_penalty": 0.3}),
            Lab::Anthropic => json!({"thinking": {"type": "enabled", "budget_tokens": 10000}}),
            Lab::Azure | Lab::XAI | Lab::Groq | Lab::Mistral | Lab::OpenRouter | Lab::DeepSeek => penalties,
            Lab::Cohere => json!({"k": 40, "safety_mode": "CONTEXTUAL"}),
            Lab::Ollama => json!({"top_k": 40, "repeat_penalty": 1.1}),
            Lab::Gemini => json!({"thinking_level": "high"}),
            Lab::Bedrock => json!({
                "additionalModelRequestFields": {"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}},
                "guardrailConfig": {"guardrailIdentifier": "gr-1", "guardrailVersion": "1"},
            }),
            _ => json!({}),
        })
    }
}

pub struct ProviderOptionsWithToolsAgent;

impl Agent for ProviderOptionsWithToolsAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that generates numbers.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(FixedNumberGenerator::default())]
    }

    fn provider_options(&self, provider: &str) -> Option<Map<String, Value>> {
        options(match Lab::try_from_str(provider)? {
            Lab::Anthropic => json!({"thinking": {"type": "enabled", "budget_tokens": 10000}}),
            Lab::OpenAI => json!({"reasoning": {"effort": "high"}, "frequency_penalty": 0.5}),
            Lab::Azure | Lab::XAI | Lab::Groq | Lab::Mistral | Lab::OpenRouter | Lab::DeepSeek => json!({"frequency_penalty": 0.5}),
            Lab::Cohere => json!({"k": 40}),
            Lab::Ollama => json!({"top_k": 40}),
            Lab::Gemini => json!({"thinking_level": "high"}),
            _ => json!({}),
        })
    }
}

pub struct StructuredWithThinkingAgent;

impl Agent for StructuredWithThinkingAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that uses structured output.".into()
    }

    fn schema(&self) -> Option<Vec<(String, Type)>> {
        Some(vec![("name".into(), JsonSchema::string().required()), ("age".into(), JsonSchema::integer().required())])
    }

    fn provider_options(&self, provider: &str) -> Option<Map<String, Value>> {
        options(match Lab::try_from_str(provider)? {
            Lab::Anthropic => json!({"thinking": {"type": "enabled", "budget_tokens": 10000}, "output_config": {"effort": "low"}}),
            Lab::OpenAI => json!({"reasoning": {"effort": "low"}, "text": {"verbosity": "low"}}),
            _ => json!({}),
        })
    }
}

/// `#[Provider('openai')]`
pub struct OpenAiAgent;

impl Agent for OpenAiAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn provider(&self) -> Option<ProviderSelection> {
        Some("openai".into())
    }
}

/// `Tests\Fixtures\Agents\OpenAiToolSearchAgent`.
pub struct OpenAiToolSearchAgent;

impl Agent for OpenAiToolSearchAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![
            Arc::new(super::tools::NonStrictTool),
            Arc::new(laravel_ai_rs::provider_tools::ToolSearch::new([Arc::new(super::tools::DeferredTool) as Arc<dyn Tool>])),
        ]
    }

    fn provider(&self) -> Option<ProviderSelection> {
        Some("openai".into())
    }

    fn model(&self) -> Option<String> {
        Some("gpt-5.4".into())
    }
}

/// `Tests\Fixtures\Agents\ThinkingToolChoiceAgent`.
pub struct ThinkingToolChoiceAgent;

impl Agent for ThinkingToolChoiceAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn tool_choice(&self) -> Option<ToolChoice> {
        Some(ToolChoice::required())
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(RandomNumberGenerator::default())]
    }

    fn provider_options(&self, _provider: &str) -> Option<Map<String, Value>> {
        options(json!({"thinking": {"type": "enabled", "budget_tokens": 10000}}))
    }
}

/// `Tests\Fixtures\Agents\ConstrainedStructuredAgent`.
pub struct ConstrainedStructuredAgent;

impl Agent for ConstrainedStructuredAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that uses structured output.".into()
    }

    fn schema(&self) -> Option<Vec<(String, Type)>> {
        Some(vec![
            ("score".into(), JsonSchema::integer().required().min(1).max(10)),
            ("summary".into(), JsonSchema::string().required().min(1).max(280)),
            ("tags".into(), JsonSchema::array().required().items(JsonSchema::string().max(20)).min(1).max(5)),
        ])
    }
}

/// `#[Provider('anthropic')]`
pub struct AnthropicAgent;

impl Agent for AnthropicAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn provider(&self) -> Option<ProviderSelection> {
        Some("anthropic".into())
    }
}

/// `Tests\Fixtures\Agents\AnthropicToolSearchAgent`.
pub struct AnthropicToolSearchAgent;

impl Agent for AnthropicToolSearchAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![
            Arc::new(super::tools::NonStrictTool),
            Arc::new(laravel_ai_rs::provider_tools::ToolSearch::new([Arc::new(super::tools::DeferredTool) as Arc<dyn Tool>])),
        ]
    }

    fn provider(&self) -> Option<ProviderSelection> {
        Some("anthropic".into())
    }

    fn model(&self) -> Option<String> {
        Some("claude-opus-4-8".into())
    }
}

/// `Tests\Fixtures\Agents\GeminiAgent`.
pub struct GeminiAgent;

impl Agent for GeminiAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }
}

/// `Tests\Fixtures\Agents\NullableStructuredAgent`.
pub struct NullableStructuredAgent;

impl Agent for NullableStructuredAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that knows about periodic table elements and their properties.".into()
    }

    fn schema(&self) -> Option<Vec<(String, Type)>> {
        Some(vec![
            ("symbol".into(), JsonSchema::string().required()),
            ("meltingPoint".into(), JsonSchema::number().nullable().required()),
            ("boilingPoint".into(), JsonSchema::number().nullable().required()),
        ])
    }
}

/// `Tests\Fixtures\Agents\StoredToolAgent`.
#[derive(Default)]
pub struct StoredToolAgent {
    pub options: Map<String, Value>,
}

impl Agent for StoredToolAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that generates numbers.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(FixedNumberGenerator::default())]
    }

    fn max_steps(&self) -> Option<u32> {
        Some(5)
    }

    fn provider_options(&self, _provider: &str) -> Option<Map<String, Value>> {
        let mut options = Map::new();
        options.insert("store".into(), true.into());
        options.extend(self.options.clone());
        Some(options)
    }
}

/// tests/Fixtures/Agents/ResearchAgent.php
#[allow(dead_code)]
pub struct ResearchAgent;

impl Agent for ResearchAgent {
    fn instructions(&self) -> String {
        "You are a research agent. Summarize your findings concisely.".into()
    }

    fn name(&self) -> String {
        "research_agent".into()
    }

    fn description(&self) -> Option<String> {
        Some("Research a topic in depth and return a summary.".into())
    }
}

/// tests/Fixtures/Agents/DelegatingAgent.php
#[allow(dead_code)]
pub struct DelegatingAgent;

impl Agent for DelegatingAgent {
    fn instructions(&self) -> String {
        "You are a project manager that delegates research tasks to your research_agent sub-agent.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![laravel_ai_rs::AgentTool::of(ResearchAgent)]
    }
}

/// tests/Fixtures/Agents/MiddleManagerAgent.php
#[allow(dead_code)]
pub struct MiddleManagerAgent;

impl Agent for MiddleManagerAgent {
    fn instructions(&self) -> String {
        "You are a middle manager that breaks down tasks and delegates to the research_agent sub-agent.".into()
    }

    fn name(&self) -> String {
        "middle_manager".into()
    }

    fn description(&self) -> Option<String> {
        Some("Delegate specialized research tasks to the research agent.".into())
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![laravel_ai_rs::AgentTool::of(ResearchAgent)]
    }
}

/// tests/Fixtures/Agents/OrchestratorAgent.php
#[allow(dead_code)]
pub struct OrchestratorAgent;

impl Agent for OrchestratorAgent {
    fn instructions(&self) -> String {
        "You are an orchestrator that breaks down complex tasks and delegates to the middle_manager sub-agent.".into()
    }

    fn name(&self) -> String {
        "orchestrator".into()
    }

    fn description(&self) -> Option<String> {
        Some("Orchestrate complex tasks by delegating to specialized sub-agents.".into())
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![laravel_ai_rs::AgentTool::of(MiddleManagerAgent)]
    }
}

/// tests/Fixtures/Agents/ThrowingToolAgent.php
#[allow(dead_code)]
pub struct ThrowingToolAgent;

impl Agent for ThrowingToolAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that always uses the available tool to generate a number.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(super::tools::FixedNumberGenerator { throws_exception: true })]
    }
}

/// tests/Fixtures/Agents/RememberingAssistantAgent.php
#[derive(Default)]
#[allow(dead_code)]
pub struct RememberingAssistantAgent {
    pub conversation: laravel_ai_rs::conversations::Conversation,
}

impl Agent for RememberingAssistantAgent {
    fn instructions(&self) -> String {
        AssistantAgent.instructions()
    }

    fn conversation(&self) -> Option<&laravel_ai_rs::conversations::Conversation> {
        Some(&self.conversation)
    }
}

/// tests/Fixtures/Agents/RememberingToolUsingAgent.php: `#[MaxSteps(4)]`
#[derive(Default)]
#[allow(dead_code)]
pub struct RememberingToolUsingAgent {
    pub conversation: laravel_ai_rs::conversations::Conversation,
}

impl Agent for RememberingToolUsingAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that always uses the available tool to generate a number.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(FixedNumberGenerator { throws_exception: false })]
    }

    fn max_steps(&self) -> Option<u32> {
        Some(4)
    }

    fn conversation(&self) -> Option<&laravel_ai_rs::conversations::Conversation> {
        Some(&self.conversation)
    }
}

/// tests/Fixtures/Agents/ConversationalAgent.php
#[derive(serde::Serialize, serde::Deserialize)]
pub struct ConversationalAgent;

impl Agent for ConversationalAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that responds extremely concisely to all queries.".into()
    }

    fn conversational(&self) -> bool {
        true
    }

    fn messages(&self) -> Vec<laravel_ai_rs::messages::Message> {
        vec![laravel_ai_rs::messages::Message::user("My name is Taylor Otwell")]
    }
}

/// tests/Fixtures/Agents/RememberingApprovableAgent.php
#[derive(Default)]
#[allow(dead_code)]
pub struct RememberingApprovableAgent {
    pub conversation: laravel_ai_rs::conversations::Conversation,
}

impl Agent for RememberingApprovableAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that always uses the available tool to generate a number.".into()
    }

    fn conversation(&self) -> Option<&laravel_ai_rs::conversations::Conversation> {
        Some(&self.conversation)
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(ApprovableNumberGenerator)]
    }
}

/// tests/Fixtures/Agents/RememberingMultiStepApprovableAgent.php
#[derive(Default)]
#[allow(dead_code)]
pub struct RememberingMultiStepApprovableAgent {
    pub conversation: laravel_ai_rs::conversations::Conversation,
}

impl Agent for RememberingMultiStepApprovableAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that generates a number, then generates a gated number.".into()
    }

    fn conversation(&self) -> Option<&laravel_ai_rs::conversations::Conversation> {
        Some(&self.conversation)
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(FixedNumberGenerator { throws_exception: false }), Arc::new(ApprovableNumberGenerator)]
    }
}

/// tests/Fixtures/Agents/RememberingStructuredApprovableAgent.php
#[derive(Default)]
#[allow(dead_code)]
pub struct RememberingStructuredApprovableAgent {
    pub conversation: laravel_ai_rs::conversations::Conversation,
}

impl Agent for RememberingStructuredApprovableAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that always uses the available tool to generate a number.".into()
    }

    fn conversation(&self) -> Option<&laravel_ai_rs::conversations::Conversation> {
        Some(&self.conversation)
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(ApprovableNumberGenerator)]
    }

    fn schema(&self) -> Option<Vec<(String, Type)>> {
        Some(vec![("number".into(), JsonSchema::integer().required())])
    }
}

/// tests/Fixtures/Agents/RememberingFailingToolAgent.php
#[derive(Default)]
#[allow(dead_code)]
pub struct RememberingFailingToolAgent {
    pub conversation: laravel_ai_rs::conversations::Conversation,
}

impl Agent for RememberingFailingToolAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that reads the secret code and then generates a number.".into()
    }

    fn conversation(&self) -> Option<&laravel_ai_rs::conversations::Conversation> {
        Some(&self.conversation)
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(super::tools::SecretCodeGenerator), Arc::new(FixedNumberGenerator { throws_exception: true })]
    }
}

/// tests/Fixtures/Agents/SupportTitleAgent.php: `#[Model('llama-3.1-8b-instant')]`.
#[derive(Default)]
#[allow(dead_code)]
pub struct SupportTitleAgent;

impl Agent for SupportTitleAgent {
    fn instructions(&self) -> String {
        "Title this support thread in 3-6 words, naming the product area first.".into()
    }

    fn model(&self) -> Option<String> {
        Some("llama-3.1-8b-instant".into())
    }
}

/// tests/Fixtures/Agents/NamedToolAgent.php
#[allow(dead_code)]
pub struct NamedToolAgent {
    pub tool_name: String,
}

impl Default for NamedToolAgent {
    fn default() -> Self {
        Self { tool_name: "custom_named_tool".into() }
    }
}

impl Agent for NamedToolAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(NamedTool::new(&self.tool_name))]
    }
}

/// tests/Fixtures/Agents/NonBroadcastingTextAgent.php: `#[WithoutBroadcasting(TextDelta::class)]`
#[derive(Default, serde::Serialize, serde::Deserialize)]
pub struct NonBroadcastingTextAgent;

impl Agent for NonBroadcastingTextAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn without_broadcasting(&self) -> Option<laravel_ai_rs::streaming::WithoutBroadcasting> {
        laravel_ai_rs::streaming::WithoutBroadcasting::new(["text_delta"]).ok()
    }
}

/// tests/Fixtures/Agents/NonBroadcastingToolAgent.php:
/// `#[WithoutBroadcasting(ToolResult::class, ToolCall::class)]`
#[derive(Default, serde::Serialize, serde::Deserialize)]
pub struct NonBroadcastingToolAgent;

impl Agent for NonBroadcastingToolAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn without_broadcasting(&self) -> Option<laravel_ai_rs::streaming::WithoutBroadcasting> {
        laravel_ai_rs::streaming::WithoutBroadcasting::new(["tool_result", "tool_call"]).ok()
    }
}

/// tests/Fixtures/Agents/RememberingUngatedApprovableAgent.php
#[derive(Default)]
#[allow(dead_code)]
pub struct RememberingUngatedApprovableAgent {
    pub conversation: laravel_ai_rs::conversations::Conversation,
}

impl Agent for RememberingUngatedApprovableAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that always uses the available tool to generate a number.".into()
    }

    fn conversation(&self) -> Option<&laravel_ai_rs::conversations::Conversation> {
        Some(&self.conversation)
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        use laravel_ai_rs::ToolApprovalExt;
        vec![ApprovableNumberGenerator.without_approval()]
    }
}

/// tests/Fixtures/Agents/RateLimitedToolAgent.php
#[allow(dead_code)]
pub struct RateLimitedToolAgent;

impl Agent for RateLimitedToolAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that generates numbers using the tool available to you.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(super::tools::RateLimitedNumberGenerator)]
    }
}

/// tests/Fixtures/Agents/RememberingThrowingApprovableAgent.php
#[derive(Default)]
#[allow(dead_code)]
pub struct RememberingThrowingApprovableAgent {
    pub conversation: laravel_ai_rs::conversations::Conversation,
}

impl Agent for RememberingThrowingApprovableAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that always uses the available tool to generate a number.".into()
    }

    fn conversation(&self) -> Option<&laravel_ai_rs::conversations::Conversation> {
        Some(&self.conversation)
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(super::tools::ThrowingApprovableGenerator)]
    }
}

/// tests/Fixtures/Agents/StatelessApprovableAgent.php
#[derive(Default)]
#[allow(dead_code)]
pub struct StatelessApprovableAgent;

impl Agent for StatelessApprovableAgent {
    fn instructions(&self) -> String {
        "You generate numbers on request.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(ApprovableNumberGenerator)]
    }
}

/// tests/Fixtures/Agents/StatelessMixedToolsAgent.php
#[derive(Default)]
#[allow(dead_code)]
pub struct StatelessMixedToolsAgent;

impl Agent for StatelessMixedToolsAgent {
    fn instructions(&self) -> String {
        "You record side effects and generate numbers on request.".into()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(super::tools::SideEffectRecorder), Arc::new(ApprovableNumberGenerator)]
    }
}

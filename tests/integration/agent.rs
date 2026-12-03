//! Ported from tests/Integration/AgentTest.php.
//!
//! Each PHP dataset row runs in turn inside one Rust test, for every provider that is
//! configured.
//!
//! - The anonymous agent can't be serialized onto a queue, so the two ad hoc queue tests queue
//!   `AdHocAgent`, a serializable agent with the anonymous agent's empty instructions (and,
//!   for the structured one, its schema).
//! - The "openai-compatible" tests point the openai-compatible provider at Gemini's
//!   OpenAI-compatible endpoint under Gemini's configured URL (the gateway's, when there is
//!   one), with Gemini's key and headers.

use std::sync::{Arc, Mutex};

use crate::common::agents::{AssistantAgent, ConversationalAgent, MultiStepToolAgent, StructuredAgent, ToolUsingAgent};
use crate::common::tools::FixedNumberGenerator;
use crate::live::{self, AGENT_DOCUMENT_PROVIDERS, AGENT_IMAGE_PROVIDERS, AGENT_PROVIDERS, TOOL_INPUT_STREAM_PROVIDERS};
use laravel::config::filesystems::{Filesystems, LocalDisk};
use laravel::event;
use laravel::testing::prelude::*;
use laravel_ai_rs::events::{AgentPrompted, AgentStreamed, InvokingTool, PromptingAgent, StreamingAgent, ToolFailed, ToolInvoked};
use laravel_ai_rs::files::{Document, Image};
use laravel_ai_rs::json_schema::{JsonSchema, Type};
use laravel_ai_rs::messages::Message;
use laravel_ai_rs::middleware::{Next, PendingStep, middleware};
use laravel_ai_rs::responses::AgentResponse;
use laravel_ai_rs::skills::Skill;
use laravel_ai_rs::streaming::{StreamEvent, StreamedAgentResponse};
use laravel_ai_rs::tools::LoadSkill;
use laravel_ai_rs::{Agent, AgentExt, Lab, Promptable, Tool, ToolChoice, ToolError, ToolRequest, agent};
use serde_json::{Map, Value, json};

const QUESTION: &str = "What is the name of the PHP framework created by Taylor Otwell?";

/// The anonymous agent, made serializable so it can be queued.
#[derive(Default, Clone, Copy, serde::Serialize, serde::Deserialize)]
struct AdHocAgent {
    structured: bool,
}

impl Agent for AdHocAgent {
    fn instructions(&self) -> String {
        String::new()
    }

    fn schema(&self) -> Option<Vec<(String, Type)>> {
        self.structured.then(|| vec![("symbol".into(), JsonSchema::string().required())])
    }
}

fn is_uuid_v7(id: &str) -> bool {
    id.len() == 36 && id.as_bytes()[14] == b'7'
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn agents_can_get_a_simple_text_response(_app: Application) {
    for case in live::cases(AGENT_PROVIDERS) {
        case.announce();
        let events = event::fake();

        let response = AssistantAgent.prompt(QUESTION).provider(case.provider).model(case.model()).await.unwrap();

        assert!(response.text.contains("Laravel"), "{}", response.text);
        assert!(is_uuid_v7(&response.invocation_id), "{}", response.invocation_id);
        assert!(!response.messages.is_empty());
        assert_eq!(response.meta.provider.as_deref(), Some(case.provider));
        assert!(response.meta.model.as_deref().is_some_and(|model| !model.is_empty()));
        assert!(!response.steps.is_empty());
        events.assert_dispatched::<PromptingAgent>();
        events.assert_dispatched::<AgentPrompted>();
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn agents_can_load_a_skill_from_a_catalog_longer_than_1024_characters(_app: Application) {
    for case in live::cases(AGENT_PROVIDERS) {
        case.announce();
        let mut skills: Vec<Skill> = (1..=4)
            .map(|index| {
                Skill::new(
                    format!("filler-{index}"),
                    "Use when the user asks about an unrelated filler topic. ".repeat(9),
                    "Reply with the word filler.",
                )
            })
            .collect();
        skills.push(Skill::new("secret-word", "Use when the user asks for the secret word.", "The secret word is pomegranate."));

        let response = agent()
            .with_tools([Arc::new(LoadSkill::new(skills)) as Arc<dyn Tool>])
            .prompt("Load the secret-word skill and tell me the secret word.")
            .provider(case.provider)
            .model(case.model())
            .await
            .unwrap();

        assert!(response.text.to_lowercase().contains("pomegranate"), "{}", response.text);
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn ad_hoc_agents_can_be_prompted(_app: Application) {
    for case in live::cases(AGENT_PROVIDERS) {
        case.announce();

        let response = agent().prompt(QUESTION).provider(case.provider).model(case.model()).await.unwrap();

        assert!(response.text.contains("Laravel"), "{}", response.text);
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn agents_can_stream_a_response(_app: Application) {
    for case in live::cases(AGENT_PROVIDERS) {
        case.announce();
        let events = event::fake();
        let received: Arc<Mutex<Option<usize>>> = Arc::default();
        let invoked = Arc::new(Mutex::new(false));
        let (slot, flag) = (received.clone(), invoked.clone());

        let mut response = AssistantAgent
            .stream(QUESTION)
            .provider(case.provider)
            .model(case.model())
            .await
            .unwrap()
            .then(move |response: &mut StreamedAgentResponse| *slot.lock().unwrap() = Some(response.events.len()))
            .then(move |_| *flag.lock().unwrap() = true);
        let streamed = response.collect_events().await.unwrap();

        assert!(streamed.iter().any(|event| matches!(event, StreamEvent::TextDelta(_))));
        assert!(response.text.as_deref().unwrap_or_default().contains("Laravel"), "{:?}", response.text);
        assert_eq!(*received.lock().unwrap(), Some(streamed.len()));
        assert!(*invoked.lock().unwrap());
        events.assert_dispatched::<StreamingAgent>();
        events.assert_dispatched::<AgentStreamed>();
    }
}

/// The anonymous `SaveNote` tool.
struct SaveNote;

#[async_trait::async_trait]
impl Tool for SaveNote {
    fn name(&self) -> String {
        "SaveNote".into()
    }

    fn description(&self) -> String {
        "Save a note for the user.".into()
    }

    fn schema(&self) -> Vec<(String, Type)> {
        vec![("content".into(), JsonSchema::string().required())]
    }

    async fn handle(&self, _request: ToolRequest) -> Result<String, ToolError> {
        Ok("Saved.".into())
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn agents_stream_tool_input_as_it_arrives(_app: Application) {
    for case in live::cases(TOOL_INPUT_STREAM_PROVIDERS) {
        case.announce();

        let mut response = agent()
            .with_tools([Arc::new(SaveNote) as Arc<dyn Tool>])
            .stream(r#"Save a note with a three sentence summary of what Laravel is. Then reply "Done"."#)
            .provider(case.provider)
            .model(case.model())
            .await
            .unwrap();
        let events = response.collect_events().await.unwrap();

        let call = events
            .iter()
            .find_map(|event| match event {
                StreamEvent::ToolCall(call) => Some(call.tool_call.clone()),
                _ => None,
            })
            .expect("no tool call was streamed");
        let input: Vec<&StreamEvent> = events
            .iter()
            .filter(|event| match event {
                StreamEvent::ToolInputStart(start) => start.tool_id == call.id,
                StreamEvent::ToolInputDelta(delta) => delta.tool_id == call.id,
                _ => false,
            })
            .collect();
        let deltas: String = input
            .iter()
            .filter_map(|event| match event {
                StreamEvent::ToolInputDelta(delta) => Some(delta.delta.as_str()),
                _ => None,
            })
            .collect();
        let position = |wanted: fn(&StreamEvent) -> bool| events.iter().position(wanted);

        assert!(matches!(input.first(), Some(StreamEvent::ToolInputStart(_))));
        assert_eq!(serde_json::from_str::<Map<String, Value>>(&deltas).unwrap(), call.arguments);
        assert!(
            position(|e| matches!(e, StreamEvent::ToolInputStart(_))) < position(|e| matches!(e, StreamEvent::ToolCall(_))),
            "the tool input started after the tool call"
        );
        assert!(!events.iter().any(|event| matches!(event, StreamEvent::ToolInputError(_))));
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn agents_can_queue_a_response(_app: Application) {
    for case in live::cases(AGENT_PROVIDERS) {
        case.announce();
        let received: Arc<Mutex<Option<AgentResponse>>> = Arc::default();
        let slot = received.clone();

        AssistantAgent
            .queue(QUESTION)
            .provider(case.provider)
            .model(case.model())
            .then(move |response| *slot.lock().unwrap() = Some(response.clone()))
            .await
            .unwrap();

        let response = received.lock().unwrap().take().expect("then() callback was never invoked");
        assert!(response.text.contains("Laravel"), "{}", response.text);
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn ad_hoc_agents_can_queue_a_response(_app: Application) {
    for case in live::cases(AGENT_PROVIDERS) {
        case.announce();
        let received: Arc<Mutex<Option<AgentResponse>>> = Arc::default();
        let slot = received.clone();

        AdHocAgent::default()
            .queue(QUESTION)
            .provider(case.provider)
            .model(case.model())
            .then(move |response| *slot.lock().unwrap() = Some(response.clone()))
            .await
            .unwrap();

        let response = received.lock().unwrap().take().expect("then() callback was never invoked");
        assert!(response.text.contains("Laravel"), "{}", response.text);
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn ad_hoc_structured_agents_can_queue_a_response(_app: Application) {
    for case in live::cases(AGENT_PROVIDERS) {
        case.announce();
        let received: Arc<Mutex<Option<AgentResponse>>> = Arc::default();
        let slot = received.clone();

        AdHocAgent { structured: true }
            .queue("What is the chemical symbol for silver?")
            .provider(case.provider)
            .model(case.model())
            .then(move |response| *slot.lock().unwrap() = Some(response.clone()))
            .await
            .unwrap();

        let response = received.lock().unwrap().take().expect("then() callback was never invoked");
        assert_eq!(live::text(&response["symbol"]).to_lowercase(), "ag");
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn agents_can_have_conversation_state(_app: Application) {
    for case in live::cases(AGENT_PROVIDERS) {
        case.announce();

        let response = ConversationalAgent.prompt("What did I say my name was?").provider(case.provider).model(case.model()).await.unwrap();

        assert!(response.text.contains("Taylor"), "{}", response.text);
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn agents_can_have_structured_output(_app: Application) {
    for case in live::cases(AGENT_PROVIDERS) {
        case.announce();

        let response = StructuredAgent.prompt("What is the chemical symbol for silver?").provider(case.provider).model(case.model()).await.unwrap();

        assert_eq!(live::text(&response["symbol"]).to_lowercase(), "ag");
        assert!(!response.steps.is_empty());
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn ad_hoc_agents_can_have_structured_output(_app: Application) {
    for case in live::cases(AGENT_PROVIDERS) {
        case.announce();

        let response = agent()
            .with_schema([("symbol", JsonSchema::string().required())])
            .prompt("What is the chemical symbol for silver?")
            .provider(case.provider)
            .model(case.model())
            .await
            .unwrap();

        assert_eq!(live::text(&response["symbol"]).to_lowercase(), "ag");
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn agents_can_use_tools(_app: Application) {
    for case in live::cases(AGENT_PROVIDERS) {
        case.announce();
        let events = event::fake();

        // Verify with a random number...
        let response =
            ToolUsingAgent::default().prompt("Can I have a random number between 1 and 1000?").provider(case.provider).model(case.model()).await.unwrap();

        let number = response["number"].as_i64().unwrap();
        assert!((1..=1000).contains(&number), "{number}");
        assert_eq!(response.tool_calls.len(), 1);
        assert_eq!(response.tool_results.len(), 1);
        events.assert_dispatched::<InvokingTool>();
        events.assert_dispatched_where::<ToolInvoked>(|event| !event.tool_invocation_id.is_empty());

        // Verify with a fixed response...
        let response = ToolUsingAgent::fixed().prompt("Can I have a random number?").provider(case.provider).model(case.model()).await.unwrap();

        assert_eq!(response["number"], json!(72019));
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn agent_middleware_can_steer_each_generation_step(_app: Application) {
    for case in live::cases(AGENT_PROVIDERS) {
        case.announce();
        let steps = Arc::new(Mutex::new(Vec::new()));
        let recorder = steps.clone();

        let response = AssistantAgent
            .with_tools([Arc::new(FixedNumberGenerator::default()) as Arc<dyn Tool>])
            .with_middleware([middleware(move |step: PendingStep, next: Next| {
                recorder.lock().unwrap().push(step.number);
                let choice = if step.is_first_step() { ToolChoice::tool("FixedNumberGenerator") } else { ToolChoice::none() };
                next(step.with_tool_choice(Some(choice)))
            })])
            .prompt("Fetch a number with the tool, then reply with it.")
            .provider(case.provider)
            .model(case.model())
            .await
            .unwrap();

        assert_eq!(*steps.lock().unwrap(), [0, 1]);
        assert_eq!(response.tool_calls.len(), 1);
        assert_eq!(live::text(&response.tool_results[0].result), "72019");
        assert!(!response.text.is_empty());
    }
}

/// The anonymous agent of "agents can replay empty tool arguments".
struct ReplayingAgent {
    messages: Vec<Message>,
}

impl Agent for ReplayingAgent {
    fn instructions(&self) -> String {
        "For every request, call the FixedNumberGenerator tool before answering. Answer with one short sentence.".into()
    }

    fn conversational(&self) -> bool {
        true
    }

    fn messages(&self) -> Vec<Message> {
        self.messages.clone()
    }

    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        vec![Arc::new(FixedNumberGenerator::default())]
    }

    fn provider_options(&self, provider: &str) -> Option<Map<String, Value>> {
        (Lab::try_from_str(provider) == Some(Lab::DeepSeek)).then(|| json!({"thinking": {"type": "disabled"}}).as_object().cloned().unwrap())
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn agents_can_replay_empty_tool_arguments(_app: Application) {
    for case in live::cases(AGENT_PROVIDERS) {
        case.announce();
        let first_prompt = "What fixed number is available?";

        let first = ReplayingAgent { messages: Vec::new() }.prompt(first_prompt).provider(case.provider).model(case.model()).await.unwrap();

        assert_eq!(first.tool_calls.len(), 1);
        assert!(first.tool_calls[0].arguments.is_empty());

        let mut history = vec![Message::user(first_prompt)];
        history.extend(first.messages.clone());
        let second = ReplayingAgent { messages: history }
            .prompt("Thanks. Confirm the fixed number again.")
            .provider(case.provider)
            .model(case.model())
            .await
            .unwrap();

        assert!(!second.text.is_empty());
        assert_eq!(second.tool_calls.len(), 1);
        assert!(second.tool_calls[0].arguments.is_empty());
    }
}

fn docs_app() -> Application {
    live::configure()
        .with_config(|config, _| {
            config.section_mut::<Filesystems>().add_disk("docs", LocalDisk::new(std::env::temp_dir().join("ai-live-docs")));
        })
        .create()
}

#[laravel::test(app = docs_app)]
#[ignore = "live: set AI_LIVE=1"]
async fn agents_can_analyze_text_document_attachments(_app: Application) {
    // One fake for the whole test: a second fake can't be installed once the disk resolved.
    let disk = laravel::storage::fake("docs").unwrap();
    for case in live::cases(AGENT_DOCUMENT_PROVIDERS) {
        case.announce();
        disk.put("document-one.txt", "The capital of France is Paris.").await.unwrap();
        disk.put("document-two.txt", "The capital of Japan is Tokyo.").await.unwrap();
        disk.put("document-three.txt", "The capital of Australia is Canberra.").await.unwrap();
        let record = json!({"name": "Taylor", "role": "creator of Laravel"});

        let response = agent()
            .with_instructions("Answer using only the attached documents.")
            .prompt("List the three capital cities mentioned across the attached documents and name the person in the JSON record.")
            .attachments([
                Document::from_storage("document-one.txt", Some("docs")),
                Document::from_storage("document-two.txt", Some("docs")),
                Document::from_storage("document-three.txt", Some("docs")),
                Document::from_string(record.to_string(), Some("text/plain")),
            ])
            .provider(case.provider)
            .model(case.model())
            .await
            .unwrap();

        for expected in ["Paris", "Tokyo", "Canberra", "Taylor"] {
            assert!(response.text.contains(expected), "{expected}: {}", response.text);
        }
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn agents_can_analyze_local_image_attachments_with_a_detected_mime_type(_app: Application) {
    for case in live::cases(AGENT_IMAGE_PROVIDERS) {
        for (file, color) in [("red.png", "red"), ("blue.jpg", "blue")] {
            case.announce();

            let response = agent()
                .with_instructions("Answer briefly.")
                .prompt("What color is the background of this image? Answer with just one word.")
                .attachments([Image::from_path(live::fixture(&format!("images/{file}")))])
                .provider(case.provider)
                .model(case.model())
                .await
                .unwrap();

            assert!(response.text.to_lowercase().contains(color), "{file}: {}", response.text);
        }
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn a_throwing_tool_returns_its_failure_to_the_model(_app: Application) {
    for case in live::cases(AGENT_PROVIDERS) {
        case.announce();
        let events = event::fake();

        let response = ToolUsingAgent { fixed: false, tool_throws_exception: true }
            .prompt("Can I have a random number between 1 and 1000?")
            .provider(case.provider)
            .model(case.model())
            .await
            .unwrap();

        assert!(!response.tool_results.is_empty());
        assert_eq!(response.tool_results[0].error(), Some("The tool call failed: Forced to throw exception."));
        assert!(
            !response.text.is_empty(),
            "empty reply after the failed tool: {} steps, last finish {:?}, structured {:?}",
            response.steps.len(),
            response.steps.last().map(|s| &s.finish_reason),
            response.structured
        );
        events.assert_dispatched::<ToolFailed>();
    }
}

fn stateless_openai_app() -> Application {
    live::app_with(|config| {
        config.provider_mut("openai").insert("store".into(), false.into());
    })
}

#[laravel::test(app = stateless_openai_app)]
#[ignore = "live: set AI_LIVE=1"]
async fn openai_replays_echoed_output_blocks_on_a_store_false_tool_call_continuation(_app: Application) {
    if !live::requires(&["openai"]) {
        return;
    }

    let response = ToolUsingAgent::fixed().prompt("Give me a random number.").provider("openai").model("gpt-6-sol").await.unwrap();

    assert_eq!(response["number"], json!(72019));
    assert_eq!(response.tool_calls.len(), 1);
}

/// The openai-compatible provider pointed at Gemini's OpenAI-compatible endpoint.
fn gemini_compatible_app() -> Application {
    live::app_with(|config| {
        let gemini = config.provider_mut("gemini").clone();
        let url = gemini.get("url").and_then(Value::as_str).unwrap_or("https://generativelanguage.googleapis.com/v1beta").trim_end_matches('/');
        let mut settings = Map::new();
        settings.insert("driver".into(), "openai-compatible".into());
        settings.insert("url".into(), format!("{url}/openai").into());
        for key in ["key", "headers"] {
            if let Some(value) = gemini.get(key) {
                settings.insert(key.into(), value.clone());
            }
        }
        *config.provider_mut("openai-compatible") = settings;
    })
}

#[laravel::test(app = gemini_compatible_app)]
#[ignore = "live: set AI_LIVE=1"]
async fn openai_compatible_streams_parallel_tool_calls_sent_without_an_index_and_finished_with_stop(_app: Application) {
    if !live::requires(&["gemini"]) {
        return;
    }

    let mut response = MultiStepToolAgent
        .stream("Generate two numbers by calling the tool twice in parallel, then reply with both numbers.")
        .provider("openai-compatible")
        .model("gemini-3-flash-preview")
        .await
        .unwrap();
    let events = response.collect_events().await.unwrap();

    assert_eq!(events.iter().filter(|event| matches!(event, StreamEvent::ToolCall(_))).count(), 2);
    assert_eq!(events.iter().filter(|event| matches!(event, StreamEvent::ToolResult(_))).count(), 2);
    assert!(response.text.as_deref().unwrap_or_default().contains("72019"), "{:?}", response.text);
}

#[laravel::test(app = gemini_compatible_app)]
#[ignore = "live: set AI_LIVE=1"]
async fn openai_compatible_prompts_with_a_tool_call_finished_with_stop(_app: Application) {
    if !live::requires(&["gemini"]) {
        return;
    }

    let response = MultiStepToolAgent
        .prompt("Generate a number by calling the tool, then reply with the number.")
        .provider("openai-compatible")
        .model("gemini-3-flash-preview")
        .await
        .unwrap();

    assert_eq!(response.tool_results.len(), 1);
    assert!(response.text.contains("72019"), "{}", response.text);
}

const REASONING_PROMPT: &str = "Box A has twice as many balls as box B. Box C has five fewer balls than box A. \
    The three boxes hold 45 balls in total. How many balls are in box B? Answer with just the number.";

/// The `reasoning-providers` dataset: label, provider, model, and the provider options.
fn reasoning_providers() -> Vec<(&'static str, &'static str, &'static str, Value)> {
    let anthropic = json!({"thinking": {"type": "enabled", "budget_tokens": 2000}, "max_tokens": 4000});
    vec![
        ("anthropic", "anthropic", "claude-haiku-4-5-20251001", anthropic.clone()),
        ("openai", "openai", "gpt-6-luna", json!({"reasoning": {"effort": "high", "summary": "auto"}})),
        ("gemini", "gemini", "gemini-3.5-flash", json!({"thinking_level": "high", "thinking_summaries": "auto"})),
        ("xai", "xai", "grok-4.6", json!({"reasoning": {"summary": "auto"}})),
        ("cohere", "cohere", "command-a-reasoning-08-2025", json!({"thinking": {"type": "enabled"}})),
        ("deepseek", "deepseek", "deepseek-reasoner", json!({})),
        ("groq", "groq", "openai/gpt-oss-20b", json!({})),
        ("mistral", "mistral", "magistral-medium-latest", json!({})),
        ("ollama", "ollama", "gpt-oss:20b", json!({"think": true})),
        ("laravel-cloud-messages", "laravel-cloud", "anthropic/claude-haiku-4-5", anthropic),
        ("laravel-cloud-responses", "laravel-cloud", "moonshotai/kimi-k3", json!({})),
        ("open-responses", "open-responses", "moonshotai/kimi-k3", json!({})),
        ("openrouter", "openrouter", "anthropic/claude-haiku-4.5", json!({"reasoning": {"max_tokens": 2000}})),
    ]
}

fn reasoning_cases() -> Vec<(&'static str, &'static str, &'static str, Value)> {
    if !live::enabled() {
        return Vec::new();
    }
    reasoning_providers().into_iter().filter(|(_, provider, _, _)| live::available(provider)).collect()
}

/// The anonymous agent `reasoningAgent()` builds.
struct ReasoningAgent {
    options: Value,
}

impl Agent for ReasoningAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant that responds extremely concisely to all queries.".into()
    }

    fn provider_options(&self, _provider: &str) -> Option<Map<String, Value>> {
        self.options.as_object().cloned()
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn agents_surface_the_reasoning_a_prompted_turn_produced(_app: Application) {
    for (label, provider, model, options) in reasoning_cases() {
        eprintln!("--- {label} ({provider} / {model})");

        let response = ReasoningAgent { options }.prompt(REASONING_PROMPT).provider(provider).model(model).await.unwrap();

        assert!(!response.reasoning.is_empty());
        assert!(response.text.contains("10"), "{}", response.text);
        assert!(!response.steps.last().unwrap().reasoning.is_empty());
    }
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn agents_surface_the_same_reasoning_whether_prompted_or_streamed(_app: Application) {
    for (label, provider, model, options) in reasoning_cases() {
        eprintln!("--- {label} ({provider} / {model})");

        let mut streamed = ReasoningAgent { options }.stream(REASONING_PROMPT).provider(provider).model(model).await.unwrap();
        streamed.collect_events().await.unwrap();

        assert!(!streamed.reasoning.is_empty());
        assert!(streamed.text.as_deref().unwrap_or_default().contains("10"), "{:?}", streamed.text);
    }
}

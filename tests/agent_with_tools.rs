//! Ported from tests/Feature/AgentWithToolsTest.php.
//!
//! PHP's `withTools([...])` is `AgentExt::with_tools`, and its closure form is
//! `AgentExt::with_tools_from`. An agent is moved into the prompt it sends, so "runtime tools
//! persist across invocations of the same instance" prompts clones of one configured agent.
//!
//! PHP's `HasSkills` is `Agent::skills()`. `Log::spy()` is a `tracing` subscriber recording the
//! warnings logged while the prompt runs.
//!
//! Skipped: none.

mod common;

use std::sync::{Arc, Mutex};

use tracing::instrument::WithSubscriber;

use common::agents::{AssistantAgent, NamedToolAgent};
use common::tools::{ApprovableNumberGenerator, FixedNumberGenerator, NamedTool};
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::gateway::fake::FakeResponse;
use laravel_ai_rs::vercel::{Chat, Vercel};
use laravel_ai_rs::approvals::Decisions;
use laravel_ai_rs::middleware::{Next, PendingStep, middleware};
use laravel_ai_rs::prompt::AgentPrompt;
use laravel_ai_rs::responses::data::ToolCall;
use laravel_ai_rs::skills::{Skill, SkillSource};
use laravel_ai_rs::tools::LoadSkill;
use laravel_ai_rs::{Agent, AgentExt, Error, Promptable, Tool};
use serde_json::{Map, Value, json};

fn app() -> Application {
    common::create()
}

fn call(id: &str, name: &str) -> FakeResponse {
    ToolCall::new(id, name, Map::new()).into()
}

fn fixed() -> Arc<dyn Tool> {
    Arc::new(FixedNumberGenerator::default())
}

fn results(response: &laravel_ai_rs::responses::AgentResponse) -> Vec<Value> {
    response.tool_results.iter().map(|r| r.result.clone()).collect()
}

fn anthropic_text(text: &str) -> client::FakeResponse {
    client::response().json(json!({
        "id": "msg_2",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-6",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 5},
    }))
}

/// The history `Vercel::chat()` yields for a turn whose `tool` call was approved.
/// A `useChat` resume approving the assistant's `toolu_1` call of `tool`.
fn approved_chat(tool: &str) -> Chat {
    Vercel::chat([
        json!({"id": "m1", "role": "user", "parts": [{"type": "text", "text": "Generate a number"}]}),
        json!({"id": "m2", "role": "assistant", "parts": [
            {"type": format!("tool-{tool}"), "toolCallId": "toolu_1", "state": "approval-responded", "input": [], "approval": {"id": "toolu_1", "approved": true}},
        ]}),
    ])
}

#[laravel::test(app = app)]
async fn runtime_tools_replace_the_tools_the_agent_declares(_app: Application) {
    NamedToolAgent::fake([call("call_1", "FixedNumberGenerator"), "Done.".into()]);

    let response = NamedToolAgent::default().with_tools([fixed()]).prompt("Generate a number").await.unwrap();

    assert_eq!(results(&response), [json!("72019")]);
}

#[laravel::test(app = app)]
async fn a_runtime_tool_closure_receives_the_declared_tools(_app: Application) {
    NamedToolAgent::fake([call("call_1", "custom_named_tool"), call("call_2", "FixedNumberGenerator"), "Done.".into()]);

    let response = NamedToolAgent::default()
        .with_tools_from(|mut tools| {
            tools.push(fixed());
            tools
        })
        .prompt("Use both tools")
        .await
        .unwrap();

    assert_eq!(results(&response), [json!("ok"), json!("72019")]);
}

#[laravel::test(app = app)]
async fn runtime_tools_reach_an_agent_that_does_not_implement_has_tools(_app: Application) {
    struct PlainAgent;

    impl Agent for PlainAgent {
        fn instructions(&self) -> String {
            "You are a helpful assistant.".into()
        }
    }

    PlainAgent::fake([call("call_1", "FixedNumberGenerator"), "Done.".into()]);

    let response = PlainAgent.with_tools([fixed()]).prompt("Generate a number").await.unwrap();

    assert_eq!(response.tool_results[0].result, json!("72019"));
}

#[laravel::test(app = app)]
async fn runtime_tools_persist_across_invocations_of_the_same_instance(_app: Application) {
    let agent = AssistantAgent.with_tools([fixed()]);

    for attempt in 1..=2 {
        AssistantAgent::fake([call(&format!("call_{attempt}"), "FixedNumberGenerator"), "Done.".into()]);

        let response = agent.clone().prompt("Generate a number").await.unwrap();

        assert_eq!(response.tool_results[0].result, json!("72019"));
    }
}

#[laravel::test(app = app)]
async fn with_tools_is_chainable_and_the_last_call_wins(_app: Application) {
    NamedToolAgent::fake([call("call_1", "custom_named_tool"), "Done.".into()]);

    let response = NamedToolAgent::default()
        .with_tools([fixed()])
        .with_tools([Arc::new(NamedTool::default()) as Arc<dyn Tool>])
        .prompt("Use the tool")
        .await
        .unwrap();

    assert_eq!(response.tool_results[0].result, json!("ok"));
}

#[laravel::test(app = app)]
async fn a_paused_approval_resumes_only_when_the_runtime_tools_are_re_applied(_app: Application) {
    ApprovableNumberGenerator::reset();
    let _http = client::fake().with("api.anthropic.com/*", anthropic_text("The number is 72019."));

    let chat = approved_chat("ApprovableNumberGenerator");

    let without_tools = AssistantAgent
        .with_messages(chat.history())
        .unwrap()
        .prompt(&chat)
        .provider("anthropic")
        .await;
    assert!(matches!(without_tools, Err(Error::NoSuchTool(_))), "{without_tools:?}");

    let response = AssistantAgent
        .with_tools([Arc::new(ApprovableNumberGenerator) as Arc<dyn Tool>])
        .with_messages(chat.history())
        .unwrap()
        .prompt(&chat)
        .provider("anthropic")
        .await
        .unwrap();

    assert_eq!(ApprovableNumberGenerator::invocations(), 1);
    assert_eq!(response.text, "The number is 72019.");
}

#[laravel::test(app = app)]
async fn an_ungated_tool_call_in_the_resumed_history_is_settled_instead_of_executed(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", anthropic_text("Done."));
    let chat = approved_chat("FixedNumberGenerator");

    AssistantAgent
        .with_tools([Arc::new(FixedNumberGenerator { throws_exception: true }) as Arc<dyn Tool>])
        .with_messages(chat.history())
        .unwrap()
        .prompt(&chat)
        .provider("anthropic")
        .await
        .unwrap();

    http.assert_sent(|request| {
        let body = request.data().to_string();
        body.contains("was not pending approval") && !body.contains("Forced to throw")
    });
}

#[laravel::test(app = app)]
async fn middleware_may_swap_the_tools_for_a_step(_app: Application) {
    struct SwappingAgent;

    impl Agent for SwappingAgent {
        fn instructions(&self) -> String {
            "You are a helpful assistant.".into()
        }

        fn tools(&self) -> Vec<Arc<dyn Tool>> {
            vec![Arc::new(NamedTool::default())]
        }

        fn middleware(&self) -> Vec<Arc<dyn laravel_ai_rs::middleware::StepMiddleware>> {
            vec![middleware(|step: PendingStep, next: Next| async move { next(step.with_tools([fixed()])).await })]
        }
    }

    SwappingAgent::fake([call("call_1", "FixedNumberGenerator"), "Done.".into()]);

    let response = SwappingAgent.prompt("Generate a number").await.unwrap();

    assert_eq!(response.tool_results[0].result, json!("72019"));
}

#[laravel::test(app = app)]
async fn a_resume_prompt_keeps_its_tools_when_middleware_attempts_a_swap(_app: Application) {
    let manager = laravel_ai_rs::manager::AiManager::current();
    let prompt = AgentPrompt {
        agent: Arc::new(AssistantAgent),
        prompt: String::new(),
        attachments: vec![],
        provider: manager.text_provider("anthropic").unwrap(),
        model: "claude-sonnet-4-6".into(),
        timeout: 60,
        invocation_id: "test".into(),
        parent_invocation_id: None,
        parent_tool_invocation_id: None,
        approval_decisions: Some(Decisions::new([("toolu_1", true)]).unwrap()),
        messages: None,
        tools: Some(vec![Arc::new(ApprovableNumberGenerator)]),
    };

    let swapped = prompt.with_tools([Arc::new(NamedTool::default()) as Arc<dyn Tool>]);

    let names = |prompt: &AgentPrompt| prompt.tools().iter().map(|t| t.name()).collect::<Vec<_>>();
    assert_eq!(names(&swapped), names(&prompt));
    assert_eq!(names(&swapped), ["ApprovableNumberGenerator"]);
}

#[laravel::test(app = app)]
async fn an_agent_with_skills_receives_the_load_skill_tool(_app: Application) {
    struct SkilledAgent;

    impl Agent for SkilledAgent {
        fn instructions(&self) -> String {
            "You are a helpful assistant.".into()
        }

        fn skills(&self) -> Vec<SkillSource> {
            vec![Skill::new("pdf", "Extract PDF text.", "Use pdftotext.").into()]
        }
    }

    SkilledAgent::fake([skill_call("call_1", "pdf"), "Done.".into()]);

    let response = SkilledAgent.prompt("Read the PDF").await.unwrap();

    assert_eq!(response.tool_results[0].result, json!("<skill_content name=\"pdf\">\nUse pdftotext.\n</skill_content>"));
}

#[laravel::test(app = app)]
async fn an_agent_declaring_a_load_skill_tool_has_its_skills_merged_into_it_with_a_warning(_app: Application) {
    struct SkilledToolAgent;

    impl Agent for SkilledToolAgent {
        fn instructions(&self) -> String {
            "You are a helpful assistant.".into()
        }

        fn max_steps(&self) -> Option<u32> {
            Some(3)
        }

        fn tools(&self) -> Vec<Arc<dyn Tool>> {
            vec![Arc::new(LoadSkill::new([Skill::new("pdf", "Extract PDF text.", "Use pdftotext.")]))]
        }

        fn skills(&self) -> Vec<SkillSource> {
            vec![Skill::new("csv", "Parse CSV files.", "Use fgetcsv.").into()]
        }
    }

    SkilledToolAgent::fake([skill_call("call_1", "pdf"), skill_call("call_2", "csv"), "Done.".into()]);

    let warnings = Arc::new(Mutex::new(Vec::new()));
    let response = SkilledToolAgent
        .prompt("Read both files")
        .send()
        .with_subscriber(Warnings(warnings.clone()))
        .await
        .unwrap();

    assert_eq!(
        results(&response),
        [
            json!("<skill_content name=\"pdf\">\nUse pdftotext.\n</skill_content>"),
            json!("<skill_content name=\"csv\">\nUse fgetcsv.\n</skill_content>"),
        ]
    );
    assert_eq!(
        *warnings.lock().unwrap(),
        ["Agent [SkilledToolAgent] declares both skills and a LoadSkill tool; its skills were merged into that tool."]
    );
}

fn skill_call(id: &str, skill: &str) -> FakeResponse {
    let mut arguments = Map::new();
    arguments.insert("name".into(), json!(skill));
    ToolCall::new(id, "LoadSkill", arguments).into()
}

/// `Log::spy()`: records the messages of the warnings logged.
struct Warnings(Arc<Mutex<Vec<String>>>);

struct MessageVisitor<'a>(&'a mut String);

impl tracing::field::Visit for MessageVisitor<'_> {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            *self.0 = format!("{value:?}");
        }
    }
}

impl tracing::Subscriber for Warnings {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        if *event.metadata().level() == tracing::Level::WARN {
            let mut message = String::new();
            event.record(&mut MessageVisitor(&mut message));
            self.0.lock().unwrap().push(message);
        }
    }

    fn enter(&self, _: &tracing::span::Id) {}

    fn exit(&self, _: &tracing::span::Id) {}
}

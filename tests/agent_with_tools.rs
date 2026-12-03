//! Ported from tests/Feature/AgentWithToolsTest.php.
//!
//! PHP's `withTools([...])` is `AgentExt::with_tools`, and its closure form is
//! `AgentExt::with_tools_from`. An agent is moved into the prompt it sends, so "runtime tools
//! persist across invocations of the same instance" prompts clones of one configured agent.
//!
//! The two approval tests build their history from a Vercel UI chat in PHP; the Vercel chat isn't
//! ported, so they send the history it yields (the user message, then the assistant's tool call)
//! with `with_messages` and resume it with the decisions it carries.
//!
//! Skipped: "an agent with skills receives the load skill tool" and "an agent declaring a load
//! skill tool has its skills merged into it with a warning": skills and the `LoadSkill` tool
//! are not ported yet.

mod common;

use std::sync::Arc;

use common::agents::{AssistantAgent, NamedToolAgent};
use common::tools::{ApprovableNumberGenerator, FixedNumberGenerator, NamedTool};
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::approvals::Decisions;
use laravel_ai_rs::gateway::fake::FakeResponse;
use laravel_ai_rs::messages::Message;
use laravel_ai_rs::middleware::{Next, PendingStep, middleware};
use laravel_ai_rs::prompt::AgentPrompt;
use laravel_ai_rs::responses::data::ToolCall;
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
fn approved_chat_history(tool: &str) -> Vec<Message> {
    vec![Message::user("Generate a number"), Message::assistant_with_tool_calls("", vec![ToolCall::new("toolu_1", tool, Map::new())])]
}

fn approved() -> Decisions {
    Decisions::new([("toolu_1", true)]).unwrap()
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

    let without_tools = AssistantAgent
        .with_messages(approved_chat_history("ApprovableNumberGenerator"))
        .unwrap()
        .prompt(approved())
        .provider("anthropic")
        .await;
    assert!(matches!(without_tools, Err(Error::NoSuchTool(_))), "{without_tools:?}");

    let response = AssistantAgent
        .with_tools([Arc::new(ApprovableNumberGenerator) as Arc<dyn Tool>])
        .with_messages(approved_chat_history("ApprovableNumberGenerator"))
        .unwrap()
        .prompt(approved())
        .provider("anthropic")
        .await
        .unwrap();

    assert_eq!(ApprovableNumberGenerator::invocations(), 1);
    assert_eq!(response.text, "The number is 72019.");
}

#[laravel::test(app = app)]
async fn an_ungated_tool_call_in_the_resumed_history_is_settled_instead_of_executed(_app: Application) {
    let http = client::fake().with("api.anthropic.com/*", anthropic_text("Done."));

    AssistantAgent
        .with_tools([Arc::new(FixedNumberGenerator { throws_exception: true }) as Arc<dyn Tool>])
        .with_messages(approved_chat_history("FixedNumberGenerator"))
        .unwrap()
        .prompt(approved())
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
        approval_decisions: Some(approved()),
        messages: None,
        tools: Some(vec![Arc::new(ApprovableNumberGenerator)]),
    };

    let swapped = prompt.with_tools([Arc::new(NamedTool::default()) as Arc<dyn Tool>]);

    let names = |prompt: &AgentPrompt| prompt.tools().iter().map(|t| t.name()).collect::<Vec<_>>();
    assert_eq!(names(&swapped), names(&prompt));
    assert_eq!(names(&swapped), ["ApprovableNumberGenerator"]);
}

//! Ported from tests/Feature/Providers/LaravelCloud/LaravelCloudGatewayTest.php.
//!
//! PHP changes config mid-test with `config([...])`; here each variant is its own configured
//! provider with the `beforeEach` settings plus the change. `LabProviderOptionsAgent` is a
//! local agent taking options per provider name. PHP's `Sleep::fake()` is not needed: the
//! retry after a short `Retry-After` does not wait.

use laravel::http::client::{self, FakeResponse, HttpFake, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::approvals::Decisions;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::conversations::{Participant, RemembersConversations};
use laravel_ai_rs::files::{Document, File, Image};
use laravel_ai_rs::manager::AiManager;
use laravel_ai_rs::messages::{AssistantMessage, Message};
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::{Agent, Error, Promptable, agent};
use serde_json::{Map, Value, json};

use crate::common::agents::{MultiStepToolAgent, RememberingApprovableAgent};
use crate::common::openai::sse_response;

const PROVIDER: &str = "laravel-cloud";
const ANTHROPIC: &str = "*/v1/anthropic/v1/messages";
const RESPONSES: &str = "*/v1/openai/v1/responses";

/// The `beforeEach` settings, under the given name.
fn settings(name: &str) -> Map<String, Value> {
    json!({"name": name, "driver": "laravel-cloud", "key": "cloud-key", "url": "https://gateway.laravel.cloud"}).as_object().cloned().unwrap()
}

/// Add a provider named `name` with the `beforeEach` settings changed by `change`.
fn add_provider(config: &mut AiConfig, name: &str, change: impl FnOnce(&mut Map<String, Value>)) {
    let mut settings = settings(name);
    change(&mut settings);
    config.providers.insert(name.into(), settings);
}

/// The URL variants of `the configured url is normalized to the gateway root`.
const URLS: [&str; 6] = [
    "https://gw.example.test",
    "https://gw.example.test/",
    "https://gw.example.test/v1/anthropic/v1",
    "https://gw.example.test/v1/anthropic/",
    "https://gw.example.test/v1/openai/v1/",
    "https://gw.example.test/v1/openai",
];

fn configure_providers(config: &mut AiConfig) {
    config.providers.insert(PROVIDER.into(), settings(PROVIDER));
    add_provider(config, "cloud-models", |s| {
        s.insert("models".into(), json!({"text": {"default": "openai/gpt-5-4", "cheapest": "openai/gpt-oss-120b"}}));
    });
    add_provider(config, "cloud-headers", |s| {
        s.insert("version".into(), "2024-01-01".into());
        s.insert("anthropic_beta".into(), "web-fetch-2025-09-10".into());
    });
    add_provider(config, "cloud-store", |s| {
        s.insert("store".into(), true.into());
    });
    for (index, url) in URLS.iter().enumerate() {
        add_provider(config, &format!("cloud-url-{index}"), |s| {
            s.insert("url".into(), (*url).into());
        });
    }
}

fn app() -> Application {
    crate::common::configure().with_config(|config, _| configure_providers(config.section_mut::<AiConfig>())).create()
}

fn database_app() -> Application {
    crate::common::configure_with_database()
        .with_config(|config, _| {
            let config = config.section_mut::<AiConfig>();
            config.conversations.generate_title = false;
            configure_providers(config);
        })
        .create()
}

/// `laravelAnthropicResponse()`.
fn anthropic_response(text: &str) -> FakeResponse {
    client::response().json(json!({
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "arn:aws:bedrock:us-east-1::inference-profile/claude",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 4, "output_tokens": 2},
    }))
}

/// `laravelResponsesResponse()`.
fn responses_body(text: &str, model: &str) -> Value {
    json!({
        "id": "resp_1",
        "status": "completed",
        "model": model,
        "output": [{
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }],
        "usage": {"input_tokens": 4, "output_tokens": 2},
    })
}

fn responses_response(text: &str, model: &str) -> FakeResponse {
    client::response().json(responses_body(text, model))
}

/// Both endpoints answered.
fn fake_both() -> HttpFake {
    client::fake().with(ANTHROPIC, anthropic_response("Hello from Claude")).with(RESPONSES, responses_response("Hello from GPT", "openai/gpt-5-4"))
}

/// `laravelBody()`.
fn body(request: &Request) -> Value {
    serde_json::from_slice(request.body()).unwrap()
}

fn bodies(http: &HttpFake) -> Vec<Value> {
    http.sent().iter().map(body).collect()
}

/// PHP's `LabProviderOptionsAgent`: provider options keyed by provider name.
struct LabProviderOptionsAgent(Value);

impl Agent for LabProviderOptionsAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn provider_options(&self, provider: &str) -> Option<Map<String, Value>> {
        self.0.get(provider).and_then(Value::as_object).cloned()
    }
}

fn user() -> Participant {
    Participant::new("stdClass", 1)
}

#[laravel::test(app = app)]
async fn the_laravel_cloud_provider_is_configured_with_claude_defaults(_app: Application) {
    let config = AiConfig::from_lookup(|_| None);
    assert_eq!(config.providers["laravel-cloud"]["driver"], "laravel-cloud");

    let provider = AiManager::current().text_provider(PROVIDER).unwrap();

    assert_eq!(provider.driver(), "laravel-cloud");
    assert_eq!(provider.default_text_model(), "anthropic/claude-sonnet-5");
    assert_eq!(provider.cheapest_text_model(), "anthropic/claude-haiku-4-5");
    assert_eq!(provider.smartest_text_model(), "anthropic/claude-opus-5-5");
}

#[laravel::test(app = app)]
async fn the_default_models_can_be_overridden(_app: Application) {
    let provider = AiManager::current().text_provider("cloud-models").unwrap();

    assert_eq!(provider.default_text_model(), "openai/gpt-5-4");
    assert_eq!(provider.cheapest_text_model(), "openai/gpt-oss-120b");
    assert_eq!(provider.smartest_text_model(), "anthropic/claude-opus-5-5");
}

#[laravel::test(app = app)]
async fn claude_models_are_sent_unprefixed_to_the_anthropic_endpoint_with_bearer_auth(_app: Application) {
    for model in ["anthropic/claude-opus-5-5", "claude-opus-5-5"] {
        let http = client::fake().with("*", anthropic_response("Hello from Claude"));

        let response = agent().prompt("Hello").provider(PROVIDER).model(model).await.unwrap();

        assert_eq!(response.text, "Hello from Claude");
        assert_eq!(response.meta.provider.as_deref(), Some("laravel-cloud"));
        assert_eq!(response.meta.model.as_deref(), Some(model));
        http.assert_sent(|request| {
            request.url() == "https://gateway.laravel.cloud/v1/anthropic/v1/messages"
                && request.has_header("Authorization", "Bearer cloud-key")
                && request.has_header("anthropic-version", "2023-06-01")
                && request.header("anthropic-beta").is_none()
                && request.header("x-api-key").is_none()
                && body(request)["model"] == "claude-opus-5-5"
        });
    }
}

#[laravel::test(app = app)]
async fn the_anthropic_version_and_beta_headers_can_be_configured(_app: Application) {
    let http = client::fake().with("*", anthropic_response("Hello from Claude"));

    agent().prompt("Hello").provider("cloud-headers").model("anthropic/claude-haiku-4-5").await.unwrap();

    http.assert_sent(|request| request.has_header("anthropic-version", "2024-01-01") && request.has_header("anthropic-beta", "web-fetch-2025-09-10"));
}

#[laravel::test(app = app)]
async fn every_other_model_is_sent_statelessly_to_the_open_responses_endpoint(_app: Application) {
    for model in ["openai/gpt-5-4", "openai/gpt-oss-120b", "deepseek/deepseek-v3-2", "mistral/mistral-large-3"] {
        let http = client::fake().with("*", responses_response("Hello from GPT", model));

        let response = agent().prompt("Hello").provider(PROVIDER).model(model).await.unwrap();

        assert_eq!(response.text, "Hello from GPT");
        assert_eq!(response.meta.model.as_deref(), Some(model));
        http.assert_sent(|request| {
            let body = body(request);
            request.url() == "https://gateway.laravel.cloud/v1/openai/v1/responses"
                && request.has_header("Authorization", "Bearer cloud-key")
                && body["model"] == model
                && body["store"] == false
                && body.get("include").is_none()
        });
    }
}

#[laravel::test(app = app)]
async fn the_store_option_cannot_make_the_open_responses_route_stateful(_app: Application) {
    let mut tool_call = responses_body("", "openai/gpt-5-4");
    tool_call["id"] = "resp_tool".into();
    tool_call["output"] = json!([{
        "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "FixedNumberGenerator", "arguments": "{}", "status": "completed",
    }]);
    let http = client::fake().with(
        "*",
        client::sequence().push(client::response().json(tool_call)).push(responses_response("The number is 42", "openai/gpt-5-4")),
    );

    let response = MultiStepToolAgent.prompt("Number?").provider("cloud-store").model("openai/gpt-5-4").await.unwrap();

    assert_eq!(response.text, "The number is 42");
    let requests = bodies(&http);
    assert_eq!(requests.len(), 2);
    assert!(requests[1].get("previous_response_id").is_none());
    assert_eq!(requests[1]["store"], false);
    let types: Vec<&str> = requests[1]["input"].as_array().unwrap().iter().filter_map(|item| item["type"].as_str()).collect();
    assert_eq!(types, ["message", "message", "function_call", "function_call_output"]);
}

#[laravel::test(app = app)]
async fn the_configured_url_is_normalized_to_the_gateway_root(_app: Application) {
    for (index, url) in URLS.iter().enumerate() {
        let provider = format!("cloud-url-{index}");
        let http = fake_both();

        agent().prompt("Hello").provider(provider.as_str()).model("anthropic/claude-sonnet-5").await.unwrap();
        agent().prompt("Hello").provider(provider.as_str()).model("openai/gpt-5-4").await.unwrap();

        let urls: Vec<String> = http.sent().iter().map(|request| request.url().to_string()).collect();
        assert_eq!(urls, ["https://gw.example.test/v1/anthropic/v1/messages", "https://gw.example.test/v1/openai/v1/responses"], "{}", url);
    }
}

#[laravel::test(app = app)]
async fn each_route_merges_its_own_lab_options_with_the_laravel_cloud_options(_app: Application) {
    let http = fake_both();
    let agent = || {
        LabProviderOptionsAgent(json!({
            "anthropic": {"top_k": 5, "metadata": {"user_id": "anthropic"}},
            "open-responses": {"top_logprobs": 2, "metadata": {"user_id": "open-responses"}},
            "laravel-cloud": {"metadata": {"user_id": "laravel-cloud"}},
        }))
    };

    agent().prompt("Hello").provider(PROVIDER).model("anthropic/claude-sonnet-5").await.unwrap();
    agent().prompt("Hello").provider(PROVIDER).model("openai/gpt-5-4").await.unwrap();

    let requests = bodies(&http);
    let (anthropic, responses) = (&requests[0], &requests[1]);
    assert_eq!(anthropic["top_k"], 5);
    assert!(anthropic.get("top_logprobs").is_none());
    assert_eq!(anthropic["metadata"], json!({"user_id": "laravel-cloud"}));
    assert_eq!(responses["top_logprobs"], 2);
    assert!(responses.get("top_k").is_none());
    assert_eq!(responses["metadata"], json!({"user_id": "laravel-cloud"}));
}

#[laravel::test(app = app)]
async fn provider_file_ids_are_rejected_on_both_routes(_app: Application) {
    let cases: [(&str, File); 4] = [
        ("anthropic/claude-sonnet-5", Image::from_id("file_1")),
        ("anthropic/claude-sonnet-5", Document::from_id("file_1")),
        ("openai/gpt-5-4", Image::from_id("file_1")),
        ("openai/gpt-5-4", Document::from_id("file_1")),
    ];

    for (model, attachment) in cases {
        let http = fake_both();

        let error = agent().prompt("Read this").attachments([attachment]).provider(PROVIDER).model(model).await.unwrap_err();

        assert!(matches!(&error, Error::InvalidArgument(m) if m.contains("does not support provider file IDs")), "{model}: {error:?}");
        http.assert_nothing_sent();
    }
}

#[laravel::test(app = app)]
async fn remote_documents_are_inlined_as_file_data_on_the_open_responses_route(_app: Application) {
    let http = client::fake()
        .with("files.example.com/*", client::response().header("Content-Type", "application/pdf").body("%PDF-1.4 report"))
        .with(RESPONSES, responses_response("Hello from GPT", "openai/gpt-5-4"));

    agent()
        .prompt("Summarize")
        .attachments([Document::from_url("https://files.example.com/report.pdf")])
        .provider(PROVIDER)
        .model("openai/gpt-5-4")
        .await
        .unwrap();

    http.assert_sent(|request| {
        request.url().ends_with("/responses")
            && body(request)["input"][0]["content"][1]
                == json!({
                    "type": "input_file",
                    "file_data": format!("data:application/pdf;base64,{}", base64_encode(b"%PDF-1.4 report")),
                    "filename": "report.pdf",
                })
    });
}

fn base64_encode(bytes: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// The content block types of every Anthropic message.
fn anthropic_block_types(body: &Value) -> Vec<String> {
    body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|message| message["content"].as_array())
        .flatten()
        .filter_map(|block| block["type"].as_str().map(str::to_string))
        .collect()
}

#[laravel::test(app = database_app)]
async fn a_claude_turn_paused_for_approval_is_replayed_generically_when_resumed_on_the_open_responses_route(_app: Application) {
    let http = client::fake()
        .with(
            ANTHROPIC,
            client::response().json(json!({
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-5",
                "content": [
                    {"type": "thinking", "thinking": "Hmm", "signature": "sig"},
                    {"type": "tool_use", "id": "toolu_1", "name": "ApprovableNumberGenerator", "input": {}},
                ],
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 4, "output_tokens": 2},
            })),
        )
        .with(RESPONSES, responses_response("The number is 72019.", "openai/gpt-5-4"));

    let paused =
        RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").provider(PROVIDER).model("anthropic/claude-sonnet-5").await.unwrap();
    assert!(paused.has_pending_approvals());

    let resumed = RememberingApprovableAgent::default()
        .continue_conversation(paused.conversation_id.clone().unwrap(), Some(user()))
        .prompt(Decisions::new([(paused.pending_approvals[0].id.as_str(), true)]).unwrap())
        .provider(PROVIDER)
        .model("openai/gpt-5-4")
        .await
        .unwrap();

    assert_eq!(resumed.text, "The number is 72019.");
    http.assert_sent(|request| {
        if !request.url().ends_with("/v1/openai/v1/responses") {
            return false;
        }
        let types: Vec<String> = body(request)["input"].as_array().unwrap().iter().filter_map(|item| item["type"].as_str().map(str::to_string)).collect();
        let has = |kind: &str| types.iter().any(|t| t == kind);
        has("function_call") && has("function_call_output") && !has("thinking") && !has("tool_use")
    });
}

#[laravel::test(app = database_app)]
async fn an_open_responses_turn_paused_for_approval_is_replayed_generically_when_resumed_on_the_anthropic_route(_app: Application) {
    let http = client::fake()
        .with(
            RESPONSES,
            client::response().json(json!({
                "id": "resp_1",
                "status": "completed",
                "model": "openai/gpt-5-4",
                "output": [
                    {"type": "reasoning", "id": "rs_1", "summary": []},
                    {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "ApprovableNumberGenerator", "arguments": "{}", "status": "completed"},
                ],
                "usage": {"input_tokens": 4, "output_tokens": 2},
            })),
        )
        .with(ANTHROPIC, anthropic_response("The number is 72019."));

    let paused = RememberingApprovableAgent::default().for_user(user()).prompt("Generate a number").provider(PROVIDER).model("openai/gpt-5-4").await.unwrap();
    assert!(paused.has_pending_approvals());

    let resumed = RememberingApprovableAgent::default()
        .continue_conversation(paused.conversation_id.clone().unwrap(), Some(user()))
        .prompt(Decisions::new([(paused.pending_approvals[0].id.as_str(), true)]).unwrap())
        .provider(PROVIDER)
        .model("anthropic/claude-sonnet-5")
        .await
        .unwrap();

    assert_eq!(resumed.text, "The number is 72019.");
    http.assert_sent(|request| {
        if !request.url().ends_with("/v1/anthropic/v1/messages") {
            return false;
        }
        let types = anthropic_block_types(&body(request));
        let has = |kind: &str| types.iter().any(|t| t == kind);
        has("tool_use") && has("tool_result") && !has("reasoning") && !has("function_call")
    });
}

#[laravel::test(app = app)]
async fn matching_history_is_replayed_verbatim_on_each_route(_app: Application) {
    let http = fake_both();
    let thinking = json!({"type": "thinking", "thinking": "Hmm", "signature": "sig"});
    let reasoning = json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc"});
    let history = |content: &str, replay_blocks: Vec<Value>| {
        vec![Message::user("Hi"), Message::Assistant(AssistantMessage { content: content.into(), replay_blocks, ..Default::default() })]
    };

    agent()
        .with_messages(history("A", vec![thinking.clone(), json!({"type": "text", "text": "A"})]))
        .prompt("Again")
        .provider(PROVIDER)
        .model("anthropic/claude-sonnet-5")
        .await
        .unwrap();
    agent()
        .with_messages(history(
            "B",
            vec![reasoning.clone(), json!({"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "B"}]})],
        ))
        .prompt("Again")
        .provider(PROVIDER)
        .model("openai/gpt-5-4")
        .await
        .unwrap();

    let requests = bodies(&http);
    assert_eq!(requests[0]["messages"][1]["content"][0], thinking);
    assert_eq!(requests[1]["input"][1], reasoning);
}

#[laravel::test(app = app)]
async fn streamed_claude_responses_report_the_requested_catalog_model(_app: Application) {
    let http = client::fake().with(
        "*",
        sse_response(&[
            json!({"type": "message_start", "message": {"id": "msg_1", "model": "us.anthropic.claude-opus-5-5-v1:0", "role": "assistant", "content": [], "usage": {"input_tokens": 3, "output_tokens": 0}}}),
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Streamed"}}),
            json!({"type": "content_block_stop", "index": 0}),
            json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}}),
            json!({"type": "message_stop"}),
        ]),
    );

    let mut response = agent().stream("Hello").provider(PROVIDER).model("anthropic/claude-opus-5-5").await.unwrap();
    let events = response.collect_events().await.unwrap();

    assert_eq!(response.streamed().unwrap().text, "Streamed");
    let start = events.iter().find_map(|event| if let StreamEvent::StreamStart(start) = event { Some(start) } else { None }).unwrap();
    assert_eq!(start.model, "anthropic/claude-opus-5-5");
    let end = events.iter().rev().find_map(|event| if let StreamEvent::StreamEnd(end) = event { Some(end) } else { None }).unwrap();
    assert_eq!(end.steps.last().unwrap().meta.model.as_deref(), Some("anthropic/claude-opus-5-5"));
    http.assert_sent(|request| request.url().ends_with("/v1/anthropic/v1/messages"));
}

/// One case of `gateway errors map to typed exceptions`.
struct ErrorCase {
    name: &'static str,
    status: u16,
    code: &'static str,
    retry_after: Option<&'static str>,
    expected: fn(&Error) -> bool,
    requests: usize,
}

#[laravel::test(app = app)]
async fn gateway_errors_map_to_typed_exceptions(_app: Application) {
    let invalid_key: fn(&Error) -> bool = |e| matches!(e, Error::InvalidApiKey { .. });
    let rate_limited: fn(&Error) -> bool = |e| matches!(e, Error::RateLimited(_));
    let overloaded: fn(&Error) -> bool = |e| matches!(e, Error::ProviderOverloaded(_));
    let cases = [
        ErrorCase { name: "unauthorized", status: 401, code: "unauthorized", retry_after: None, expected: invalid_key, requests: 1 },
        ErrorCase { name: "organization disabled", status: 403, code: "organization_disabled", retry_after: None, expected: invalid_key, requests: 1 },
        ErrorCase { name: "network not allowed", status: 403, code: "network_not_allowed", retry_after: None, expected: invalid_key, requests: 1 },
        ErrorCase { name: "failed auth lockout", status: 429, code: "rate_limited", retry_after: None, expected: invalid_key, requests: 1 },
        ErrorCase { name: "key rate limited", status: 429, code: "rate_limited", retry_after: Some("60"), expected: rate_limited, requests: 1 },
        ErrorCase { name: "upstream throttled", status: 429, code: "throttled", retry_after: Some("1"), expected: rate_limited, requests: 2 },
        ErrorCase { name: "internal error", status: 500, code: "upstream_error", retry_after: Some("1"), expected: overloaded, requests: 2 },
        ErrorCase { name: "overloaded", status: 529, code: "overloaded", retry_after: Some("1"), expected: overloaded, requests: 2 },
    ];

    for case in cases {
        let mut response = client::response().status(case.status).json(json!({"error": {"code": case.code}}));
        if let Some(retry_after) = case.retry_after {
            response = response.header("Retry-After", retry_after);
        }
        let http = client::fake().with("*", response);

        let error = agent().prompt("Hello").provider(PROVIDER).model("anthropic/claude-sonnet-5").await.unwrap_err();

        assert!((case.expected)(&error), "{}: {error:?}", case.name);
        http.assert_sent_count(case.requests);
    }
}

#[laravel::test(app = app)]
async fn the_open_responses_route_uses_the_same_error_handling(_app: Application) {
    let http = client::fake().with("*", client::response().status(429).json(json!({"error": {"code": "rate_limited"}})));

    let error = agent().prompt("Hello").provider(PROVIDER).model("openai/gpt-5-4").await.unwrap_err();

    assert!(matches!(error, Error::InvalidApiKey { .. }), "{error:?}");
    http.assert_sent_count(1);
}

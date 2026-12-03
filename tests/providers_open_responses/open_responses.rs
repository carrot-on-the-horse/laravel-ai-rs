//! Ported from tests/Feature/Providers/OpenResponses/OpenResponsesTest.php.
//!
//! PHP changes config mid-test with `config([...])`; here each variant is its own configured
//! provider (or the app is built with the changed settings). PHP's `Ai::build()` on-demand
//! provider has no Rust counterpart, so its test builds the same settings as a configured
//! provider (`on-demand`) and checks the same headers, URL, model and tool choices.
//! `LabProviderOptionsAgent` is a local agent taking options per provider name.

use std::sync::{Arc, Mutex};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::http::client::{self, FakeResponse, HttpFake, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::files::{Document, Image};
use laravel_ai_rs::lab::Lab;
use laravel_ai_rs::manager::AiManager;
use laravel_ai_rs::messages::Message;
use laravel_ai_rs::middleware::{Next, PendingStep, middleware};
use laravel_ai_rs::provider_tools::{ToolSearch, WebSearch};
use laravel_ai_rs::responses::data::FinishReason;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::StreamEnd;
use laravel_ai_rs::{Agent, AgentExt, Error, Promptable, Tool, ToolChoice, agent};
use serde_json::{Map, Value, json};

use crate::common::agents::{AssistantAgent, NestedStructuredAgent, StructuredAgent, ToolUsingAgent};
use crate::common::openai::sse_response;
use crate::common::streaming::of_kind;
use crate::common::tools::FixedNumberGenerator;

const PROVIDER: &str = "open-responses";

/// The `beforeEach` settings.
fn settings(name: &str) -> Map<String, Value> {
    let Value::Object(settings) = json!({
        "name": name,
        "driver": "open-responses",
        "url": "http://localhost:8080/v1/",
        "key": "test-key",
        "models": {"text": {"default": "local-model"}},
    }) else {
        unreachable!()
    };
    settings
}

/// The app with the `open-responses` provider, changed by `configure`.
fn app_with(configure: impl FnOnce(&mut AiConfig) + 'static) -> Application {
    crate::common::configure()
        .with_config(move |config, _| {
            let config = config.section_mut::<AiConfig>();
            config.providers.insert(PROVIDER.into(), settings(PROVIDER));
            configure(config);
        })
        .create()
}

fn app() -> Application {
    app_with(|_| {})
}

/// Add a provider named `name` with the `beforeEach` settings changed by `change`.
fn add_provider(config: &mut AiConfig, name: &str, change: impl FnOnce(&mut Map<String, Value>)) {
    let mut settings = settings(name);
    change(&mut settings);
    config.providers.insert(name.into(), settings);
}

fn store_app() -> Application {
    app_with(|config| {
        config.provider_mut(PROVIDER).insert("store".into(), true.into());
    })
}

fn my_server_app() -> Application {
    app_with(|config| add_provider(config, "my-server", |_| {}))
}

/// `openResponsesBody()`.
fn body_json(output: Value, overrides: Value) -> Value {
    let mut body = json!({
        "id": "resp_1",
        "object": "response",
        "status": "completed",
        "model": "local-model",
        "output": output,
        "usage": {"input_tokens": 3, "output_tokens": 2},
    });
    for (key, value) in overrides.as_object().cloned().unwrap_or_default() {
        body[key] = value;
    }
    body
}

/// `openResponsesText()`.
fn text_json(text: &str) -> Value {
    body_json(
        json!([{
            "type": "message",
            "id": "msg_1",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }]),
        json!({}),
    )
}

fn text_response(text: &str) -> FakeResponse {
    client::response().json(text_json(text))
}

fn function_call() -> Value {
    json!({"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "FixedNumberGenerator", "arguments": "{}", "status": "completed"})
}

fn created() -> Value {
    json!({"type": "response.created", "response": {"id": "resp_1", "model": "local-model"}})
}

fn body(request: &Request) -> Value {
    request.json().unwrap_or_default()
}

fn sent_body(http: &HttpFake, index: usize) -> Value {
    body(&http.sent()[index])
}

fn fixed() -> Vec<Arc<dyn Tool>> {
    vec![Arc::new(FixedNumberGenerator::default())]
}

fn stream_end(events: &[StreamEvent]) -> &StreamEnd {
    events
        .iter()
        .rev()
        .find_map(|event| match event {
            StreamEvent::StreamEnd(end) => Some(end),
            _ => None,
        })
        .expect("the stream ended")
}

/// The error event of a stream that failed.
async fn stream_error_event(events: Vec<Value>) -> Box<laravel_ai_rs::streaming::events::Error> {
    let _http = client::fake().with("*", sse_response(&events));

    let mut response = agent().stream("Hello").provider(PROVIDER).await.unwrap();
    let error = response.collect_events().await.unwrap_err();

    let Error::Stream(Some(event)) = error else { panic!("expected a stream error event, got {error:?}") };
    event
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

#[laravel::test(app = app)]
async fn the_provider_resolves_from_the_open_responses_driver(_app: Application) {
    assert_eq!(Lab::OpenResponses.as_str(), "open-responses");
    assert_eq!(AiManager::current().text_provider(PROVIDER).unwrap().driver(), "open-responses");
}

#[laravel::test(app = app)]
async fn the_shipped_config_registers_the_provider(_app: Application) {
    let config = AiConfig::from_lookup(|_| None);
    let provider = &config.providers["open-responses"];

    assert_eq!(provider["driver"], "open-responses");
    assert!(provider.contains_key("url") && provider.contains_key("key"));
}

#[laravel::test(app = app)]
async fn text_requests_post_to_the_configured_responses_endpoint_with_bearer_auth(_app: Application) {
    let http = client::fake().with("*", text_response("Hello there"));

    let response = agent().prompt("Hello").provider(PROVIDER).await.unwrap();

    assert_eq!(response.text, "Hello there");
    assert_eq!(response.meta.provider.as_deref(), Some("open-responses"));
    assert_eq!(response.meta.model.as_deref(), Some("local-model"));
    http.assert_sent(|request| {
        let body = body(request);
        request.url() == "http://localhost:8080/v1/responses"
            && request.header("Authorization") == Some("Bearer test-key")
            && body["model"] == "local-model"
            && body["store"] == false
            && body.get("include").is_none()
    });
}

fn keyless_app() -> Application {
    app_with(|config| {
        add_provider(config, "null-key", |s| {
            s.insert("key".into(), Value::Null);
        });
        add_provider(config, "blank-key", |s| {
            s.insert("key".into(), "".into());
        });
    })
}

#[laravel::test(app = keyless_app)]
async fn the_authorization_header_is_omitted_without_a_key(_app: Application) {
    for provider in ["null-key", "blank-key"] {
        let http = client::fake().with("*", text_response("Hi"));

        agent().prompt("Hello").provider(provider).await.unwrap();

        http.assert_sent(|request| request.header("Authorization").is_none());
    }
}

fn urlless_app() -> Application {
    app_with(|config| {
        add_provider(config, "null-url", |s| {
            s.insert("url".into(), Value::Null);
        });
        add_provider(config, "blank-url", |s| {
            s.insert("url".into(), "  ".into());
        });
    })
}

#[laravel::test(app = urlless_app)]
async fn a_url_is_required(_app: Application) {
    for provider in ["null-url", "blank-url"] {
        let error = agent().prompt("Hello").provider(provider).await.unwrap_err();

        assert!(matches!(&error, Error::InvalidArgument(m) if m.contains("requires a 'url'")), "{provider}: {error:?}");
    }
}

fn modelless_app() -> Application {
    app_with(|config| {
        config.provider_mut(PROVIDER).insert("models".into(), json!([]));
    })
}

#[laravel::test(app = modelless_app)]
async fn a_default_model_is_required_unless_one_is_passed(_app: Application) {
    let http = client::fake().with("*", text_response("Hi"));

    let error = agent().prompt("Hello").provider(PROVIDER).await.unwrap_err();
    assert!(matches!(&error, Error::InvalidArgument(m) if m.contains("requires a default text model")), "{error:?}");
    assert!(http.sent().is_empty());

    agent().prompt("Hello").provider(PROVIDER).model("explicit-model").await.unwrap();

    http.assert_sent(|request| body(request)["model"] == "explicit-model");
}

#[laravel::test(app = app)]
async fn the_cheapest_and_smartest_models_fall_back_to_the_default(_app: Application) {
    let provider = AiManager::current().text_provider(PROVIDER).unwrap();

    assert_eq!(provider.cheapest_text_model(), "local-model");
    assert_eq!(provider.smartest_text_model(), "local-model");
}

#[laravel::test(app = store_app)]
async fn storage_is_opt_in_through_the_store_option(_app: Application) {
    let http = client::fake().with("*", text_response("Hi"));

    agent().prompt("Hello").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| body(request)["store"] == true);
}

#[laravel::test(app = my_server_app)]
async fn provider_options_resolve_by_the_configured_provider_name(_app: Application) {
    let http = client::fake().with("*", text_response("Hi"));

    LabProviderOptionsAgent(json!({"my-server": {"top_logprobs": 2}, "open-responses": {"ignored": true}}))
        .prompt("Hello")
        .provider("my-server")
        .await
        .unwrap();

    http.assert_sent(|request| body(request)["top_logprobs"] == 2 && body(request).get("ignored").is_none());
}

#[laravel::test(app = app)]
async fn encrypted_reasoning_can_be_requested_through_the_include_provider_option(_app: Application) {
    let http = client::fake().with("*", text_response("Hi"));

    LabProviderOptionsAgent(json!({"open-responses": {"include": ["reasoning.encrypted_content"]}})).prompt("Hello").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| body(request)["include"] == json!(["reasoning.encrypted_content"]));
}

#[laravel::test(app = app)]
async fn a_failed_response_throws_an_open_responses_error(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(body_json(json!([]), json!({"status": "failed", "error": {"type": "server_error", "message": "Model crashed."}}))),
    );

    let error = agent().prompt("Hello").provider(PROVIDER).await.unwrap_err();

    assert!(matches!(&error, Error::Ai(m) if m == "Open Responses Error: [server_error] Model crashed."), "{error:?}");
}

#[laravel::test(app = app)]
async fn text_across_messages_and_trailing_extension_items_is_parsed(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(body_json(
            json!([
                {"type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "One"}]},
                {"type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": " two"}]},
                {"type": "acme:trace", "id": "tr_1"},
            ]),
            json!({}),
        )),
    );

    let response = agent().prompt("Hello").provider(PROVIDER).await.unwrap();

    assert_eq!(response.text, "One two");
    assert_eq!(response.steps.last().unwrap().finish_reason, FinishReason::Stop);
}

#[laravel::test(app = app)]
async fn a_stream_error_without_a_code_reports_its_type(_app: Application) {
    let error = stream_error_event(vec![created(), json!({"type": "error", "error": {"type": "invalid_request_error", "message": "Bad input."}})]).await;

    assert_eq!(error.kind, "invalid_request_error");
    assert_eq!(error.message, "Bad input.");
}

fn reasoning_stream(reasoning_delta: Option<&str>) -> FakeResponse {
    let mut events = vec![created()];
    if let Some(delta) = reasoning_delta {
        events.push(json!({"type": "response.reasoning.delta", "delta": delta}));
    }
    events.extend([
        json!({"type": "response.output_text.delta", "delta": "Answer"}),
        json!({"type": "response.output_text.done", "text": "Answer"}),
        json!({"type": "response.completed", "response": body_json(json!([
            {"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": if reasoning_delta.is_some() { "Buffered" } else { "Buffered thought" }}]},
            {"type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "Answer"}]},
        ]), json!({}))}),
    ]);
    sse_response(&events)
}

#[laravel::test(app = app)]
async fn streamed_reasoning_without_deltas_is_kept_from_the_completed_response(_app: Application) {
    let _http = client::fake().with("*", reasoning_stream(None));

    let mut stream = agent().stream("Hello").provider(PROVIDER).await.unwrap();
    let events = stream.collect_events().await.unwrap();

    assert_eq!(stream.text.as_deref(), Some("Answer"));
    assert_eq!(stream_end(&events).steps.last().unwrap().reasoning, "Buffered thought");
}

#[laravel::test(app = app)]
async fn streamed_reasoning_deltas_are_kept_over_the_completed_response_reasoning(_app: Application) {
    let _http = client::fake().with("*", reasoning_stream(Some("Streamed")));

    let mut stream = agent().stream("Hello").provider(PROVIDER).await.unwrap();
    let events = stream.collect_events().await.unwrap();

    assert_eq!(stream_end(&events).steps.last().unwrap().reasoning, "Streamed");
}

#[laravel::test(app = app)]
async fn multi_step_tool_loops_are_stateless_by_default_and_replay_reasoning_items(_app: Application) {
    let http = client::fake().with(
        "*",
        client::sequence()
            .push(client::response().json(body_json(
                json!([{"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "enc_blob_1"}, function_call()]),
                json!({}),
            )))
            .push(text_response("The number is 72019")),
    );

    let response = agent().with_tools(fixed()).prompt("Generate a number").provider(PROVIDER).await.unwrap();

    assert_eq!(response.text, "The number is 72019");
    assert_eq!(http.sent().len(), 2);
    let follow_up = sent_body(&http, 1);
    assert!(follow_up.get("previous_response_id").is_none());
    assert_eq!(follow_up["store"], false);
    let input = follow_up["input"].as_array().unwrap();
    assert!(input.iter().any(|item| item["type"] == "reasoning" && item["encrypted_content"] == "enc_blob_1"));
    assert!(input.iter().any(|item| item["type"] == "function_call_output" && item["call_id"] == "call_1"));
}

#[laravel::test(app = store_app)]
async fn opt_in_store_true_uses_previous_response_id_in_multi_step_tool_loops(_app: Application) {
    let http = client::fake().with(
        "*",
        client::sequence().push(client::response().json(body_json(json!([function_call()]), json!({})))).push(text_response("Done")),
    );

    ToolUsingAgent::fixed().prompt("Generate a number").provider(PROVIDER).await.ok();

    let (first, follow_up) = (sent_body(&http, 0), sent_body(&http, 1));
    assert_eq!(first["store"], true);
    assert_eq!(follow_up["previous_response_id"], "resp_1");
    assert_eq!(follow_up["store"], true);
}

#[laravel::test(app = app)]
async fn structured_output_with_strict_attribute_sends_strict_true(_app: Application) {
    let http = client::fake().with("*", text_response(r#"{"symbol":"Au"}"#));

    StructuredAgent.prompt("Gold?").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| {
        let format = &body(request)["text"]["format"];
        format["type"] == "json_schema" && format["strict"] == true
    });
}

#[laravel::test(app = app)]
async fn structured_output_without_strict_attribute_sends_strict_false(_app: Application) {
    let http = client::fake().with("*", text_response(r#"{"elements":[]}"#));

    NestedStructuredAgent.prompt("Elements?").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| {
        let format = &body(request)["text"]["format"];
        format["type"] == "json_schema" && format["strict"] == false
    });
}

#[laravel::test(app = app)]
async fn unsupported_provider_tools_are_stripped_and_tool_search_is_unwrapped_to_plain_functions(_app: Application) {
    let http = client::fake().with("*", text_response("Done"));

    agent()
        .with_tools([Arc::new(WebSearch::new()) as Arc<dyn Tool>, Arc::new(ToolSearch::new(fixed()))])
        .prompt("Hello")
        .provider(PROVIDER)
        .await
        .unwrap();

    let tools = sent_body(&http, 0)["tools"].as_array().cloned().unwrap();
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["type"], "function");
    assert_eq!(tools[0]["name"], "FixedNumberGenerator");
}

#[laravel::test(app = app)]
async fn input_messages_include_required_message_item_type(_app: Application) {
    let http = client::fake().with("*", text_response("Hi"));

    agent()
        .with_instructions("Be brief.")
        .with_messages([Message::user("First"), Message::assistant("Second")])
        .prompt("Third")
        .provider(Lab::OpenResponses.as_str())
        .await
        .unwrap();

    let input = sent_body(&http, 0)["input"].as_array().cloned().unwrap();
    assert_eq!(input.iter().map(|item| item["type"].clone()).collect::<Vec<_>>(), vec![json!("message"); 4]);
    assert_eq!(input.iter().map(|item| item["role"].clone()).collect::<Vec<_>>(), json!(["system", "user", "assistant", "user"]).as_array().unwrap().clone());
}

#[laravel::test(app = app)]
async fn streamed_open_responses_reasoning_deltas_emit_reasoning_events_and_populate_stream_reasoning(_app: Application) {
    for delta_type in ["response.reasoning.delta", "response.reasoning_summary_text.delta"] {
        let _http = client::fake().with(
            "*",
            sse_response(&[
                created(),
                json!({"type": delta_type, "delta": "Step 1. "}),
                json!({"type": delta_type, "delta": "Step 2."}),
                json!({"type": "response.output_item.done", "item": {"type": "reasoning", "id": "rs_1", "summary": []}}),
                json!({"type": "response.output_text.delta", "delta": "Done"}),
                json!({"type": "response.output_text.done", "text": "Done"}),
                json!({"type": "response.completed", "response": body_json(json!([
                    {"type": "reasoning", "id": "rs_1", "summary": [], "content": [{"type": "reasoning_text", "text": "Step 1. Step 2."}]},
                    {"type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_text", "text": "Done"}]},
                ]), json!({}))}),
            ]),
        );

        let mut stream = agent().stream("Think").provider(Lab::OpenResponses.as_str()).await.unwrap();
        let events = stream.collect_events().await.unwrap();

        let deltas: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                StreamEvent::ReasoningDelta(delta) => Some(delta.delta.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(of_kind(&events, "reasoning_start").len(), 1, "{delta_type}");
        assert_eq!(deltas, ["Step 1. ", "Step 2."], "{delta_type}");
        assert_eq!(of_kind(&events, "reasoning_end").len(), 1, "{delta_type}");
        assert_eq!(stream.reasoning, "Step 1. Step 2.", "{delta_type}");
        assert_eq!(stream.text.as_deref(), Some("Done"), "{delta_type}");
    }
}

#[laravel::test(app = app)]
async fn a_failed_stream_response_without_an_error_object_falls_back_to_unknown_error(_app: Application) {
    let error = stream_error_event(vec![created(), json!({"type": "response.failed", "response": {"error": null}})]).await;

    assert_eq!(error.kind, "unknown_error");
    assert_eq!(error.message, "Unknown error");
}

#[laravel::test(app = app)]
async fn malformed_200_responses_and_failed_status_without_error_object_throw_aiexception(_app: Application) {
    for (response, expected) in [
        (client::response().body("<html>Bad Gateway</html>"), "Open Responses Error: [unknown] Unknown Open Responses error."),
        (client::response().body("\"ok\""), "Open Responses Error: [unknown] Unknown Open Responses error."),
        (client::response().json(body_json(json!([]), json!({"status": "failed", "error": null}))), "The response failed without an error message."),
    ] {
        let _http = client::fake().with("*", response);

        let error = agent().prompt("Hello").provider(Lab::OpenResponses.as_str()).await.unwrap_err();

        assert!(matches!(&error, Error::Ai(m) if m.contains(expected)), "{expected}: {error:?}");
    }
}

#[laravel::test(app = app)]
async fn http_status_errors_map_to_failover_exceptions(_app: Application) {
    type Check = fn(&Error) -> bool;
    let cases: [(u16, &str, Check); 4] = [
        (401, "Unauthorized", |e| matches!(e, Error::InvalidApiKey { .. })),
        (429, "Too many requests", |e| matches!(e, Error::RateLimited(_))),
        (503, "Service unavailable", |e| matches!(e, Error::ProviderOverloaded(_))),
        (400, "Bad request", |e| matches!(e, Error::Request(_))),
    ];
    for (status, message, check) in cases {
        let _http = client::fake().with("*", client::response().status(status).json(json!({"error": {"message": message}})));

        let error = agent().prompt("Hello").provider(Lab::OpenResponses.as_str()).await.unwrap_err();

        assert!(check(&error), "{status}: {error:?}");
    }
}

#[laravel::test(app = my_server_app)]
async fn attachments_map_images_and_documents_and_resolve_provider_options_by_provider_name(_app: Application) {
    let http = client::fake().with("*", text_response("Seen"));
    let seen = Arc::new(Mutex::new(None::<String>));

    let recorder = seen.clone();
    let image = Image::from_base64(STANDARD.encode("png-bytes"), Some("image/png")).with_provider_options_using(move |provider| {
        *recorder.lock().unwrap() = Some(provider.to_string());
        json!({"detail": "high"})
    });

    agent()
        .prompt("Inspect these.")
        .attachments([
            image,
            Image::from_url("https://example.com/photo.png"),
            Document::from_base64(STANDARD.encode("%PDF-1.1"), Some("application/pdf")).named("doc.pdf"),
            Document::from_url("https://example.com/report.pdf").named("report.pdf"),
        ])
        .provider("my-server")
        .await
        .unwrap();

    let content = sent_body(&http, 0)["input"][0]["content"].clone();
    assert_eq!(seen.lock().unwrap().as_deref(), Some("my-server"));
    assert_eq!((&content[1]["type"], &content[1]["detail"]), (&json!("input_image"), &json!("high")));
    assert_eq!((&content[2]["type"], &content[2]["image_url"]), (&json!("input_image"), &json!("https://example.com/photo.png")));
    assert_eq!((&content[3]["type"], &content[3]["filename"]), (&json!("input_file"), &json!("doc.pdf")));
    assert_eq!(
        (&content[4]["type"], &content[4]["file_url"], &content[4]["filename"]),
        (&json!("input_file"), &json!("https://example.com/report.pdf"), &json!("report.pdf"))
    );
}

#[laravel::test(app = app)]
async fn provider_hosted_file_id_attachments_are_rejected(_app: Application) {
    for attachment in [Image::from_id("file_img_1"), Document::from_id("file_doc_1")] {
        let http = client::fake().with("*", text_response("Never"));

        let error = agent().prompt("Inspect").attachments([attachment]).provider(Lab::OpenResponses.as_str()).await.unwrap_err();

        assert!(matches!(&error, Error::InvalidArgument(m) if m.contains("provider-hosted file IDs")), "{error:?}");
        assert!(http.sent().is_empty());
    }
}

#[laravel::test(app = app)]
async fn streaming_multi_step_tool_calls_emit_tool_input_call_and_result_events(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::sequence()
            .push(sse_response(&[
                created(),
                json!({"type": "response.output_item.added", "output_index": 0, "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "FixedNumberGenerator"}}),
                json!({"type": "response.function_call_arguments.delta", "output_index": 0, "item_id": "fc_1", "delta": "{}"}),
                json!({"type": "response.function_call_arguments.done", "output_index": 0, "item_id": "fc_1", "arguments": "{}"}),
                json!({"type": "response.completed", "response": body_json(json!([function_call()]), json!({}))}),
            ]))
            .push(sse_response(&[
                json!({"type": "response.created", "response": {"id": "resp_2", "model": "local-model"}}),
                json!({"type": "response.output_text.delta", "delta": "Result is 72019"}),
                json!({"type": "response.output_text.done", "text": "Result is 72019"}),
                json!({"type": "response.completed", "response": text_json("Result is 72019")}),
            ])),
    );

    let mut stream = agent().with_tools(fixed()).stream("Generate a number").provider(Lab::OpenResponses.as_str()).await.unwrap();
    let events = stream.collect_events().await.unwrap();

    for kind in ["tool_input_start", "tool_input_delta", "tool_call", "tool_result"] {
        assert_eq!(of_kind(&events, kind).len(), 1, "{kind}");
    }
    assert_eq!(stream.text.as_deref(), Some("Result is 72019"));
}

fn on_demand_app() -> Application {
    app_with(|config| {
        let Value::Object(settings) = json!({
            "name": "on-demand",
            "driver": "open-responses",
            "url": "http://localhost:9090/v1",
            "key": "secret-key",
            "headers": {"X-Custom-Header": "abc123"},
            "models": {"text": {"default": "on-demand-model"}},
        }) else {
            unreachable!()
        };
        config.providers.insert("on-demand".into(), settings);
    })
}

#[laravel::test(app = on_demand_app)]
async fn custom_headers_tool_choice_and_on_demand_ai_build_work_for_open_responses(_app: Application) {
    let http = client::fake().with(
        "*",
        client::sequence().push(client::response().json(body_json(json!([function_call()]), json!({})))).push(text_response("72019")),
    );

    let response = AssistantAgent
        .with_tools(fixed())
        .with_middleware([middleware(|step: PendingStep, next: Next| {
            let choice = if step.is_first_step() { ToolChoice::tool("FixedNumberGenerator") } else { ToolChoice::none() };
            next(step.with_tool_choice(Some(choice)))
        })])
        .prompt("Fetch a number.")
        .provider("on-demand")
        .await
        .unwrap();

    let sent = http.sent();
    let (first, second) = (body(&sent[0]), body(&sent[1]));
    assert_eq!(response.text, "72019");
    assert_eq!(sent[0].url(), "http://localhost:9090/v1/responses");
    assert_eq!(sent[0].header("X-Custom-Header"), Some("abc123"));
    assert_eq!(first["model"], "on-demand-model");
    assert_eq!(first["tool_choice"], json!({"type": "function", "name": "FixedNumberGenerator"}));
    assert_eq!(second["tool_choice"], "none");
}

//! Ported from tests/Feature/Providers/OpenAiCompatible/OpenAiCompatibleTest.php.

use laravel::http::Method;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::{Agent, Error, Promptable, ToolChoice, agent};
use serde_json::{Map, Value, json};

use crate::common::agents::{AttributeAgent, AttributeToolChoiceAgent, MultiStepToolAgent, NestedStructuredAgent, StructuredAgent, ToolChoiceAgent};
use crate::common::streaming::tool_input_events;
use crate::helpers::{self, body, completion, fake_response, fake_stream, settings, settings_with, tool_call, tool_call_stream};

const PROVIDER: &str = "openai-compatible";

fn no_url_app() -> Application {
    helpers::app_with(json!({"driver": "openai-compatible", "key": "test-key", "models": {"text": {"default": "local-model"}}}))
}

fn no_model_app() -> Application {
    helpers::app_with(json!({"driver": "openai-compatible", "url": helpers::URL, "key": "test-key"}))
}

fn null_key_app() -> Application {
    helpers::app_with(settings_with(json!({"key": null})))
}

fn absent_key_app() -> Application {
    helpers::app_with(json!({"driver": "openai-compatible", "url": helpers::URL, "models": {"text": {"default": "local-model"}}}))
}

fn stream_options_app() -> Application {
    helpers::app_with(settings_with(json!({"stream_options": {"include_usage": true}})))
}

fn lm_studio_app() -> Application {
    helpers::app_with_providers(vec![
        ("openai-compatible", settings()),
        (
            "lm-studio",
            json!({"driver": "openai-compatible", "url": "http://localhost:4321/v1", "key": "lm-studio-key", "models": {"text": {"default": "lm-studio-model"}}}),
        ),
    ])
}

fn named_instances_app() -> Application {
    helpers::app_with_providers(vec![
        ("openai-compatible", settings()),
        (
            "lm-studio",
            json!({"driver": "openai-compatible", "url": "http://localhost:4321/v1", "key": "lm-studio-key", "models": {"text": {"default": "lm-studio-model"}}}),
        ),
        ("vllm", json!({"driver": "openai-compatible", "url": "http://localhost:8000/v1", "key": "vllm-key", "models": {"text": {"default": "vllm-model"}}})),
    ])
}

/// An agent whose provider options are keyed by the provider instance's name.
struct OptionsAgent(fn(&str) -> Value);

impl Agent for OptionsAgent {
    fn instructions(&self) -> String {
        "You are a helpful assistant.".into()
    }

    fn provider_options(&self, provider: &str) -> Option<Map<String, Value>> {
        (self.0)(provider).as_object().cloned()
    }
}

async fn drain(agent: impl Agent) -> Vec<StreamEvent> {
    let mut response = agent.stream("Generate").provider(PROVIDER).await.unwrap();
    response.collect_events().await.unwrap()
}

fn count(events: &[StreamEvent], kind: &str) -> usize {
    events.iter().filter(|e| e.kind() == kind).count()
}

#[laravel::test(app = no_url_app)]
async fn throws_when_no_url_is_configured(_app: Application) {
    let _http = client::fake().with("*", fake_response("Hello"));

    let error = agent().prompt("Hello").provider(PROVIDER).await.unwrap_err();

    assert!(matches!(&error, Error::InvalidArgument(message) if message.contains("requires a 'url'")), "{error:?}");
}

#[laravel::test(app = no_model_app)]
async fn throws_when_no_default_model_is_configured_and_none_is_passed(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    let error = agent().prompt("Hello").provider(PROVIDER).await.unwrap_err();

    assert!(matches!(&error, Error::InvalidArgument(message) if message.contains("requires a default text model")), "{error:?}");
    http.assert_nothing_sent();
}

#[laravel::test(app = helpers::app)]
async fn text_requests_use_the_configured_base_url_and_path(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello from local model"));

    let response = agent().prompt("Hello").provider(PROVIDER).await.unwrap();

    assert_eq!(response.text, "Hello from local model");
    assert_eq!(response.meta.provider.as_deref(), Some(PROVIDER));
    http.assert_sent(|request| *request.method() == Method::POST && request.url() == "http://localhost:1234/v1/chat/completions");
}

#[laravel::test(app = helpers::app)]
async fn request_sends_bearer_token_authorization(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    agent().prompt("Hello").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| request.header("Authorization") == Some("Bearer test-key"));
}

#[laravel::test(app = null_key_app)]
async fn request_omits_authorization_header_when_no_key_is_configured(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    agent().prompt("Hello").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| request.header("Authorization").is_none());
}

#[laravel::test(app = absent_key_app)]
async fn request_works_when_the_key_is_absent_from_the_config_entirely(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    agent().prompt("Hello").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| request.header("Authorization").is_none());
}

#[laravel::test(app = helpers::app)]
async fn structured_output_defaults_to_json_schema_response_format(_app: Application) {
    let http = client::fake().with("*", fake_response(r#"{"symbol": "Au"}"#));

    StructuredAgent.prompt("What is the symbol for Gold?").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| {
        let format = &body(request)["response_format"];
        format["type"] == "json_schema" && format["json_schema"]["strict"] == true
    });
}

#[laravel::test(app = helpers::app)]
async fn structured_output_without_strict_attribute_sends_strict_false_in_response_format(_app: Application) {
    let http = client::fake().with("*", fake_response(r#"{"elements": []}"#));

    NestedStructuredAgent.prompt("List elements.").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| {
        let format = &body(request)["response_format"];
        format["type"] == "json_schema" && format["json_schema"]["strict"] == false
    });
}

#[laravel::test(app = helpers::app)]
async fn structured_response_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", fake_response(r#"{"symbol": "Au"}"#));

    let response = StructuredAgent.prompt("What is the symbol for Gold?").provider(PROVIDER).await.unwrap();

    assert_eq!(response["symbol"], "Au");
}

#[laravel::test(app = helpers::app)]
async fn structured_response_tolerates_a_markdown_code_fence(_app: Application) {
    let _http = client::fake().with("*", fake_response("```json\n{\"symbol\": \"Au\"}\n```"));

    let response = StructuredAgent.prompt("What is the symbol for Gold?").provider(PROVIDER).await.unwrap();

    assert_eq!(response["symbol"], "Au");
}

#[laravel::test(app = helpers::app)]
async fn required_tool_choice_forces_the_model_to_call_a_tool(_app: Application) {
    let http = client::fake().with("*", fake_response("42"));

    ToolChoiceAgent::new(ToolChoice::required()).prompt("Give me a number").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == "required");
}

#[laravel::test(app = helpers::app)]
async fn required_tool_choice_can_be_set_via_attribute(_app: Application) {
    let http = client::fake().with("*", fake_response("42"));

    AttributeToolChoiceAgent.prompt("Give me a number").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == "required");
}

#[laravel::test(app = helpers::app)]
async fn named_tool_choice_forces_a_specific_function(_app: Application) {
    let http = client::fake().with("*", fake_response("42"));

    ToolChoiceAgent::new(ToolChoice::tool("custom_named_tool")).prompt("Give me a number").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == json!({"type": "function", "function": {"name": "custom_named_tool"}}));
}

#[laravel::test(app = helpers::app)]
async fn none_tool_choice_prevents_tool_calls(_app: Application) {
    let http = client::fake().with("*", fake_response("Sure"));

    ToolChoiceAgent::new(ToolChoice::none()).prompt("Just talk").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| body(request)["tool_choice"] == "none");
}

#[laravel::test(app = helpers::app)]
async fn max_tokens_uses_the_max_tokens_field_by_default(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    AttributeAgent.prompt("Hello").provider(PROVIDER).await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["max_tokens"] == 4096 && body.get("max_completion_tokens").is_none()
    });
}

#[laravel::test(app = helpers::app)]
async fn response_usage_is_parsed_using_the_openai_standard_shape(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::response().json(json!({
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "model": "local-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "prompt_tokens_details": {"cached_tokens": 40},
                "completion_tokens_details": {"reasoning_tokens": 10},
            },
        })),
    );

    let response = agent().prompt("Hello").provider(PROVIDER).await.unwrap();

    assert_eq!(response.usage.input_tokens, 100);
    assert_eq!(response.usage.output_tokens, 50);
    assert_eq!(response.usage.cache_read_input_tokens, Some(40));
    assert_eq!(response.usage.reasoning_tokens, Some(10));
}

#[laravel::test(app = helpers::app)]
async fn streaming_omits_stream_options_by_default(_app: Application) {
    let http = client::fake().with("*", fake_stream());

    agent().stream("Hello").provider(PROVIDER).await.unwrap().collect_events().await.unwrap();

    http.assert_sent(|request| {
        let body = body(request);
        body["stream"] == true && body.get("stream_options").is_none()
    });
}

#[laravel::test(app = stream_options_app)]
async fn streaming_sends_stream_options_when_configured_on_the_instance(_app: Application) {
    let http = client::fake().with("*", fake_stream());

    agent().stream("Hello").provider(PROVIDER).await.unwrap().collect_events().await.unwrap();

    http.assert_sent(|request| body(request)["stream_options"]["include_usage"] == true);
}

#[laravel::test(app = helpers::app)]
async fn streaming_sends_stream_options_supplied_via_provider_options(_app: Application) {
    let http = client::fake().with("*", fake_stream());

    let mut response = OptionsAgent(|_| json!({"stream_options": {"include_usage": true}})).stream("Hello").provider(PROVIDER).await.unwrap();
    response.collect_events().await.unwrap();

    http.assert_sent(|request| body(request)["stream_options"]["include_usage"] == true);
}

#[laravel::test(app = lm_studio_app)]
async fn custom_named_instances_use_their_own_configured_base_url_and_model(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello from LM Studio"));

    let response = agent().prompt("Hello").provider("lm-studio").await.unwrap();

    assert_eq!(response.text, "Hello from LM Studio");
    assert_eq!(response.meta.provider.as_deref(), Some("lm-studio"));
    http.assert_sent(|request| {
        request.url() == "http://localhost:4321/v1/chat/completions"
            && request.header("Authorization") == Some("Bearer lm-studio-key")
            && body(request)["model"] == "lm-studio-model"
    });
}

#[laravel::test(app = named_instances_app)]
async fn named_instances_resolve_provider_options_by_their_instance_name(_app: Application) {
    let http = client::fake().with("*", fake_response("Hello"));

    let options = |provider: &str| match provider {
        "lm-studio" => json!({"top_k": 40}),
        "vllm" => json!({"top_k": 10}),
        _ => json!({}),
    };
    OptionsAgent(options).prompt("Hello").provider("lm-studio").await.unwrap();
    OptionsAgent(options).prompt("Hello").provider("vllm").await.unwrap();

    http.assert_sent(|request| request.url() == "http://localhost:4321/v1/chat/completions" && body(request)["top_k"] == 40);
    http.assert_sent(|request| request.url() == "http://localhost:8000/v1/chat/completions" && body(request)["top_k"] == 10);
}

#[laravel::test(app = helpers::app)]
async fn prompting_runs_a_tool_call_that_finishes_with_stop(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::sequence()
            .push(client::response().json(json!({
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "model": "local-model",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": null, "tool_calls": [tool_call("call_123", "{}")]},
                    "finish_reason": "stop",
                }],
            })))
            .push(client::response().json(completion("Done"))),
    );

    let response = MultiStepToolAgent.prompt("Generate").provider(PROVIDER).await.unwrap();

    assert_eq!(response.tool_results.len(), 1);
    assert_eq!(response.text, "Done");
}

#[laravel::test(app = helpers::app)]
async fn streaming_runs_a_tool_call_that_arrives_without_an_index(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::sequence()
            .push(tool_call_stream(vec![json!([tool_call("call_123", "")]), json!([{"function": {"arguments": "{}"}}])], "tool_calls"))
            .push(fake_stream()),
    );

    let events = drain(MultiStepToolAgent).await;

    assert_eq!(count(&events, "tool_call"), 1);
    assert_eq!(count(&events, "tool_result"), 1);
}

#[laravel::test(app = helpers::app)]
async fn streaming_runs_a_tool_call_that_finishes_with_stop(_app: Application) {
    let mut call = tool_call("call_123", "{}");
    call["index"] = 0.into();
    let _http = client::fake().with("*", client::sequence().push(tool_call_stream(vec![json!([call])], "stop")).push(fake_stream()));

    let events = drain(MultiStepToolAgent).await;

    assert_eq!(count(&events, "tool_call"), 1);
    assert_eq!(count(&events, "tool_result"), 1);
}

#[laravel::test(app = helpers::app)]
async fn streaming_runs_two_whole_tool_calls_that_arrive_without_an_index(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::sequence()
            .push(tool_call_stream(vec![json!([tool_call("call_1", "{}")]), json!([tool_call("call_2", "{}")])], "tool_calls"))
            .push(fake_stream()),
    );

    let events = drain(MultiStepToolAgent).await;

    assert_eq!(count(&events, "tool_call"), 2);
    assert_eq!(count(&events, "tool_result"), 2);
}

#[laravel::test(app = helpers::app)]
async fn streaming_emits_the_tool_input_as_it_arrives_before_the_tool_call(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::sequence()
            .push(tool_call_stream(
                vec![
                    json!([tool_call("call_123", "")]),
                    json!([{"function": {"arguments": "{\"sta"}}]),
                    json!([{"function": {"arguments": "rt\":1}"}}]),
                ],
                "tool_calls",
            ))
            .push(fake_stream()),
    );

    let events = drain(MultiStepToolAgent).await;

    assert_eq!(
        tool_input_events(&events),
        vec![
            json!(["start", "call_123", "FixedNumberGenerator"]),
            json!(["delta", "call_123", "{\"sta"]),
            json!(["delta", "call_123", "rt\":1}"]),
            json!(["call", "call_123", {"start": 1}]),
        ]
    );
}

#[laravel::test(app = helpers::app)]
async fn streaming_emits_no_tool_input_for_a_call_whose_id_arrives_after_it_starts(_app: Application) {
    let _http = client::fake().with(
        "*",
        client::sequence()
            .push(tool_call_stream(
                vec![
                    json!([{"index": 0, "function": {"name": "FixedNumberGenerator", "arguments": "{\"sta"}}]),
                    json!([{"index": 0, "id": "call_123", "function": {"arguments": "rt\":1}"}}]),
                ],
                "tool_calls",
            ))
            .push(fake_stream()),
    );

    let events = tool_input_events(&drain(MultiStepToolAgent).await);

    let kinds: Vec<&Value> = events.iter().map(|e| &e[0]).collect();
    assert_eq!(kinds, [&json!("call")]);
    assert_eq!(events[0][2], json!({"start": 1}));
}

#[laravel::test(app = helpers::app)]
async fn streaming_fails_tool_calls_cut_off_by_the_length_limit_instead_of_running_them(_app: Application) {
    let mut call = tool_call("call_123", "{\"min\":");
    call["index"] = 0.into();
    let _http = client::fake().with("*", tool_call_stream(vec![json!([call])], "length"));

    let events = drain(MultiStepToolAgent).await;

    assert_eq!(count(&events, "tool_call"), 0);
    assert_eq!(count(&events, "tool_result"), 0);
    let errors: Vec<_> = events.iter().filter_map(|e| if let StreamEvent::ToolInputError(e) = e { Some(e) } else { None }).collect();
    assert_eq!(errors.len(), 1);
    assert_eq!(errors[0].tool_id, "call_123");
    assert_eq!(errors[0].input, "{\"min\":");
}

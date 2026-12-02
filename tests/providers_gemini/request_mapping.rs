//! Ported from tests/Feature/Providers/Gemini/RequestMappingTest.php.

use laravel::http::client::{self, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::responses::data::FinishReason;
use laravel_ai_rs::{Promptable, ToolChoice};
use serde_json::{Value, json};

use crate::common::agents::{
    AssistantAgent, AttributeToolChoiceAgent, NestedStructuredAgent, NullableStructuredAgent, StructuredAgent, ToolChoiceAgent, ToolUsingAgent,
};
use crate::common::gemini::{
    self, body, interaction, model_output, model_output_with, structured_response, text_response, thought_step, tool_call_response,
};

const HOST: &str = "generativelanguage.googleapis.com/*";

/// `sentRequest()`: the first request sent.
fn sent(http: &client::HttpFake) -> Request {
    http.sent().into_iter().next().expect("a request was sent")
}

fn fake(response: client::FakeResponse) -> client::HttpFake {
    client::fake().with(HOST, response)
}

fn fake_interaction(steps: Value, usage: Value, status: &str) -> client::HttpFake {
    fake(client::response().json(interaction(steps, usage, status)))
}

// request structure

#[laravel::test(app = gemini::app)]
async fn request_posts_to_the_interactions_endpoint_with_the_model_in_the_body(_app: Application) {
    let http = fake(text_response("Laravel is great"));

    AssistantAgent.prompt("What is Laravel?").provider("gemini").model("gemini-3.7-flash").await.unwrap();

    let request = sent(&http);
    let body = body(&request);
    assert!(request.url().ends_with("/interactions"));
    assert_eq!(body["model"], "gemini-3.7-flash");
    assert_eq!(body["input"][0]["type"], "user_input");
    assert_eq!(body["input"][0]["content"], json!([{"type": "text", "text": "What is Laravel?"}]));
}

#[laravel::test(app = gemini::app)]
async fn history_is_replayed_rather_than_left_to_gemini_to_store(_app: Application) {
    let http = fake(text_response("Hello"));

    AssistantAgent.prompt("Hi").provider("gemini").await.unwrap();

    let body = body(&sent(&http));
    assert_eq!(body["store"], false);
    assert!(body.get("previous_interaction_id").is_none());
}

#[laravel::test(app = gemini::app)]
async fn system_instructions_are_sent_as_a_plain_string(_app: Application) {
    let http = fake(text_response("Hello"));

    AssistantAgent.prompt("Hi").provider("gemini").await.unwrap();

    assert!(body(&sent(&http))["system_instruction"].as_str().is_some_and(|s| s.contains("helpful")));
}

#[laravel::test(app = gemini::app)]
async fn request_without_tools_excludes_tool_fields(_app: Application) {
    let http = fake(text_response("Hello"));

    AssistantAgent.prompt("Hi").provider("gemini").await.unwrap();

    let body = body(&sent(&http));
    assert!(body.get("tools").is_none());
    assert!(body.pointer("/generation_config/tool_choice").is_none());
}

fn keyed_app() -> Application {
    gemini::app_with(|settings| {
        settings.insert("key".into(), "test-key".into());
    })
}

#[laravel::test(app = keyed_app)]
async fn request_sends_api_key_header(_app: Application) {
    let http = fake(text_response("Hello"));

    AssistantAgent.prompt("Hi").provider("gemini").await.unwrap();

    http.assert_sent(|request| request.header("x-goog-api-key") == Some("test-key"));
}

fn keyless_app() -> Application {
    gemini::app_with(|settings| {
        settings.insert("key".into(), Value::Null);
    })
}

#[laravel::test(app = keyless_app)]
async fn request_omits_the_api_key_header_when_no_key_is_configured(_app: Application) {
    let http = fake(text_response("Hello"));

    AssistantAgent.prompt("Hi").provider("gemini").await.unwrap();

    http.assert_sent(|request| request.header("x-goog-api-key").is_none());
}

#[laravel::test(app = gemini::app)]
async fn tool_choice_is_omitted_to_rely_on_the_gemini_default(_app: Application) {
    let http = fake(text_response("The number is 42"));

    ToolUsingAgent::fixed().prompt("Generate a number").provider("gemini").await.unwrap();

    let body = body(&sent(&http));
    assert!(body.get("tools").is_some());
    assert!(body.pointer("/generation_config/tool_choice").is_none());
}

#[laravel::test(app = gemini::app)]
async fn function_call_id_is_extracted_from_response(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::sequence().push(tool_call_response("FixedNumberGenerator", Some("call_abc123"))).push(text_response("Done")),
    );

    let response = ToolUsingAgent::fixed().prompt("Generate").provider("gemini").await.unwrap();

    assert_eq!(response.steps.first().and_then(|s| s.tool_calls.first()).map(|c| c.id.as_str()), Some("call_abc123"));
}

// structured output

#[laravel::test(app = gemini::app)]
async fn structured_output_uses_the_response_format_schema(_app: Application) {
    let http = fake(structured_response(json!({"symbol": "Fe"})));

    StructuredAgent.prompt("What is the symbol for Iron?").provider("gemini").await.unwrap();

    let format = body(&sent(&http))["response_format"].clone();
    assert_eq!(format["type"], "text");
    assert_eq!(format["mime_type"], "application/json");
    assert!(format["schema"]["properties"].get("symbol").is_some());
}

#[laravel::test(app = gemini::app)]
async fn structured_response_is_correctly_parsed(_app: Application) {
    let _http = fake(structured_response(json!({"symbol": "Fe"})));

    let response = StructuredAgent.prompt("What is the symbol for Iron?").provider("gemini").await.unwrap();

    assert_eq!(response.structured.as_ref().unwrap()["symbol"], "Fe");
}

#[laravel::test(app = gemini::app)]
async fn nested_structured_output_keeps_the_item_schema_closed(_app: Application) {
    let http = fake(structured_response(json!({"elements": [{"atomicNumber": 1, "symbol": "H"}]})));

    NestedStructuredAgent.prompt("List noble gases?").provider("gemini").await.unwrap();

    assert_eq!(body(&sent(&http))["response_format"]["schema"]["properties"]["elements"]["items"]["additionalProperties"], false);
}

#[laravel::test(app = gemini::app)]
async fn nullable_schema_types_are_preserved_in_the_response_schema(_app: Application) {
    let http = fake(structured_response(json!({"symbol": "He", "meltingPoint": null, "boilingPoint": -268.9})));

    NullableStructuredAgent.prompt("Properties of Helium?").provider("gemini").await.unwrap();

    let properties = body(&sent(&http))["response_format"]["schema"]["properties"].clone();
    assert_eq!(properties["meltingPoint"], json!({"type": ["number", "null"]}));
    assert_eq!(properties["boilingPoint"], json!({"type": ["number", "null"]}));
}

// usage parsing

#[laravel::test(app = gemini::app)]
async fn response_usage_is_correctly_parsed(_app: Application) {
    let _http = fake_interaction(
        json!([model_output("Hello")]),
        json!({"total_input_tokens": 25, "total_output_tokens": 15, "total_tokens": 40, "total_cached_tokens": 5, "total_thought_tokens": 10}),
        "completed",
    );

    let usage = AssistantAgent.prompt("Hi").provider("gemini").await.unwrap().usage;

    assert_eq!(usage.input_tokens, 25);
    assert_eq!(usage.output_tokens, 25);
    assert_eq!(usage.cache_read_input_tokens, Some(5));
    assert_eq!(usage.reasoning_tokens, Some(10));
}

#[laravel::test(app = gemini::app)]
async fn usage_without_cached_tokens_uses_full_prompt_count(_app: Application) {
    let _http = fake_interaction(
        json!([model_output("Hi")]),
        json!({"total_input_tokens": 100, "total_output_tokens": 50, "total_tokens": 150}),
        "completed",
    );

    let usage = AssistantAgent.prompt("Hi").provider("gemini").await.unwrap().usage;

    assert_eq!(usage.input_tokens, 100);
    assert_eq!(usage.output_tokens, 50);
    assert_eq!(usage.cache_read_input_tokens, None);
}

#[laravel::test(app = gemini::app)]
async fn thought_steps_are_separated_from_the_answer_text(_app: Application) {
    let _http = fake_interaction(json!([thought_step("Internal reasoning..."), model_output("The answer is 42.")]), json!({}), "completed");

    let response = AssistantAgent.prompt("Question?").provider("gemini").await.unwrap();

    assert_eq!(response.text, "The answer is 42.");
}

#[laravel::test]
async fn finish_reason_maps_from_the_interaction_status() {
    for (status, expected) in
        [("completed", FinishReason::Stop), ("incomplete", FinishReason::Length), ("requires_action", FinishReason::ToolCalls)]
    {
        gemini::app()
            .scope(async || {
                let _http = fake_interaction(json!([model_output("Response")]), json!({}), status);

                let response = AssistantAgent.prompt("Hi").provider("gemini").await.unwrap();

                assert_eq!(response.steps.last().unwrap().finish_reason, expected, "{status}");
            })
            .await;
    }
}

#[laravel::test(app = gemini::app)]
async fn a_safety_error_maps_to_the_content_filter_finish_reason(_app: Application) {
    let mut data = interaction(json!([model_output("")]), json!({}), "failed");
    data["errors"] = json!([{"code": "BLOCKED_SAFETY", "message": "Blocked for safety reasons."}]);
    let _http = fake(client::response().json(data));

    let response = AssistantAgent.prompt("Hi").provider("gemini").await.unwrap();

    assert_eq!(response.steps.last().unwrap().finish_reason, FinishReason::ContentFilter);
}

// citations

#[laravel::test(app = gemini::app)]
async fn annotations_on_the_model_output_become_citations(_app: Application) {
    let _http = fake_interaction(
        json!([
            {"type": "google_search_call", "content": [{"type": "text", "text": "who won euro 2024"}]},
            model_output_with("Spain won Euro 2024.", json!([
                {"type": "url_citation", "start_index": 0, "end_index": 20, "url": "https://example.com/euro", "title": "Euro 2024"},
                {"type": "url_citation", "start_index": 0, "end_index": 20, "url": "https://example.com/spain", "title": "Spain Wins"},
            ])),
        ]),
        json!({}),
        "completed",
    );

    let response = AssistantAgent.prompt("Who won Euro 2024?").provider("gemini").await.unwrap();

    let citations = &response.meta.citations;
    assert_eq!(citations.len(), 2);
    assert_eq!(citations[0].url, "https://example.com/euro");
    assert_eq!(citations[0].title.as_deref(), Some("Euro 2024"));
    assert_eq!(citations[1].url, "https://example.com/spain");
}

#[laravel::test(app = gemini::app)]
async fn duplicate_citations_are_deduplicated_by_url(_app: Application) {
    let _http = fake_interaction(
        json!([model_output_with("Content.", json!([
            {"type": "url_citation", "url": "https://example.com/same", "title": "Title A"},
            {"type": "url_citation", "url": "https://example.com/same", "title": "Title B"},
        ]))]),
        json!({}),
        "completed",
    );

    let response = AssistantAgent.prompt("Query").provider("gemini").await.unwrap();

    assert_eq!(response.meta.citations.len(), 1);
}

#[laravel::test(app = gemini::app)]
async fn a_response_without_annotations_reports_no_citations(_app: Application) {
    let _http = fake(text_response("No sources here."));

    let response = AssistantAgent.prompt("Query").provider("gemini").await.unwrap();

    assert!(response.meta.citations.is_empty());
}

// tool choice

#[laravel::test(app = gemini::app)]
async fn required_tool_choice_sends_any_mode(_app: Application) {
    let http = fake(text_response("The number is 42"));

    ToolChoiceAgent::new(ToolChoice::required()).prompt("Generate a number").provider("gemini").await.unwrap();

    assert_eq!(body(&sent(&http))["generation_config"]["tool_choice"], "any");
}

#[laravel::test(app = gemini::app)]
async fn required_tool_choice_can_be_set_via_attribute(_app: Application) {
    let http = fake(text_response("The number is 42"));

    AttributeToolChoiceAgent.prompt("Generate a number").provider("gemini").await.unwrap();

    assert_eq!(body(&sent(&http))["generation_config"]["tool_choice"], "any");
}

#[laravel::test(app = gemini::app)]
async fn named_tool_choice_restricts_the_allowed_tools(_app: Application) {
    let http = fake(text_response("The number is 42"));

    ToolChoiceAgent::new(ToolChoice::tool("custom_named_tool")).prompt("Generate a number").provider("gemini").await.unwrap();

    assert_eq!(
        body(&sent(&http))["generation_config"]["tool_choice"],
        json!({"allowed_tools": {"mode": "any", "tools": ["custom_named_tool"]}})
    );
}

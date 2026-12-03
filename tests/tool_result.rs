//! Ported from tests/Unit/Responses/Data/ToolResultTest.php and
//! tests/Unit/Streaming/ToolResultTest.php, which share this file name.
//!
//! PHP's `toArray()` and `fromArray()` are the result's serde serialization here; a
//! streamed tool result's `toArray()` is `StreamEvent::to_value()`.

use laravel_ai_rs::responses::data::ToolResult;
use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::ToolResult as ToolResultEvent;
use serde_json::{Map, Value, json};

fn result(value: Value) -> ToolResult {
    ToolResult::new("id", "name", Map::new(), value)
}

fn failed(value: Value) -> ToolResult {
    ToolResult { failed: true, ..result(value) }
}

fn denied(value: Value) -> ToolResult {
    ToolResult { denied: true, ..result(value) }
}

#[test]
fn tool_result_stores_all_properties() {
    let result = ToolResult::new("call_123", "get_weather", json!({"city": "London"}).as_object().cloned().unwrap(), json!({"temp": 20}))
        .with_result_id("msg_789");

    assert_eq!(result.id, "call_123");
    assert_eq!(result.name, "get_weather");
    assert_eq!(Value::Object(result.arguments.clone()), json!({"city": "London"}));
    assert_eq!(result.result, json!({"temp": 20}));
    assert_eq!(result.result_id.as_deref(), Some("msg_789"));
}

#[test]
fn tool_result_to_array_returns_all_properties() {
    assert_eq!(
        serde_json::to_string(&result(json!("raw result"))).unwrap(),
        r#"{"id":"id","name":"name","arguments":{},"result":"raw result","result_id":null}"#
    );
}

#[test]
fn tool_result_json_serialize_returns_to_array() {
    let result = result(json!("val"));

    let json: Value = serde_json::from_str(&serde_json::to_string(&result).unwrap()).unwrap();

    assert_eq!(json, serde_json::to_value(&result).unwrap());
}

#[test]
fn tool_result_to_array_includes_the_denied_key_only_when_denied() {
    assert!(serde_json::to_value(result(json!("val"))).unwrap().get("denied").is_none());
    assert_eq!(serde_json::to_value(denied(json!("val"))).unwrap()["denied"], true);
}

#[test]
fn tool_result_from_array_hydrates_the_denied_flag_from_its_key() {
    let hydrate = |value: Value| serde_json::from_value::<ToolResult>(value).unwrap();

    assert!(!hydrate(json!({"id": "id", "name": "name", "arguments": {}, "result": "val"})).denied);
    assert!(hydrate(json!({"id": "id", "name": "name", "arguments": {}, "result": "val", "denied": true})).denied);
}

#[test]
fn tool_result_to_array_includes_the_failed_key_only_when_failed() {
    assert!(serde_json::to_value(result(json!("val"))).unwrap().get("failed").is_none());
    assert_eq!(serde_json::to_value(failed(json!("Tool not found"))).unwrap()["failed"], true);
}

#[test]
fn tool_result_from_array_hydrates_the_failed_flag_from_its_key() {
    let hydrate = |value: Value| serde_json::from_value::<ToolResult>(value).unwrap();

    assert!(!hydrate(json!({"id": "id", "name": "name", "arguments": {}, "result": "val"})).failed);
    assert!(hydrate(json!({"id": "id", "name": "name", "arguments": {}, "result": "val", "failed": true})).failed);
}

#[test]
fn tool_result_reports_its_error_only_when_the_call_did_not_succeed() {
    assert!(result(json!("Berlin")).successful());
    assert_eq!(result(json!("Berlin")).error(), None);
    assert!(!failed(json!("Tool not found")).successful());
    assert_eq!(failed(json!("Tool not found")).error(), Some("Tool not found"));
    assert!(!denied(json!("Rejected")).successful());
    assert_eq!(denied(json!("Rejected")).error(), Some("Rejected"));
    assert_eq!(failed(json!({"code": 500})).error(), None);
}

#[test]
fn tool_result_text_serializes_array_results_without_escaping_slashes_or_unicode() {
    assert_eq!(result(json!({"url": "https://example.com/report", "city": "Genève"})).text(), r#"{"url":"https://example.com/report","city":"Genève"}"#);
}

#[test]
fn tool_result_text_passes_through_strings_and_casts_everything_else() {
    assert_eq!(result(json!("https://example.com/report")).text(), "https://example.com/report");
    assert_eq!(result(json!(72)).text(), "72");
}

fn event(tool_result: ToolResult, preliminary: bool) -> StreamEvent {
    StreamEvent::ToolResult(ToolResultEvent {
        id: "event-1".into(),
        invocation_id: None,
        tool_result,
        successful: true,
        error: None,
        denied: false,
        preliminary,
        timestamp: 100,
    })
}

#[test]
fn a_preliminary_result_flags_itself_while_keeping_the_identity_of_the_tool_call_it_belongs_to() {
    let result = ToolResult::new("call-1", "research_agent", json!({"task": "Research"}).as_object().cloned().unwrap(), "Working...");

    let event = event(result, true).with_invocation_id("parent-invocation");

    assert_eq!(
        serde_json::to_string(&event.to_value()).unwrap(),
        serde_json::to_string(&json!({
            "id": "event-1",
            "invocation_id": "parent-invocation",
            "type": "tool_result",
            "tool_id": "call-1",
            "tool_name": "research_agent",
            "result": "Working...",
            "successful": true,
            "error": null,
            "denied": false,
            "preliminary": true,
            "timestamp": 100,
        }))
        .unwrap()
    );
}

#[test]
fn a_settled_result_says_nothing_about_being_preliminary() {
    let event = event(ToolResult::new("call-1", "research_agent", Map::new(), "done"), false);

    assert!(event.to_value().get("preliminary").is_none());
}

//! Ported from tests/Unit/Gateway/OpenResponses/ParsesTextResponsesTest.php.

use laravel_ai_rs::gateway::open_responses::OpenResponsesGateway;
use laravel_ai_rs::responses::data::FinishReason;
use serde_json::{Value, json};

/// `responsesMessage()`.
fn message(texts: &[&str]) -> Value {
    json!({
        "type": "message",
        "status": "completed",
        "role": "assistant",
        "content": texts.iter().map(|text| json!({"type": "output_text", "text": text, "annotations": []})).collect::<Vec<_>>(),
    })
}

fn text(output: Value) -> String {
    OpenResponsesGateway::extract_text(output.as_array().unwrap())
}

#[test]
fn text_is_read_from_a_single_message() {
    assert_eq!(text(json!([message(&["Hello"])])), "Hello");
}

#[test]
fn text_is_collected_in_order_across_every_message_and_output_text_part() {
    let output = json!([
        {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "Thinking"}]},
        message(&["First", " part"]),
        {"type": "web_search_call", "id": "ws_1", "status": "completed"},
        message(&[" second"]),
    ]);

    assert_eq!(text(output), "First part second");
}

#[test]
fn text_survives_trailing_function_calls_and_extension_items() {
    let output = json!([
        message(&["Let me check."]),
        {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "lookup", "arguments": "{}", "status": "completed"},
        {"type": "acme:trace", "id": "tr_1", "content": [{"type": "output_text", "text": "not model text"}]},
    ]);

    assert_eq!(text(output), "Let me check.");
}

#[test]
fn refusals_and_other_non_text_parts_are_not_reported_as_text() {
    let output = json!([{
        "type": "message",
        "content": [{"type": "refusal", "refusal": "No."}, {"type": "output_text", "text": "Yes"}],
    }]);

    assert_eq!(text(output), "Yes");
}

#[test]
fn text_is_empty_without_any_message() {
    assert_eq!(text(json!([])), "");
    assert_eq!(text(json!([{"type": "function_call", "name": "x", "arguments": "{}"}])), "");
}

#[test]
fn the_finish_reason_ignores_trailing_extension_items() {
    for (name, output, expected) in [
        ("message then extension", json!([message(&["Hi"]), {"type": "acme:usage", "status": "in_progress"}]), FinishReason::Stop),
        (
            "function call then extension",
            json!([{"type": "function_call", "status": "completed", "name": "x", "arguments": "{}"}, {"type": "acme:trace"}]),
            FinishReason::ToolCalls,
        ),
        ("message without extension", json!([message(&["Hi"])]), FinishReason::Stop),
        ("only extension items", json!([{"type": "acme:trace"}]), FinishReason::Unknown),
    ] {
        assert_eq!(OpenResponsesGateway::extract_finish_reason(&json!({"status": "completed", "output": output})), expected, "{name}");
    }
}

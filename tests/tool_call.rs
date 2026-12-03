//! Ported from tests/Unit/Responses/Data/ToolCallTest.php.

use laravel_ai_rs::responses::data::ToolCall;
use serde_json::json;

#[test]
fn tool_call_stores_all_properties() {
    let call = ToolCall {
        id: "call_123".into(),
        name: "get_weather".into(),
        arguments: json!({"city": "San Francisco"}).as_object().cloned().unwrap(),
        result_id: Some("res_456".into()),
        reasoning_id: Some("reason_789".into()),
        reasoning_summary: Some(json!({"thought": "I should check the weather"})),
        reasoning_encrypted_content: Some("enc-blob-1".into()),
        thought_signature: Some("sig-1".into()),
    };

    assert_eq!(call.id, "call_123");
    assert_eq!(call.name, "get_weather");
    assert_eq!(serde_json::Value::Object(call.arguments.clone()), json!({"city": "San Francisco"}));
    assert_eq!(call.result_id.as_deref(), Some("res_456"));
    assert_eq!(call.reasoning_id.as_deref(), Some("reason_789"));
    assert_eq!(call.reasoning_summary, Some(json!({"thought": "I should check the weather"})));
    assert_eq!(call.reasoning_encrypted_content.as_deref(), Some("enc-blob-1"));
    assert_eq!(call.thought_signature.as_deref(), Some("sig-1"));
}

#[test]
fn tool_call_to_array_returns_all_properties() {
    let call = ToolCall::new("id", "name", json!({"arg": "val"}).as_object().cloned().unwrap());

    assert_eq!(
        serde_json::to_string(&call).unwrap(),
        r#"{"id":"id","name":"name","arguments":{"arg":"val"},"result_id":null,"reasoning_id":null,"reasoning_summary":null,"reasoning_encrypted_content":null,"thought_signature":null}"#
    );
}

#[test]
fn tool_call_json_serialize_returns_to_array() {
    let call = ToolCall::new("id", "name", Default::default());

    let json: serde_json::Value = serde_json::from_str(&serde_json::to_string(&call).unwrap()).unwrap();

    assert_eq!(json, serde_json::to_value(&call).unwrap());
}

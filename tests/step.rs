//! Ported from tests/Unit/Responses/Data/StepTest.php.
//!
//! PHP's `toArray()` keeps the usage and meta objects; here the step serializes them too.

use laravel_ai_rs::responses::data::{FinishReason, Meta, ProviderToolCall, Step, TextUsage};
use serde_json::json;

#[test]
fn step_to_array_returns_all_properties_including_serialized_usage_and_meta() {
    let usage = TextUsage::new(10, 5);
    let meta = Meta::new("openai", "gpt-4o");
    let call = ProviderToolCall { id: "ws-1".into(), kind: "web_search_call".into(), data: json!({"query": "laravel"}).as_object().cloned().unwrap() };
    let step = Step {
        text: "test".into(),
        finish_reason: FinishReason::Stop,
        usage,
        meta: meta.clone(),
        reasoning: "Thinking.".into(),
        replay_blocks: vec![json!({"type": "thinking", "signature": "sig-1"})],
        provider_tool_calls: vec![call.clone()],
        ..Default::default()
    };

    let array = serde_json::to_value(&step).unwrap();

    assert_eq!(array["text"], "test");
    assert_eq!(array["tool_calls"], json!([]));
    assert_eq!(array["tool_results"], json!([]));
    assert_eq!(array["finish_reason"], "stop");
    assert_eq!(array["usage"], serde_json::to_value(usage).unwrap());
    assert_eq!(array["meta"], serde_json::to_value(&meta).unwrap());
    assert_eq!(array["reasoning"], "Thinking.");
    assert_eq!(array["replay_blocks"], json!([{"type": "thinking", "signature": "sig-1"}]));
    assert_eq!(array["provider_tool_calls"], json!([serde_json::to_value(&call).unwrap()]));
}

#[test]
fn step_json_serialize_returns_to_array() {
    let step = Step { finish_reason: FinishReason::Unknown, ..Default::default() };

    let json: serde_json::Value = serde_json::from_str(&serde_json::to_string(&step).unwrap()).unwrap();

    assert_eq!(json, serde_json::to_value(&step).unwrap());
}

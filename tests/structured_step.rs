//! Ported from tests/Unit/Responses/Data/StructuredStepTest.php.
//!
//! PHP's `StructuredStep` extends `Step`; the Rust one holds its step and dereferences to it.
//! `toArray()` and `jsonSerialize()` are both serde serialization.

use laravel_ai_rs::responses::data::{FinishReason, Meta, Step, StructuredStep, TextUsage};
use serde_json::{Map, Value, json};

fn structured_step(text: &str, structured: Value, meta: Meta, reasoning: &str) -> StructuredStep {
    let step = Step {
        text: text.into(),
        finish_reason: FinishReason::Stop,
        usage: TextUsage::default(),
        meta,
        reasoning: reasoning.into(),
        ..Default::default()
    };
    StructuredStep::new(step, structured.as_object().cloned().unwrap_or_else(Map::new))
}

#[test]
fn structured_step_stores_structured_data() {
    let step = structured_step("test response", json!({"key": "value"}), Meta::new("openai", "gpt-4o"), "Structuring the answer.");

    assert_eq!(step.text, "test response");
    assert_eq!(step.reasoning, "Structuring the answer.");
    assert_eq!(Value::Object(step.structured.clone()), json!({"key": "value"}));
}

#[test]
fn structured_step_to_array_includes_structured_data() {
    let step = structured_step("text content", json!({"name": "test", "count": 5}), Meta::new("anthropic", "claude-3"), "");

    let array = serde_json::to_value(&step).unwrap();

    assert_eq!(array["text"], "text content");
    assert_eq!(array["structured"], json!({"name": "test", "count": 5}));
}

#[test]
fn structured_step_jsonserialize_includes_structured_data() {
    let step = structured_step("response text", json!({"result": true}), Meta::new("openai", "gpt-4o"), "");

    let json: Value = serde_json::from_str(&serde_json::to_string(&step).unwrap()).unwrap();

    assert_eq!(json["structured"], json!({"result": true}));
    assert_eq!(json["text"], "response text");
}

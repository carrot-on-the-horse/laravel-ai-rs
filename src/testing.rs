//! Helpers for faking (PHP's `generate_fake_data_for_json_schema_type`).

use serde_json::{Map, Value, json};

/// Fake data matching an object schema's serialized properties.
pub fn fake_data_for_object(properties: &Map<String, Value>) -> Value {
    Value::Object(properties.iter().map(|(k, v)| (k.clone(), fake_data(v))).collect())
}

pub fn fake_data(schema: &Value) -> Value {
    if let Some(Value::Array(values)) = schema.get("enum") {
        return values.first().cloned().unwrap_or(Value::Null);
    }
    let types: Vec<&str> = match schema.get("type") {
        Some(Value::String(t)) => vec![t.as_str()],
        Some(Value::Array(t)) => t.iter().filter_map(Value::as_str).filter(|t| *t != "null").collect(),
        _ => vec![],
    };
    match types.first().copied() {
        Some("object") => fake_data_for_object(schema.get("properties").and_then(Value::as_object).unwrap_or(&Map::new())),
        Some("array") => json!([fake_data(schema.get("items").unwrap_or(&json!({"type": "string"})))]),
        Some("integer") => json!(schema.get("minimum").and_then(Value::as_i64).unwrap_or(1)),
        Some("number") => json!(schema.get("minimum").and_then(Value::as_f64).unwrap_or(1.5)),
        Some("boolean") => json!(true),
        _ => json!("fake"),
    }
}

/// PHP's `Sleep` fake, scoped to the SDK's own waits (such as polling a Gemini import).
pub struct Sleep;

impl Sleep {
    /// Record waits instead of sleeping.
    pub fn fake() {
        crate::manager::AiManager::current().fake_sleep();
    }

    /// The waits recorded since faking.
    pub fn recorded() -> Vec<std::time::Duration> {
        crate::manager::AiManager::current().recorded_sleeps()
    }

    #[track_caller]
    pub fn assert_sequence(expected: &[std::time::Duration]) {
        assert_eq!(Self::recorded(), expected, "The recorded sleeps do not match the expected sequence.");
    }

    #[track_caller]
    pub fn assert_slept_times(times: usize) {
        assert_eq!(Self::recorded().len(), times, "Expected to sleep {times} times.");
    }

    #[track_caller]
    pub fn assert_never_slept() {
        Self::assert_slept_times(0);
    }
}

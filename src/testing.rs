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

//! Rust counterparts of the Pest expectations used across the PHP suite.
#![allow(dead_code)]

use serde_json::Value;

/// `expect($actual)->toMatchArray($expected)`: every key in `expected` is in `actual` with an equal value.
pub fn assert_subset(actual: &Value, expected: Value) {
    let (Some(actual_map), Value::Object(expected)) = (actual.as_object(), &expected) else {
        panic!("assert_subset needs objects, got {actual} and {expected}");
    };
    for (key, value) in expected {
        assert_eq!(actual_map.get(key), Some(value), "key [{key}] of {actual}");
    }
}

/// `expect($actual)->toHaveKeys([...])`.
pub fn assert_has_keys(actual: &Value, keys: Value) {
    for key in keys.as_array().expect("keys list") {
        let key = key.as_str().expect("string key");
        assert!(actual.get(key).is_some(), "missing key [{key}] in {actual}");
    }
}

/// `expect($actual)->toEqualCanonicalizing($expected)`: equal once both lists are sorted.
pub fn assert_canonical_eq(actual: &Value, expected: Value) {
    let sort = |v: &Value| {
        let mut items: Vec<String> = v.as_array().expect("list").iter().map(Value::to_string).collect();
        items.sort();
        items
    };
    assert_eq!(sort(actual), sort(&expected), "{actual} vs {expected}");
}

/// `expect($actual)->toContain($needle)` for lists and strings.
pub fn assert_contains(actual: &Value, needle: impl Into<Value>) {
    let needle = needle.into();
    let found = match (actual, &needle) {
        (Value::Array(items), _) => items.contains(&needle),
        (Value::String(haystack), Value::String(n)) => haystack.contains(n.as_str()),
        _ => false,
    };
    assert!(found, "{actual} does not contain {needle}");
}

/// `count()` on a decoded JSON list or map, for `->toHaveCount()` ports.
pub trait JsonLen {
    fn len(&self) -> usize;
}

impl JsonLen for Value {
    fn len(&self) -> usize {
        match self {
            Value::Array(items) => items.len(),
            Value::Object(map) => map.len(),
            _ => panic!("{self} has no length"),
        }
    }
}

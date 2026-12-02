//! PHP's `AnthropicSchemaSanitizer`: strips the JSON Schema keywords Anthropic's strict mode
//! rejects, folding what they said into the description so the model still sees it.

use serde_json::{Map, Value};

const NUMERIC_KEYWORDS: &[&str] = &["minimum", "exclusiveMinimum", "maximum", "exclusiveMaximum", "multipleOf"];
const STRING_KEYWORDS: &[&str] = &["minLength", "maxLength", "pattern"];
const ARRAY_KEYWORDS: &[&str] =
    &["maxItems", "uniqueItems", "contains", "minContains", "maxContains", "prefixItems", "unevaluatedItems"];
const OBJECT_KEYWORDS: &[&str] = &[
    "minProperties",
    "maxProperties",
    "patternProperties",
    "propertyNames",
    "dependentRequired",
    "dependentSchemas",
    "unevaluatedProperties",
];
const SCHEMA_KEYWORDS: &[&str] = &[
    "not",
    "if",
    "then",
    "else",
    "examples",
    "deprecated",
    "readOnly",
    "writeOnly",
    "contentEncoding",
    "contentMediaType",
    "contentSchema",
    "$schema",
    "$id",
    "$anchor",
    "$comment",
    "$dynamicRef",
    "$dynamicAnchor",
    "$vocabulary",
];
const SUPPORTED_FORMATS: &[&str] = &["date-time", "time", "date", "duration", "email", "hostname", "uri", "ipv4", "ipv6", "uuid"];

/// Sanitize a schema (an object; anything else is returned unchanged).
pub fn sanitize(schema: Value) -> Value {
    match schema {
        Value::Object(map) => Value::Object(node(map)),
        other => other,
    }
}

fn node(schema: Map<String, Value>) -> Map<String, Value> {
    let mut schema = expand_union_type(schema);
    let mut notes = Vec::new();

    if let Some(min) = schema.get("minItems").and_then(Value::as_f64).filter(|min| *min > 1.0) {
        notes.push(format!("Must contain at least {} items.", php_number(min)));
        schema.insert("minItems".into(), 1.into());
    }

    if let Some(format) = schema.get("format").filter(|f| !f.as_str().is_some_and(|f| SUPPORTED_FORMATS.contains(&f))) {
        notes.push(format!("Format: {}.", php_string(format)));
        schema.shift_remove("format");
    }

    if let Some(values) = schema.get("enum").filter(|e| !is_supported_enum(e)) {
        notes.push(format!("Must be one of: {}.", values));
        schema.shift_remove("enum");
    }

    if schema.contains_key("additionalProperties") {
        schema.insert("additionalProperties".into(), false.into());
    }

    if let Some(Value::Array(one_of)) = schema.get("oneOf").cloned() {
        let mut any_of = match schema.get("anyOf") {
            Some(Value::Array(any_of)) => any_of.clone(),
            _ => Vec::new(),
        };
        any_of.extend(one_of);
        schema.insert("anyOf".into(), Value::Array(any_of));
        schema.shift_remove("oneOf");
    }

    for keyword in NUMERIC_KEYWORDS.iter().chain(STRING_KEYWORDS).chain(ARRAY_KEYWORDS).chain(OBJECT_KEYWORDS).chain(SCHEMA_KEYWORDS) {
        let Some(value) = schema.shift_remove(*keyword) else { continue };
        if let Some(note) = note(keyword, &value) {
            notes.push(note);
        }
    }

    children(describe(schema, &notes))
}

fn children(mut schema: Map<String, Value>) -> Map<String, Value> {
    fn sanitize_child(child: Value) -> Value {
        match child {
            Value::Object(map) => Value::Object(node(map)),
            // PHP's `is_array()` covers lists too; a list child is sanitized as an (empty) object.
            Value::Array(list) if list.is_empty() => Value::Array(list),
            other => other,
        }
    }

    for keyword in ["properties", "$defs", "definitions", "anyOf", "allOf"] {
        match schema.get_mut(keyword) {
            Some(Value::Object(map)) => {
                for value in map.values_mut() {
                    *value = sanitize_child(value.take());
                }
            }
            Some(Value::Array(list)) => {
                for value in list.iter_mut() {
                    *value = sanitize_child(value.take());
                }
            }
            _ => {}
        }
    }

    match schema.get_mut("items") {
        Some(Value::Array(list)) => {
            for value in list.iter_mut() {
                *value = sanitize_child(value.take());
            }
        }
        Some(items @ Value::Object(_)) => *items = sanitize_child(items.take()),
        _ => {}
    }

    schema
}

fn expand_union_type(mut schema: Map<String, Value>) -> Map<String, Value> {
    let Some(Value::Array(types)) = schema.get("type").cloned() else {
        return schema;
    };
    let mut unique: Vec<Value> = Vec::new();
    for ty in types {
        if !unique.contains(&ty) {
            unique.push(ty);
        }
    }
    if unique.len() == 1 {
        schema.insert("type".into(), unique.remove(0));
        return schema;
    }

    let description = schema.shift_remove("description");
    schema.shift_remove("type");
    let branches: Vec<Value> = unique
        .into_iter()
        .map(|ty| {
            if ty == "null" {
                serde_json::json!({"type": "null"})
            } else {
                let mut branch = Map::new();
                branch.insert("type".into(), ty);
                branch.extend(schema.clone());
                Value::Object(branch)
            }
        })
        .collect();

    let mut expanded = Map::new();
    expanded.insert("anyOf".into(), Value::Array(branches));
    if let Some(description) = description.filter(|d| !d.is_null()) {
        expanded.insert("description".into(), description);
    }
    expanded
}

fn describe(mut schema: Map<String, Value>, notes: &[String]) -> Map<String, Value> {
    if notes.is_empty() {
        return schema;
    }
    let mut description = schema.get("description").map(php_string).unwrap_or_default().trim().to_string();
    if !description.is_empty() && !description.ends_with(['.', '!', '?', ':', ';']) {
        description.push('.');
    }
    schema.insert("description".into(), format!("{description} {}", notes.join(" ")).trim().to_string().into());
    schema
}

fn note(keyword: &str, value: &Value) -> Option<String> {
    if NUMERIC_KEYWORDS.contains(&keyword) && !is_numeric(value) {
        return None;
    }
    let v = php_string(value);
    Some(match keyword {
        "minimum" => format!("Must be at least {v}."),
        "exclusiveMinimum" => format!("Must be greater than {v}."),
        "maximum" => format!("Must be at most {v}."),
        "exclusiveMaximum" => format!("Must be less than {v}."),
        "multipleOf" => format!("Must be a multiple of {v}."),
        "minLength" => format!("Must be at least {}.", characters(value)),
        "maxLength" => format!("Must be at most {}.", characters(value)),
        "pattern" => format!("Must match the pattern {v}."),
        "maxItems" => format!("Must contain at most {v} items."),
        "minContains" => format!("Must contain at least {v} matching items."),
        "maxContains" => format!("Must contain at most {v} matching items."),
        "uniqueItems" if *value == Value::Bool(true) => "All items must be unique.".into(),
        "minProperties" => format!("Must have at least {v} properties."),
        "maxProperties" => format!("Must have at most {v} properties."),
        _ => return None,
    })
}

fn characters(value: &Value) -> String {
    let count = value.as_f64().map(|n| n as i64).or_else(|| value.as_str().and_then(|s| s.trim().parse().ok())).unwrap_or(0);
    format!("{} {}", php_string(value), if count == 1 || count == -1 { "character" } else { "characters" })
}

fn is_numeric(value: &Value) -> bool {
    match value {
        Value::Number(_) => true,
        Value::String(s) => s.trim().parse::<f64>().is_ok(),
        _ => false,
    }
}

fn is_supported_enum(value: &Value) -> bool {
    match value {
        Value::Array(members) => members.iter().all(|m| !matches!(m, Value::Array(_) | Value::Object(_))),
        Value::Object(members) => members.values().all(|m| !matches!(m, Value::Array(_) | Value::Object(_))),
        _ => false,
    }
}

/// PHP's string interpolation of a scalar.
fn php_string(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Bool(true) => "1".into(),
        Value::Bool(false) | Value::Null => String::new(),
        Value::Number(n) => match n.as_i64() {
            Some(i) => i.to_string(),
            None => php_number(n.as_f64().unwrap_or_default()),
        },
        other => other.to_string(),
    }
}

fn php_number(n: f64) -> String {
    if n.fract() == 0.0 && n.abs() < 1e15 { format!("{}", n as i64) } else { n.to_string() }
}

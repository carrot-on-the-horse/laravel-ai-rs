use serde_json::{Map, Value, json};

use super::{Kind, Type};

/// Key order follows PHP's `get_object_vars` on the concrete type: the shared
/// properties first, then the type's own, then `type` and `required`.
pub(super) fn serialize(t: &Type) -> Map<String, Value> {
    let mut out = Map::new();
    if let Some(v) = &t.title {
        out.insert("title".into(), v.clone().into());
    }
    if let Some(v) = &t.description {
        out.insert("description".into(), v.clone().into());
    }
    if let Some(v) = &t.default {
        out.insert("default".into(), v.clone());
    }
    if let Some(v) = &t.enum_values {
        out.insert("enum".into(), Value::Array(v.clone()));
    }

    let own: &[&str] = match &t.kind {
        Kind::String => &["minLength", "maxLength", "pattern", "format"],
        Kind::Integer | Kind::Number => &["minimum", "maximum", "multipleOf"],
        Kind::Array { .. } => &["minItems", "maxItems", "items", "uniqueItems"],
        _ => &[],
    };
    for key in own {
        if *key == "items" {
            if let Kind::Array { items: Some(items) } = &t.kind {
                out.insert("items".into(), Value::Object(serialize(items)));
            }
        } else if let Some(v) = t.constraints.get(*key) {
            out.insert((*key).into(), v.clone());
        }
    }

    let name: Value = match &t.kind {
        Kind::AnyOf(schemas) => {
            let mut branches: Vec<Value> =
                schemas.iter().map(|s| Value::Object(serialize(s))).collect();
            if t.nullable {
                branches.push(json!({ "type": "null" }));
            }
            out.insert("anyOf".into(), Value::Array(branches));
            return out;
        }
        Kind::Object { properties, additional_properties } => {
            if let Some(v) = additional_properties {
                out.insert("additionalProperties".into(), Value::Bool(*v));
            }
            if !properties.is_empty() {
                out.insert(
                    "properties".into(),
                    Value::Object(
                        properties
                            .iter()
                            .map(|(k, p)| (k.clone(), Value::Object(serialize(p))))
                            .collect(),
                    ),
                );
            }
            "object".into()
        }
        Kind::String => "string".into(),
        Kind::Integer => "integer".into(),
        Kind::Number => "number".into(),
        Kind::Boolean => "boolean".into(),
        Kind::Array { .. } => "array".into(),
        Kind::Union(types) => Value::Array(types.iter().map(|s| Value::from(s.as_str())).collect()),
    };

    let name = if t.nullable {
        match name {
            Value::Array(mut types) => {
                types.push("null".into());
                Value::Array(types)
            }
            single => json!([single, "null"]),
        }
    } else {
        name
    };
    out.insert("type".into(), name);

    if let Kind::Object { properties, .. } = &t.kind {
        let required: Vec<Value> = properties
            .iter()
            .filter(|(_, p)| p.required)
            .map(|(k, _)| Value::from(k.as_str()))
            .collect();
        if !required.is_empty() {
            out.insert("required".into(), Value::Array(required));
        }
    }
    out
}

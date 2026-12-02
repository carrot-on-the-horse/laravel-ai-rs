//! PHP's `Laravel\Ai\Schema` and `Laravel\Ai\ObjectSchema`: a named schema sent
//! to providers for structured output.

use serde_json::Value;

use crate::json_schema::{JsonSchema, Type};

#[derive(Debug, Clone, PartialEq)]
pub struct Schema {
    pub schema: Type,
    pub name: String,
    pub strict: bool,
    object: bool,
}

impl Schema {
    pub fn new(schema: Type) -> Self {
        Self { schema, name: "schema_definition".into(), strict: false, object: false }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn with_name(&self, name: impl Into<String>) -> Self {
        Self { name: name.into(), ..self.clone() }
    }

    pub fn strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    pub fn to_schema(&self) -> Value {
        let value = self.schema.to_value();
        if self.object { disable_additional_properties(value) } else { value }
    }
}

/// An object schema whose every nested object rejects additional properties.
pub struct ObjectSchema;

impl ObjectSchema {
    #[allow(clippy::new_ret_no_self)]
    pub fn new<K: Into<String>>(properties: impl IntoIterator<Item = (K, Type)>) -> Schema {
        Schema { object: true, ..Schema::new(JsonSchema::object(properties).without_additional_properties()) }
    }
}

fn disable_additional_properties(mut schema: Value) -> Value {
    let Some(map) = schema.as_object_mut() else { return schema };
    let is_object = match map.get("type") {
        Some(Value::String(t)) => t == "object",
        Some(Value::Array(types)) => types.iter().any(|t| t == "object"),
        _ => false,
    };
    if is_object {
        map.insert("additionalProperties".into(), Value::Bool(false));
        if let Some(Value::Object(properties)) = map.get_mut("properties") {
            for property in properties.values_mut() {
                if property.is_object() {
                    *property = disable_additional_properties(property.take());
                }
            }
        }
    }
    if let Some(items) = map.get_mut("items").filter(|i| i.is_object()) {
        *items = disable_additional_properties(items.take());
    }
    if let Some(Value::Array(branches)) = map.get_mut("anyOf") {
        for branch in branches.iter_mut().filter(|b| b.is_object()) {
            *branch = disable_additional_properties(branch.take());
        }
    }
    schema
}

//! A port of `illuminate/json-schema` (13.x): a fluent JSON Schema builder whose
//! output matches the PHP serializer key for key, plus the deserializer used to
//! turn provider-supplied schemas back into types.

mod deserializer;
mod serializer;

use serde_json::{Map, Value};

pub use deserializer::MAX_NODES;
pub(crate) use deserializer::infer_enum_type;

#[derive(Debug, thiserror::Error, Clone, PartialEq)]
#[error("{0}")]
pub struct SchemaError(pub String);

impl SchemaError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}

/// The types a multi-type union may contain.
pub const UNION_TYPES: [&str; 6] = ["string", "integer", "number", "boolean", "object", "array"];

#[derive(Debug, Clone, PartialEq)]
pub enum Kind {
    String,
    Integer,
    Number,
    Boolean,
    Array { items: Option<Box<Type>> },
    Object { properties: Vec<(String, Type)>, additional_properties: Option<bool> },
    Union(Vec<String>),
    AnyOf(Vec<Type>),
}

/// A JSON Schema type, built with [`JsonSchema`] and serialized with [`Type::to_value`].
#[derive(Debug, Clone, PartialEq)]
pub struct Type {
    kind: Kind,
    required: bool,
    nullable: bool,
    title: Option<String>,
    description: Option<String>,
    default: Option<Value>,
    enum_values: Option<Vec<Value>>,
    constraints: Map<String, Value>,
}

/// Entry point mirroring PHP's `JsonSchema::string()`, `JsonSchema::object([...])`, etc.
pub struct JsonSchema;

impl JsonSchema {
    pub fn string() -> Type {
        Type::new(Kind::String)
    }

    pub fn integer() -> Type {
        Type::new(Kind::Integer)
    }

    pub fn number() -> Type {
        Type::new(Kind::Number)
    }

    pub fn boolean() -> Type {
        Type::new(Kind::Boolean)
    }

    pub fn array() -> Type {
        Type::new(Kind::Array { items: None })
    }

    pub fn object<K: Into<String>>(properties: impl IntoIterator<Item = (K, Type)>) -> Type {
        Type::new(Kind::Object {
            properties: properties.into_iter().map(|(k, v)| (k.into(), v)).collect(),
            additional_properties: None,
        })
    }

    /// A multi-type union such as `["string", "integer", "null"]`.
    pub fn union<S: AsRef<str>>(types: impl IntoIterator<Item = S>) -> Result<Type, SchemaError> {
        let mut nullable = false;
        let mut names: Vec<String> = Vec::new();
        for name in types {
            let name = name.as_ref();
            if name == "null" {
                nullable = true;
                continue;
            }
            if !UNION_TYPES.contains(&name) {
                return Err(SchemaError::new(format!(
                    "Unsupported JSON Schema type [{name}] in a multi-type union."
                )));
            }
            if !names.iter().any(|n| n == name) {
                names.push(name.to_string());
            }
        }
        Ok(Type::new(Kind::Union(names)).nullable_if(nullable))
    }

    pub fn any_of(schemas: impl IntoIterator<Item = Type>) -> Type {
        Type::new(Kind::AnyOf(schemas.into_iter().collect()))
    }

    /// Deserialize a raw JSON Schema into a [`Type`] (PHP's `JsonSchema::fromArray`).
    pub fn from_value(schema: &Value) -> Result<Type, SchemaError> {
        deserializer::deserialize(schema)
    }
}

impl Type {
    fn new(kind: Kind) -> Self {
        Self {
            kind,
            required: false,
            nullable: false,
            title: None,
            description: None,
            default: None,
            enum_values: None,
            constraints: Map::new(),
        }
    }

    pub fn kind(&self) -> &Kind {
        &self.kind
    }

    pub fn is_required(&self) -> bool {
        self.required
    }

    pub fn is_nullable(&self) -> bool {
        self.nullable
    }

    pub fn get_description(&self) -> Option<&str> {
        self.description.as_deref()
    }

    pub fn required(self) -> Self {
        self.required_if(true)
    }

    pub fn required_if(mut self, required: bool) -> Self {
        self.required = required;
        self
    }

    pub fn nullable(self) -> Self {
        self.nullable_if(true)
    }

    pub fn nullable_if(mut self, nullable: bool) -> Self {
        self.nullable = nullable;
        self
    }

    pub fn title(mut self, value: impl Into<String>) -> Self {
        self.title = Some(value.into());
        self
    }

    pub fn description(mut self, value: impl Into<String>) -> Self {
        self.description = Some(value.into());
        self
    }

    pub fn enum_values<V: Into<Value>>(mut self, values: impl IntoIterator<Item = V>) -> Self {
        self.enum_values = Some(values.into_iter().map(Into::into).collect());
        self
    }

    pub fn default(mut self, value: impl Into<Value>) -> Self {
        self.default = Some(value.into());
        self
    }

    /// `minLength` for strings, `minItems` for arrays, `minimum` for numbers.
    pub fn min(self, value: impl Into<Value>) -> Self {
        let key = match self.kind {
            Kind::String => "minLength",
            Kind::Array { .. } => "minItems",
            _ => "minimum",
        };
        self.constraint(key, value)
    }

    /// `maxLength` for strings, `maxItems` for arrays, `maximum` for numbers.
    pub fn max(self, value: impl Into<Value>) -> Self {
        let key = match self.kind {
            Kind::String => "maxLength",
            Kind::Array { .. } => "maxItems",
            _ => "maximum",
        };
        self.constraint(key, value)
    }

    pub fn multiple_of(self, value: impl Into<Value>) -> Self {
        self.constraint("multipleOf", value)
    }

    pub fn pattern(self, value: impl Into<String>) -> Self {
        self.constraint("pattern", value.into())
    }

    pub fn format(self, value: impl Into<String>) -> Self {
        self.constraint("format", value.into())
    }

    pub fn unique(mut self) -> Self {
        self.constraints.insert("uniqueItems".into(), Value::Bool(true));
        self
    }

    pub fn items(mut self, item: Type) -> Self {
        if let Kind::Array { items } = &mut self.kind {
            *items = Some(Box::new(item));
        }
        self
    }

    pub fn without_additional_properties(mut self) -> Self {
        if let Kind::Object { additional_properties, .. } = &mut self.kind {
            *additional_properties = Some(false);
        }
        self
    }

    fn constraint(mut self, key: &str, value: impl Into<Value>) -> Self {
        self.constraints.insert(key.into(), value.into());
        self
    }

    /// Serialize to a JSON Schema value (PHP's `toArray()`).
    pub fn to_value(&self) -> Value {
        Value::Object(serializer::serialize(self))
    }
}

impl std::fmt::Display for Type {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&serde_json::to_string_pretty(&self.to_value()).unwrap_or_default())
    }
}

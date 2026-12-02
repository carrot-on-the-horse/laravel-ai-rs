use serde_json::{Map, Value};

use super::{JsonSchema, SchemaError, Type};

pub const MAX_NODES: usize = 20_000;
const MAX_REF_DEPTH: usize = 64;

const UNION_KEYWORDS: [&str; 14] = [
    "minLength", "maxLength", "pattern", "format", "minimum", "maximum", "multipleOf", "items",
    "minItems", "maxItems", "uniqueItems", "properties", "required", "additionalProperties",
];

type Schema = Map<String, Value>;

pub(super) fn deserialize(schema: &Value) -> Result<Type, SchemaError> {
    let root = as_schema(schema)
        .ok_or_else(|| SchemaError::new("Unable to determine the JSON Schema type for the given schema."))?;
    Deserializer { root: root.clone(), nodes: 0 }.build(root.clone(), Vec::new())
}

/// PHP treats `[]` as an empty array whether it was a list or a map.
fn as_schema(value: &Value) -> Option<Schema> {
    match value {
        Value::Object(map) => Some(map.clone()),
        Value::Array(list) if list.is_empty() => Some(Map::new()),
        _ => None,
    }
}

/// PHP's `isset()`: present and not null.
fn isset(schema: &Schema, key: &str) -> bool {
    schema.get(key).is_some_and(|v| !v.is_null())
}

fn err<T>(message: impl Into<String>) -> Result<T, SchemaError> {
    Err(SchemaError::new(message))
}

struct Deserializer {
    root: Schema,
    nodes: usize,
}

impl Deserializer {
    fn build(&mut self, schema: Schema, refs: Vec<String>) -> Result<Type, SchemaError> {
        self.nodes += 1;
        if self.nodes > MAX_NODES {
            return err(format!(
                "The JSON Schema is too large to deserialize; it expands beyond [{MAX_NODES}] fragments."
            ));
        }

        let (schema, refs) = self.resolve_ref(schema, refs)?;

        if let Some(t) = self.build_any_of(&schema, &refs)? {
            return apply_common(t, &schema);
        }

        let (schema, nullable_from_union, refs) = self.normalize_unions(schema, refs)?;
        let (name, nullable_from_type) = resolve_type(&schema)?;

        let t = match name {
            TypeName::Many(names) => {
                let unsupported: Vec<&str> =
                    UNION_KEYWORDS.iter().copied().filter(|k| schema.contains_key(*k)).collect();
                if !unsupported.is_empty() {
                    return err(format!(
                        "Type-specific keywords [{}] are not supported on a multi-type JSON Schema union.",
                        unsupported.join(", ")
                    ));
                }
                JsonSchema::union(names)?
            }
            TypeName::One(name) => match name.as_str() {
                "object" => self.build_object(&schema, &refs)?,
                "array" => self.build_array(&schema, &refs)?,
                "string" => build_string(&schema),
                "integer" => numeric_bounds(JsonSchema::integer(), &schema, true)?,
                "number" => numeric_bounds(JsonSchema::number(), &schema, false)?,
                "boolean" => JsonSchema::boolean(),
                other => return err(format!("Unsupported JSON Schema type [{other}].")),
            },
        };

        let t = apply_common(t, &schema)?;
        Ok(if nullable_from_union || nullable_from_type { t.nullable() } else { t })
    }

    fn build_any_of(&mut self, schema: &Schema, refs: &[String]) -> Result<Option<Type>, SchemaError> {
        let Some(Value::Array(branches_raw)) = schema.get("anyOf") else {
            return Ok(None);
        };
        let mut nullable = false;
        let mut branches = Vec::new();
        for branch in branches_raw {
            let Some(branch) = as_schema(branch) else {
                return err("Unable to represent the schema for an anyOf branch; boolean schemas are not supported.");
            };
            let (branch, branch_refs) = self.resolve_ref(branch, refs.to_vec())?;
            if is_null_branch(&branch) {
                nullable = true;
            } else {
                branches.push((branch, branch_refs));
            }
        }
        if nullable && branches.len() == 1 {
            return Ok(None);
        }
        let mut types = Vec::new();
        for (branch, branch_refs) in branches {
            types.push(self.build(branch, branch_refs)?);
        }
        Ok(Some(JsonSchema::any_of(types).nullable_if(nullable)))
    }

    fn build_object(&mut self, schema: &Schema, refs: &[String]) -> Result<Type, SchemaError> {
        let mut properties = Vec::new();
        if let Some(props) = schema.get("properties").and_then(as_schema) {
            let required: Vec<String> = match schema.get("required") {
                Some(Value::Array(list)) => list.iter().map(php_string).collect(),
                _ => Vec::new(),
            };
            for (key, definition) in props {
                let Some(definition) = as_schema(&definition) else {
                    return err(format!(
                        "Unable to represent the schema for property [{key}]; boolean schemas are not supported."
                    ));
                };
                let property = self.build(definition, refs.to_vec())?;
                let property = if required.contains(&key) { property.required() } else { property };
                properties.push((key, property));
            }
        }
        let t = JsonSchema::object(properties);
        Ok(if schema.get("additionalProperties") == Some(&Value::Bool(false)) {
            t.without_additional_properties()
        } else {
            t
        })
    }

    fn build_array(&mut self, schema: &Schema, refs: &[String]) -> Result<Type, SchemaError> {
        let mut t = JsonSchema::array();
        if let Some(items) = schema.get("items").filter(|v| !v.is_null() && !is_empty_array(v)) {
            let Value::Object(items) = items else {
                return err("Tuple and boolean JSON Schema \"items\" are not supported.");
            };
            t = t.items(self.build(items.clone(), refs.to_vec())?);
        }
        if isset(schema, "minItems") {
            t = t.min(php_int(&schema["minItems"]));
        }
        if isset(schema, "maxItems") {
            t = t.max(php_int(&schema["maxItems"]));
        }
        if isset(schema, "uniqueItems") && php_bool(&schema["uniqueItems"]) {
            t = t.unique();
        }
        Ok(t)
    }

    fn normalize_unions(
        &mut self,
        schema: Schema,
        refs: Vec<String>,
    ) -> Result<(Schema, bool, Vec<String>), SchemaError> {
        for key in ["anyOf", "oneOf"] {
            let Some(Value::Array(raw)) = schema.get(key) else { continue };
            let mut nullable = false;
            let mut branches = Vec::new();
            for branch in raw {
                let Some(branch) = as_schema(branch) else { continue };
                let (branch, branch_refs) = self.resolve_ref(branch, refs.clone())?;
                if is_null_branch(&branch) {
                    nullable = true;
                } else {
                    branches.push((branch, branch_refs));
                }
            }
            if !nullable || branches.len() != 1 {
                return err(format!(
                    "Only a nullable \"{key}\" (a single schema plus a \"null\" branch) is supported."
                ));
            }
            let (branch, branch_refs) = branches.remove(0);
            let mut siblings = schema.clone();
            siblings.shift_remove(key);
            for (sibling_key, value) in &siblings {
                if branch.get(sibling_key).is_some_and(|v| v != value) {
                    return err(format!(
                        "Conflicting [{sibling_key}] between a \"{key}\" branch and its sibling keys."
                    ));
                }
            }
            for (k, v) in branch {
                siblings.insert(k, v);
            }
            return Ok((siblings, true, branch_refs));
        }
        Ok((schema, false, refs))
    }

    fn resolve_ref(&mut self, mut schema: Schema, mut refs: Vec<String>) -> Result<(Schema, Vec<String>), SchemaError> {
        loop {
            let Some(Value::String(reference)) = schema.get("$ref").cloned() else {
                return Ok((schema, refs));
            };
            if refs.contains(&reference) {
                return err(format!("Circular JSON Schema $ref [{reference}] detected."));
            }
            if refs.len() >= MAX_REF_DEPTH {
                return err(format!("The JSON Schema nests \"$ref\" beyond [{MAX_REF_DEPTH}] levels."));
            }
            let mut resolved = self.lookup_ref(&reference)?;
            refs.push(reference);
            schema.shift_remove("$ref");
            for (k, v) in schema {
                resolved.insert(k, v);
            }
            schema = resolved;
        }
    }

    fn lookup_ref(&self, reference: &str) -> Result<Schema, SchemaError> {
        if reference == "#" {
            return Ok(self.root.clone());
        }
        let Some(path) = reference.strip_prefix("#/") else {
            return err(format!("Unable to resolve non-local JSON Schema $ref [{reference}]."));
        };
        let mut target = Value::Object(self.root.clone());
        for segment in path.split('/') {
            let segment = percent_decode(segment).replace("~1", "/").replace("~0", "~");
            target = match &target {
                Value::Object(map) if map.contains_key(&segment) => map[&segment].clone(),
                Value::Array(list) => match segment.parse::<usize>().ok().and_then(|i| list.get(i)) {
                    Some(v) => v.clone(),
                    None => return err(format!("Unable to resolve JSON Schema $ref [{reference}].")),
                },
                _ => return err(format!("Unable to resolve JSON Schema $ref [{reference}].")),
            };
        }
        match target {
            Value::Object(map) => Ok(map),
            Value::Array(list) if list.is_empty() => Ok(Map::new()),
            _ => err(format!("The JSON Schema $ref [{reference}] does not point to a schema.")),
        }
    }
}

enum TypeName {
    One(String),
    Many(Vec<String>),
}

fn resolve_type(schema: &Schema) -> Result<(TypeName, bool), SchemaError> {
    let mut nullable = false;
    let mut name: Option<String> = None;
    match schema.get("type") {
        Some(Value::Array(types)) => {
            nullable = types.iter().any(|t| t == "null");
            let mut names: Vec<String> = Vec::new();
            for t in types.iter().filter(|t| *t != "null") {
                let t = php_string(t);
                if !names.contains(&t) {
                    names.push(t);
                }
            }
            if names.len() > 1 {
                return Ok((TypeName::Many(names), nullable));
            }
            name = names.into_iter().next();
        }
        Some(Value::String(t)) => name = Some(t.clone()),
        _ => {}
    }
    let name = name.or_else(|| infer_type(schema));
    match name {
        Some(name) => Ok((TypeName::One(name), nullable)),
        None => err("Unable to determine the JSON Schema type for the given schema."),
    }
}

fn infer_type(schema: &Schema) -> Option<String> {
    let any = |keys: &[&str]| keys.iter().any(|k| isset(schema, k));
    if any(&["properties", "additionalProperties", "required"]) {
        return Some("object".into());
    }
    if any(&["items", "minItems", "maxItems", "uniqueItems"]) {
        return Some("array".into());
    }
    if let Some(Value::Array(values)) = schema.get("enum") {
        return infer_enum_type(values);
    }
    if any(&["minLength", "maxLength", "pattern", "format"]) {
        return Some("string".into());
    }
    if any(&["minimum", "maximum", "multipleOf"]) {
        return Some("number".into());
    }
    None
}

pub(crate) fn infer_enum_type(values: &[Value]) -> Option<String> {
    let mut resolved: Option<&str> = None;
    for value in values {
        let current = match value {
            Value::Bool(_) => "boolean",
            Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
            Value::Number(_) => "number",
            Value::String(_) => "string",
            _ => return None,
        };
        match resolved {
            None => resolved = Some(current),
            Some(r) if r == current => {}
            Some(r) if matches!(r, "integer" | "number") && matches!(current, "integer" | "number") => {
                resolved = Some("number")
            }
            _ => return None,
        }
    }
    resolved.map(str::to_string)
}

fn build_string(schema: &Schema) -> Type {
    let mut t = JsonSchema::string();
    if isset(schema, "minLength") {
        t = t.min(php_int(&schema["minLength"]));
    }
    if isset(schema, "maxLength") {
        t = t.max(php_int(&schema["maxLength"]));
    }
    if isset(schema, "pattern") {
        t = t.pattern(php_string(&schema["pattern"]));
    }
    if isset(schema, "format") {
        t = t.format(php_string(&schema["format"]));
    }
    t
}

fn numeric_bounds(mut t: Type, schema: &Schema, integer: bool) -> Result<Type, SchemaError> {
    for keyword in ["minimum", "maximum", "multipleOf"] {
        if !isset(schema, keyword) {
            continue;
        }
        let Some(value) = to_number(&schema[keyword]) else {
            return err(format!("The JSON Schema [{keyword}] constraint must be a number."));
        };
        let value = if integer {
            match value.as_f64() {
                Some(f) if value.is_f64() && f.floor() != f => {
                    return err(format!(
                        "The JSON Schema integer constraint [{}] must be an integer.",
                        php_float(f)
                    ));
                }
                Some(f) if value.is_f64() => Value::from(f as i64),
                _ => value,
            }
        } else {
            value
        };
        t = t.constraint(keyword, value);
    }
    Ok(t)
}

fn apply_common(mut t: Type, schema: &Schema) -> Result<Type, SchemaError> {
    if isset(schema, "title") {
        t = t.title(php_string(&schema["title"]));
    }
    if isset(schema, "description") {
        t = t.description(php_string(&schema["description"]));
    }
    if let Some(Value::Array(values)) = schema.get("enum") {
        t = t.enum_values(values.clone());
    }
    if let Some(default) = schema.get("default") {
        if default.is_null() {
            return err("A null JSON Schema [default] is not supported.");
        }
        t.default = Some(default.clone());
    }
    Ok(t)
}

fn is_null_branch(branch: &Schema) -> bool {
    match branch.get("type") {
        Some(Value::String(t)) => t == "null",
        Some(Value::Array(t)) => t.len() == 1 && t[0] == "null",
        _ => false,
    }
}

fn is_empty_array(v: &Value) -> bool {
    matches!(v, Value::Array(a) if a.is_empty()) || matches!(v, Value::Object(o) if o.is_empty())
}

fn to_number(value: &Value) -> Option<Value> {
    match value {
        Value::Number(_) => Some(value.clone()),
        Value::String(s) => {
            let s = s.trim();
            s.parse::<i64>().map(Value::from).ok().or_else(|| s.parse::<f64>().ok().map(Value::from))
        }
        _ => None,
    }
}

pub(crate) fn php_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Bool(true) => "1".into(),
        Value::Bool(false) | Value::Null => String::new(),
        Value::Number(n) => n.as_f64().filter(|_| n.is_f64()).map(php_float).unwrap_or_else(|| n.to_string()),
        other => other.to_string(),
    }
}

fn php_float(f: f64) -> String {
    if f.fract() == 0.0 && f.abs() < 1e15 { format!("{}", f as i64) } else { format!("{f}") }
}

fn php_int(v: &Value) -> i64 {
    match v {
        Value::Number(n) => n.as_i64().unwrap_or_else(|| n.as_f64().unwrap_or(0.0) as i64),
        Value::Bool(b) => *b as i64,
        Value::String(s) => s.trim().parse::<f64>().map(|f| f as i64).unwrap_or(0),
        _ => 0,
    }
}

fn php_bool(v: &Value) -> bool {
    match v {
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64() != Some(0.0),
        Value::String(s) => !(s.is_empty() || s == "0"),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
        Value::Null => false,
    }
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(b) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(b);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

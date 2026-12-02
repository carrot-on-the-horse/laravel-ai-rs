//! Port of `Laravel\Ai\Schema\SchemaNormalizer`: rewrites arbitrary JSON Schema
//! (MCP tool schemas, hand-written schemas) into the subset the JSON schema
//! deserializer accepts.

use serde_json::{Map, Value, json};

use crate::json_schema::SchemaError;

const TYPE_KEYWORDS: [&str; 14] = [
    "minLength", "maxLength", "pattern", "format", "minimum", "maximum", "multipleOf", "items",
    "minItems", "maxItems", "uniqueItems", "properties", "required", "additionalProperties",
];

const UNSUPPORTED: [&str; 24] = [
    "$schema", "$id", "$anchor", "$comment", "not", "if", "then", "else", "patternProperties",
    "dependentSchemas", "dependentRequired", "unevaluatedProperties", "contains", "minContains",
    "maxContains", "prefixItems", "examples", "deprecated", "readOnly", "writeOnly",
    "minProperties", "maxProperties", "exclusiveMinimum", "exclusiveMaximum",
];

const SCALAR_TYPES: [&str; 4] = ["string", "integer", "number", "boolean"];
const TYPES: [&str; 7] = ["string", "integer", "number", "boolean", "object", "array", "null"];
const MAX_NODES: usize = 10_000;

type Schema = Map<String, Value>;
type Seen = Vec<String>;

pub struct SchemaNormalizer {
    nodes: usize,
}

impl SchemaNormalizer {
    pub fn normalize(schema: &Value) -> Result<Value, SchemaError> {
        let root = as_map(schema).unwrap_or_default();
        let mut normalizer = SchemaNormalizer { nodes: 0 };
        normalizer.node(root.clone(), &root, Vec::new()).map(Value::Object)
    }

    fn node(&mut self, schema: Schema, root: &Schema, seen: Seen) -> Result<Schema, SchemaError> {
        self.nodes += 1;
        if self.nodes > MAX_NODES {
            return Err(SchemaError::new(format!("Schema expands to more than {MAX_NODES} nodes.")));
        }
        let (schema, seen) = inline_refs(schema, root, seen);
        let schema = merge_all_of(schema, root, &seen);
        let schema = self.preserve_any_of(schema, root, &seen)?;
        let schema = self.collapse_unions(schema, root, &seen)?;
        let schema = collapse_multi_type(schema);
        let schema = normalize_keywords(schema);
        let schema = self.normalize_children(schema, root, &seen)?;
        Ok(ensure_type(schema))
    }

    /// `oneOf` is always collapsed; `anyOf` is preserved because the deserializer supports it.
    fn collapse_unions(&mut self, mut schema: Schema, root: &Schema, seen: &Seen) -> Result<Schema, SchemaError> {
        if let Some(Value::Array(branches)) = schema.get("oneOf").cloned() {
            schema.shift_remove("oneOf");
            schema = self.merge_union(schema, branches, root, seen)?;
        }
        Ok(schema)
    }

    fn preserve_any_of(&mut self, mut schema: Schema, root: &Schema, seen: &Seen) -> Result<Schema, SchemaError> {
        let Some(Value::Array(any_of)) = schema.get("anyOf").cloned() else {
            return Ok(schema);
        };
        const CARRY: [&str; 5] = ["anyOf", "title", "description", "enum", "default"];
        let base: Schema = schema.iter().filter(|(k, _)| !CARRY.contains(&k.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect();
        let mut branches = Vec::new();
        let mut resolved = false;
        for branch in &any_of {
            let Some(branch) = as_map(branch) else { continue };
            if branch.is_empty() {
                continue;
            }
            let (branch, branch_seen) = inline_refs(branch, root, seen.clone());
            if branch.is_empty() {
                continue;
            }
            if is_null_branch(&branch) {
                branches.push(json!({ "type": "null" }));
                continue;
            }
            let merged = if base.is_empty() { branch } else { merge_schema(base.clone(), branch) };
            branches.push(Value::Object(self.node(merged, root, branch_seen)?));
            resolved = true;
        }
        if !resolved {
            schema.shift_remove("anyOf");
            return Ok(schema);
        }
        schema.retain(|k, _| CARRY.contains(&k.as_str()));
        schema.shift_remove("anyOf");
        schema.insert("anyOf".into(), Value::Array(branches));
        Ok(schema)
    }

    fn merge_union(&mut self, mut schema: Schema, branches: Vec<Value>, root: &Schema, seen: &Seen) -> Result<Schema, SchemaError> {
        let mut nullable = false;
        let mut resolved: Vec<Schema> = Vec::new();
        for branch in &branches {
            let Some(branch) = as_map(branch) else { continue };
            let (branch, branch_seen) = inline_refs(branch, root, seen.clone());
            if branch.is_empty() {
                continue;
            }
            if is_null_branch(&branch) {
                nullable = true;
            } else {
                resolved.push(self.node(branch, root, branch_seen)?);
            }
        }

        if let Some(mut types) = scalar_union_types(&resolved) {
            if nullable {
                types.push("null".into());
            }
            schema.insert("type".into(), Value::Array(unique(types)));
            return Ok(schema);
        }

        if !resolved.is_empty() {
            schema = match merge_object_variants(&schema, &resolved) {
                Some(merged) => merged,
                None => {
                    let first = resolved.iter().find(|b| is_object_branch(b)).unwrap_or(&resolved[0]).clone();
                    merge_schema(schema, first)
                }
            };
        }
        if !nullable {
            return Ok(schema);
        }
        let current = schema.get("type").cloned().unwrap_or_else(|| Value::from(base_type(&schema)));
        let mut types = type_list(&current);
        types.push("null".into());
        schema.insert("type".into(), Value::Array(unique(types)));
        Ok(schema)
    }

    fn normalize_children(&mut self, mut schema: Schema, root: &Schema, seen: &Seen) -> Result<Schema, SchemaError> {
        if let Some(props) = schema.get("properties").and_then(as_map) {
            let mut properties = Map::new();
            for (key, definition) in props {
                if let Some(definition) = as_map(&definition) {
                    properties.insert(key, Value::Object(self.node(definition, root, seen.clone())?));
                }
            }
            if let Some(Value::Array(required)) = schema.get("required") {
                let kept: Vec<Value> = required
                    .iter()
                    .filter(|name| name.as_str().is_some_and(|n| properties.contains_key(n)))
                    .cloned()
                    .collect();
                schema.insert("required".into(), Value::Array(kept));
            }
            schema.insert("properties".into(), Value::Object(properties));
        }
        if let Some(items) = schema.get("items").cloned().filter(|v| !v.is_null()) {
            match items {
                Value::Object(items) if !items.is_empty() => {
                    let normalized = self.node(items, root, seen.clone())?;
                    schema.insert("items".into(), Value::Object(normalized));
                }
                _ => {
                    schema.shift_remove("items");
                }
            }
        }
        Ok(schema)
    }
}

fn inline_refs(mut schema: Schema, root: &Schema, mut seen: Seen) -> (Schema, Seen) {
    while let Some(Value::String(reference)) = schema.get("$ref").cloned() {
        schema.shift_remove("$ref");
        if seen.contains(&reference) {
            break;
        }
        let Some(resolved) = lookup_ref(&reference, root) else { break };
        seen.push(reference);
        schema = merge_maps(resolved, schema);
    }
    (schema, seen)
}

fn lookup_ref(reference: &str, root: &Schema) -> Option<Schema> {
    let path = reference.strip_prefix("#/")?;
    let mut target = Value::Object(root.clone());
    for segment in path.split('/') {
        let segment = raw_url_decode(segment).replace("~1", "/").replace("~0", "~");
        target = match &target {
            Value::Object(map) => map.get(&segment)?.clone(),
            Value::Array(list) => list.get(segment.parse::<usize>().ok()?)?.clone(),
            _ => return None,
        };
    }
    as_map(&target)
}

fn merge_all_of(mut schema: Schema, root: &Schema, seen: &Seen) -> Schema {
    let mut seen = seen.clone();
    while let Some(all_of) = schema.get("allOf").filter(|v| v.is_array() || v.is_object()).cloned() {
        schema.shift_remove("allOf");
        let mut merged = Map::new();
        for branch in values_of(&all_of) {
            if let Some(branch) = as_map(&branch) {
                let (branch, next) = inline_refs(branch, root, seen);
                seen = next;
                merged = merge_schema(merged, branch);
            }
        }
        schema = merge_schema(merged, schema);
    }
    schema
}

fn merge_schema(base: Schema, overlay: Schema) -> Schema {
    let mut required = list_of(base.get("required"));
    required.extend(list_of(overlay.get("required")));
    let required = unique(required);

    let mut properties = base.get("properties").and_then(as_map).unwrap_or_default();
    for (key, value) in overlay.get("properties").and_then(as_map).unwrap_or_default() {
        let merged = match (properties.get(&key).and_then(as_map), as_map(&value)) {
            (Some(existing), Some(value)) => Value::Object(merge_schema(existing, value)),
            _ => value,
        };
        properties.insert(key, merged);
    }

    let mut merged = merge_maps(base, overlay);
    if !required.is_empty() {
        merged.insert("required".into(), Value::Array(required));
    }
    if !properties.is_empty() {
        merged.insert("properties".into(), Value::Object(properties));
    }
    merged
}

fn merge_object_variants(schema: &Schema, branches: &[Schema]) -> Option<Schema> {
    let objects: Vec<Schema> = branches.iter().filter(|b| is_object_branch(b)).cloned().collect();
    if objects.len() < 2 {
        return None;
    }
    Some(reduce_object_group(&objects, schema.clone()))
}

fn reduce_object_group(variants: &[Schema], outer: Schema) -> Schema {
    let mut property_lists: Map<String, Value> = Map::new();
    let mut required_sets: Vec<Vec<Value>> = Vec::new();
    let mut nullable = false;
    let mut description: Option<Value> = None;
    let mut closed = true;

    for variant in variants {
        nullable = nullable || variant.get("type").is_some_and(Value::is_array);
        for (key, prop) in variant.get("properties").and_then(as_map).unwrap_or_default() {
            property_lists
                .entry(key)
                .or_insert_with(|| Value::Array(Vec::new()))
                .as_array_mut()
                .expect("list")
                .push(prop);
        }
        if let Some(Value::Array(required)) = variant.get("required") {
            required_sets.push(required.clone());
        }
        if description.is_none() && variant.get("description").is_some_and(Value::is_string) {
            description = variant.get("description").cloned();
        }
        closed = closed && variant.get("additionalProperties") == Some(&Value::Bool(false));
    }

    let mut properties = Map::new();
    for (key, list) in property_lists {
        properties.insert(key, Value::Object(merge_variant_values(list.as_array().expect("list"))));
    }
    for (key, prop) in outer.get("properties").and_then(as_map).unwrap_or_default() {
        let merged = match (properties.get(&key).and_then(as_map), prop.is_object()) {
            (Some(existing), true) => Value::Object(merge_variant_values(&[Value::Object(existing), prop])),
            _ => prop,
        };
        properties.insert(key, merged);
    }

    let mut result = outer.clone();
    result.insert("type".into(), if nullable { json!(["object", "null"]) } else { json!("object") });
    if properties.is_empty() {
        result.shift_remove("properties");
    } else {
        result.insert("properties".into(), Value::Object(properties));
    }

    let mut required = list_of(outer.get("required"));
    if required_sets.len() >= 2 {
        let first = required_sets[0].clone();
        required.extend(first.into_iter().filter(|name| required_sets[1..].iter().all(|set| set.contains(name))));
    }
    let required = unique(required);
    if required.is_empty() {
        result.shift_remove("required");
    } else {
        result.insert("required".into(), Value::Array(required));
    }

    if let Some(description) = description
        && !result.contains_key("description")
    {
        result.insert("description".into(), description);
    }
    if closed && !result.contains_key("additionalProperties") {
        result.insert("additionalProperties".into(), Value::Bool(false));
    }
    result
}

fn merge_variant_values(list: &[Value]) -> Schema {
    let list: Vec<Schema> = list.iter().filter_map(as_map).collect();
    if list.len() <= 1 {
        return list.into_iter().next().unwrap_or_default();
    }
    let objects: Vec<Schema> = list.iter().filter(|v| is_object_branch(v)).cloned().collect();
    match objects.len() {
        0 => union_scalar_values(&list),
        1 => objects.into_iter().next().expect("one object"),
        _ => reduce_object_group(&objects, Map::new()),
    }
}

fn union_scalar_values(list: &[Schema]) -> Schema {
    let mut merged = Map::new();
    let mut types: Vec<Value> = Vec::new();
    let mut enums: Vec<Value> = Vec::new();
    for value in list {
        merged = merge_maps(merged, value.clone());
        types.extend(type_list(value.get("type").unwrap_or(&Value::Null)));
        if let Some(Value::Array(values)) = value.get("enum") {
            enums.extend(values.iter().cloned());
        }
    }
    let types = unique(types.into_iter().filter(|t| !t.is_null()).collect());
    if !merged.contains_key("items") && !types.is_empty() {
        let value = if types.len() == 1 { types[0].clone() } else { Value::Array(types) };
        merged.insert("type".into(), value);
    }
    if !enums.is_empty() {
        merged.insert("enum".into(), Value::Array(unique(enums)));
    }
    merged
}

fn type_list(value: &Value) -> Vec<Value> {
    match value {
        Value::Array(types) => types.clone(),
        other => vec![other.clone()],
    }
}

fn is_object_branch(branch: &Schema) -> bool {
    let types = type_list(branch.get("type").unwrap_or(&Value::Null));
    let non_null: Vec<&Value> = types.iter().filter(|t| *t != "null").collect();
    non_null.len() == 1 && non_null[0] == "object"
}

fn is_null_branch(schema: &Schema) -> bool {
    match schema.get("type") {
        Some(Value::String(t)) => t == "null",
        Some(Value::Array(t)) => t.len() == 1 && t[0] == "null",
        _ => false,
    }
}

fn scalar_union_types(branches: &[Schema]) -> Option<Vec<Value>> {
    if branches.len() < 2 {
        return None;
    }
    let mut types = Vec::new();
    for branch in branches {
        for t in type_list(branch.get("type").unwrap_or(&Value::Null)) {
            if !t.as_str().is_some_and(|t| SCALAR_TYPES.contains(&t)) {
                return None;
            }
            types.push(t);
        }
    }
    Some(types)
}

fn collapse_multi_type(mut schema: Schema) -> Schema {
    let Some(Value::Array(types)) = schema.get("type").cloned() else {
        if let Some(t) = schema.get("type")
            && !t.is_null()
            && (t == "null" || !t.as_str().is_some_and(|t| TYPES.contains(&t)))
        {
            schema.shift_remove("type");
        }
        return schema;
    };
    let valid: Vec<Value> = types.into_iter().filter(|t| t.as_str().is_some_and(|t| TYPES.contains(&t))).collect();
    let non_null = valid.iter().filter(|t| *t != "null").count();
    if non_null == 0 {
        schema.shift_remove("type");
        return schema;
    }
    let value = if valid.len() == 1 { valid[0].clone() } else { Value::Array(valid) };
    schema.insert("type".into(), value);
    if non_null > 1 {
        for keyword in TYPE_KEYWORDS {
            schema.shift_remove(keyword);
        }
    }
    schema
}

fn normalize_keywords(mut schema: Schema) -> Schema {
    for keyword in UNSUPPORTED {
        schema.shift_remove(keyword);
    }
    schema.shift_remove("$defs");
    schema.shift_remove("definitions");
    if let Some(value) = schema.shift_remove("const") {
        schema.insert("enum".into(), Value::Array(vec![value]));
    }
    if schema.get("default").is_some_and(Value::is_null) {
        schema.shift_remove("default");
    }
    if schema.get("type").is_none_or(Value::is_null) && schema.contains_key("additionalProperties") {
        schema.insert("type".into(), "object".into());
    }
    if schema.get("additionalProperties").is_some_and(|v| v != &Value::Bool(false)) {
        schema.shift_remove("additionalProperties");
    }
    schema
}

fn ensure_type(mut schema: Schema) -> Schema {
    if ["anyOf", "oneOf", "allOf"].iter().any(|k| schema.get(*k).is_some_and(|v| !v.is_null())) {
        return schema;
    }
    let types = type_list(schema.get("type").unwrap_or(&Value::Null));
    let non_null: Vec<&Value> = types.iter().filter(|t| *t != "null").collect();
    let known = |t: &&Value| t.as_str().is_some_and(|t| TYPES.contains(&t));
    if !non_null.is_empty() && non_null.iter().all(known) {
        return schema;
    }
    schema.shift_remove("type");
    let base = base_type(&schema);
    schema.insert("type".into(), base.into());
    schema
}

fn base_type(schema: &Schema) -> String {
    let isset = |k: &str| schema.get(k).is_some_and(|v| !v.is_null());
    if ["properties", "required", "additionalProperties"].iter().any(|k| isset(k)) {
        return "object".into();
    }
    if ["items", "minItems", "maxItems", "uniqueItems"].iter().any(|k| isset(k)) {
        return "array".into();
    }
    if let Some(Value::Array(values)) = schema.get("enum") {
        return crate::json_schema::infer_enum_type(values).unwrap_or_else(|| "string".into());
    }
    if ["minimum", "maximum", "multipleOf"].iter().any(|k| isset(k)) {
        return "number".into();
    }
    "string".into()
}

/// PHP arrays are maps or lists; schema nodes are maps, and `[]` is an empty one.
fn as_map(value: &Value) -> Option<Schema> {
    match value {
        Value::Object(map) => Some(map.clone()),
        Value::Array(list) if list.is_empty() => Some(Map::new()),
        _ => None,
    }
}

fn values_of(value: &Value) -> Vec<Value> {
    match value {
        Value::Array(list) => list.clone(),
        Value::Object(map) => map.values().cloned().collect(),
        _ => Vec::new(),
    }
}

fn list_of(value: Option<&Value>) -> Vec<Value> {
    match value {
        Some(Value::Array(list)) => list.clone(),
        Some(Value::Object(map)) => map.values().cloned().collect(),
        _ => Vec::new(),
    }
}

/// PHP's `array_merge` on string-keyed arrays: overlay values win, base order is kept.
fn merge_maps(mut base: Schema, overlay: Schema) -> Schema {
    for (k, v) in overlay {
        base.insert(k, v);
    }
    base
}

fn unique(values: Vec<Value>) -> Vec<Value> {
    let mut out: Vec<Value> = Vec::new();
    for v in values {
        if !out.contains(&v) {
            out.push(v);
        }
    }
    out
}

fn raw_url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(b) = u8::from_str_radix(&s[i + 1..i + 3], 16)
        {
            out.push(b);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

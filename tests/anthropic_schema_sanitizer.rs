//! Ported from tests/Unit/Gateway/Anthropic/AnthropicSchemaSanitizerTest.php.

use laravel_ai_rs::gateway::anthropic::schema_sanitizer::sanitize;
use laravel_ai_rs::json_schema::JsonSchema as S;
use laravel_ai_rs::object_schema::ObjectSchema;
use serde_json::{Value, json};

fn lacks(value: &Value, keys: &[&str]) -> bool {
    keys.iter().all(|key| value.get(key).is_none())
}

#[test]
fn strips_numeric_constraints_and_folds_them_into_the_description() {
    let result = sanitize(json!({"type": "integer", "minimum": 1, "maximum": 10}));

    assert!(lacks(&result, &["minimum", "maximum"]));
    assert_eq!(result["type"], "integer");
    assert_eq!(result["description"], "Must be at least 1. Must be at most 10.");
}

#[test]
fn strips_multipleof_and_exclusive_bounds() {
    let result = sanitize(json!({"type": "number", "multipleOf": 5, "exclusiveMinimum": 0, "exclusiveMaximum": 100}));

    assert!(lacks(&result, &["multipleOf", "exclusiveMinimum", "exclusiveMaximum"]));
    assert_eq!(result["description"], "Must be greater than 0. Must be less than 100. Must be a multiple of 5.");
}

#[test]
fn drops_non_numeric_exclusive_bounds_without_describing_a_wrong_bound() {
    let result = sanitize(json!({"type": "number", "minimum": 1, "exclusiveMinimum": true}));

    assert!(lacks(&result, &["minimum", "exclusiveMinimum"]));
    assert_eq!(result["description"], "Must be at least 1.");
}

#[test]
fn strips_string_length_constraints_with_correct_pluralization() {
    let result = sanitize(json!({"type": "string", "minLength": 1, "maxLength": 255}));

    assert!(lacks(&result, &["minLength", "maxLength"]));
    assert_eq!(result["description"], "Must be at least 1 character. Must be at most 255 characters.");
}

#[test]
fn strips_pattern_and_folds_it_into_the_description() {
    let result = sanitize(json!({"type": "string", "pattern": "^[a-z]+$"}));

    assert!(lacks(&result, &["pattern"]));
    assert_eq!(result["description"], "Must match the pattern ^[a-z]+$.");
}

#[test]
fn strips_maxitems_and_folds_it_into_the_description() {
    let result = sanitize(json!({"type": "array", "maxItems": 5, "items": {"type": "string"}}));

    assert!(lacks(&result, &["maxItems"]));
    assert_eq!(result["description"], "Must contain at most 5 items.");
}

#[test]
fn clamps_minitems_greater_than_one_down_to_one() {
    let result = sanitize(json!({"type": "array", "minItems": 3, "maxItems": 7, "items": {"type": "string"}}));

    assert_eq!(result["minItems"], 1);
    assert_eq!(result["description"], "Must contain at least 3 items. Must contain at most 7 items.");
}

#[test]
fn leaves_supported_minitems_values_untouched() {
    for value in [0, 1] {
        let result = sanitize(json!({"type": "array", "minItems": value, "items": {"type": "string"}}));

        assert_eq!(result["minItems"], value);
        assert!(lacks(&result, &["description"]));
    }
}

#[test]
fn strips_uniqueitems_and_notes_it_when_true() {
    let result = sanitize(json!({"type": "array", "uniqueItems": true, "items": {"type": "string"}}));

    assert!(lacks(&result, &["uniqueItems"]));
    assert_eq!(result["description"], "All items must be unique.");
}

#[test]
fn strips_unsupported_formats_but_keeps_supported_ones() {
    let unsupported = sanitize(json!({"type": "string", "format": "phone"}));
    assert!(lacks(&unsupported, &["format"]));
    assert_eq!(unsupported["description"], "Format: phone.");

    let supported = sanitize(json!({"type": "string", "format": "email"}));
    assert_eq!(supported["format"], "email");
    assert!(lacks(&supported, &["description"]));
}

#[test]
fn strips_object_constraints_and_folds_them_into_the_description() {
    let result = sanitize(json!({
        "type": "object",
        "properties": {"name": {"type": "string"}},
        "minProperties": 2,
        "maxProperties": 4,
        "patternProperties": {"^x": {"type": "string"}},
    }));

    assert!(lacks(&result, &["minProperties", "maxProperties", "patternProperties"]));
    assert_eq!(result["description"], "Must have at least 2 properties. Must have at most 4 properties.");
}

#[test]
fn strips_array_constraints_beyond_a_supported_minitems() {
    let result = sanitize(json!({
        "type": "array",
        "items": {"type": "string"},
        "contains": {"type": "string"},
        "minContains": 2,
        "maxContains": 4,
        "prefixItems": [{"type": "string"}],
        "unevaluatedItems": false,
    }));

    assert!(lacks(&result, &["contains", "minContains", "maxContains", "prefixItems", "unevaluatedItems"]));
    assert_eq!(result["description"], "Must contain at least 2 matching items. Must contain at most 4 matching items.");
}

#[test]
fn strips_subschema_and_annotation_keywords_without_describing_them() {
    let result = sanitize(json!({
        "type": "string",
        "not": {"const": "x"},
        "if": {"const": "y"},
        "then": {"const": "z"},
        "else": {"const": "w"},
        "examples": ["a"],
        "deprecated": true,
        "readOnly": true,
        "$comment": "internal",
        "$schema": "https://json-schema.org/draft/2020-12/schema",
    }));

    assert_eq!(result, json!({"type": "string"}));
}

#[test]
fn forces_additionalproperties_to_false() {
    let result = sanitize(json!({"type": "object", "properties": {"name": {"type": "string"}}, "additionalProperties": true}));

    assert_eq!(result["additionalProperties"], false);
}

#[test]
fn leaves_keywords_outside_the_rejected_set_untouched() {
    let schema = json!({"type": "string", "x-internal": "kept", "unknownKeyword": {"nested": true}});

    assert_eq!(sanitize(schema.clone()), schema);
}

#[test]
fn keeps_an_enum_of_scalars_but_folds_a_complex_enum_into_the_description() {
    let scalars = json!({"type": "string", "enum": ["active", "inactive"]});
    assert_eq!(sanitize(scalars.clone()), scalars);

    let complex = sanitize(json!({"type": "object", "enum": [{"a": "x"}]}));
    assert!(lacks(&complex, &["enum"]));
    assert_eq!(complex["description"], r#"Must be one of: [{"a":"x"}]."#);
}

#[test]
fn rewrites_a_union_type_into_anyof_branches() {
    let result = sanitize(json!({"type": ["string", "null"], "description": "The nickname.", "maxLength": 20}));

    assert!(lacks(&result, &["type", "maxLength"]));
    assert_eq!(result["anyOf"], json!([{"type": "string", "description": "Must be at most 20 characters."}, {"type": "null"}]));
    assert_eq!(result["description"], "The nickname.");
}

#[test]
fn collapses_a_single_member_union_type_back_to_a_scalar_type() {
    assert_eq!(sanitize(json!({"type": ["string"]})), json!({"type": "string"}));
}

#[test]
fn rewrites_oneof_into_the_supported_anyof_form() {
    let result = sanitize(json!({"oneOf": [{"type": "integer", "minimum": 1}, {"type": "string", "maxLength": 5}]}));

    assert!(lacks(&result, &["oneOf"]));
    assert_eq!(result["anyOf"][0], json!({"type": "integer", "description": "Must be at least 1."}));
    assert_eq!(result["anyOf"][1], json!({"type": "string", "description": "Must be at most 5 characters."}));
}

#[test]
fn appends_constraint_notes_to_an_existing_description() {
    let result = sanitize(json!({"type": "integer", "description": "The score.", "minimum": 1}));

    assert_eq!(result["description"], "The score. Must be at least 1.");
}

#[test]
fn terminates_an_existing_description_before_appending_notes() {
    let result = sanitize(json!({"type": "integer", "description": "The score", "minimum": 1}));

    assert_eq!(result["description"], "The score. Must be at least 1.");
}

#[test]
fn leaves_supported_keywords_untouched() {
    let schema = json!({
        "type": "object",
        "title": "Status",
        "properties": {
            "status": {"type": "string", "enum": ["active", "inactive"]},
            "code": {"type": "string", "const": "X"},
            "role": {"type": "string", "default": "member"},
            "when": {"type": "string", "format": "date-time"},
        },
        "required": ["status"],
        "additionalProperties": false,
    });

    assert_eq!(sanitize(schema.clone()), schema);
}

#[test]
fn recurses_into_nested_properties_and_array_items() {
    let result = sanitize(json!({
        "type": "object",
        "properties": {
            "tags": {"type": "array", "maxItems": 3, "items": {"type": "string", "maxLength": 20}},
            "score": {"type": "integer", "minimum": 0},
        },
        "additionalProperties": false,
    }));

    let tags = &result["properties"]["tags"];
    assert!(lacks(tags, &["maxItems"]));
    assert_eq!(tags["description"], "Must contain at most 3 items.");
    assert!(lacks(&tags["items"], &["maxLength"]));
    assert_eq!(tags["items"]["description"], "Must be at most 20 characters.");
    assert!(lacks(&result["properties"]["score"], &["minimum"]));
    assert_eq!(result["properties"]["score"]["description"], "Must be at least 0.");
}

#[test]
fn recurses_into_every_combinator_branch() {
    for combinator in ["anyOf", "allOf"] {
        let result = sanitize(json!({combinator: [{"type": "integer", "minimum": 1}, {"type": "string", "maxLength": 5}]}));

        assert!(lacks(&result[combinator][0], &["minimum"]));
        assert_eq!(result[combinator][0]["description"], "Must be at least 1.");
        assert!(lacks(&result[combinator][1], &["maxLength"]));
        assert_eq!(result[combinator][1]["description"], "Must be at most 5 characters.");
    }
}

#[test]
fn recurses_into_reusable_definitions() {
    for keyword in ["$defs", "definitions"] {
        let reference = format!("#/{keyword}/Score");
        let result = sanitize(json!({
            "type": "object",
            keyword: {"Score": {"type": "integer", "minimum": 1}},
            "properties": {"score": {"$ref": reference}},
        }));

        assert!(lacks(&result[keyword]["Score"], &["minimum"]));
        assert_eq!(result[keyword]["Score"]["description"], "Must be at least 1.");
        assert_eq!(result["properties"]["score"], json!({"$ref": reference}));
    }
}

#[test]
fn recurses_into_tuple_form_items() {
    let result = sanitize(json!({
        "type": "array",
        "items": [{"type": "integer", "minimum": 1}, {"type": "string", "maxLength": 5}],
    }));

    assert_eq!(result["items"][0]["description"], "Must be at least 1.");
    assert_eq!(result["items"][1]["description"], "Must be at most 5 characters.");
}

#[test]
fn sanitizes_the_schema_from_the_issue_reproduction() {
    let sanitized = sanitize(
        ObjectSchema::new([
            ("score", S::integer().required().min(1).max(10)),
            ("summary", S::string().required().min(1).max(280)),
            ("tags", S::array().required().items(S::string()).min(1).max(5)),
        ])
        .to_schema(),
    );

    assert_eq!(sanitized["properties"]["score"], json!({"type": "integer", "description": "Must be at least 1. Must be at most 10."}));
    assert_eq!(
        sanitized["properties"]["summary"],
        json!({"type": "string", "description": "Must be at least 1 character. Must be at most 280 characters."})
    );
    assert_eq!(
        sanitized["properties"]["tags"],
        json!({"minItems": 1, "items": {"type": "string"}, "type": "array", "description": "Must contain at most 5 items."})
    );
    assert_eq!(sanitized["additionalProperties"], false);
    assert_eq!(sanitized["required"], json!(["score", "summary", "tags"]));
}

#[test]
fn sanitizes_a_nullable_property_built_by_the_illuminate_jsonschema_builder() {
    let sanitized = sanitize(ObjectSchema::new([("nickname", S::string().max(20).nullable())]).to_schema());

    let nickname = &sanitized["properties"]["nickname"];
    assert!(lacks(nickname, &["type"]));
    assert_eq!(nickname["anyOf"], json!([{"type": "string", "description": "Must be at most 20 characters."}, {"type": "null"}]));
}

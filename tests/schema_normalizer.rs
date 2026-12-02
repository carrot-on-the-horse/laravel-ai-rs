//! Ported from tests/Unit/Schema/SchemaNormalizerTest.php

mod common;

use common::assert::*;
use laravel_ai_rs::json_schema::{JsonSchema, Kind};
use laravel_ai_rs::schema::SchemaNormalizer;
use serde_json::{Value, json};

fn normalize(raw: Value) -> Value {
    SchemaNormalizer::normalize(&raw).expect("schema normalizes")
}

/// Assert that a raw schema normalizes into something the deserializer accepts.
fn normalizes_without_throwing(raw: Value) -> Value {
    let normalized = normalize(raw);
    if let Err(e) = JsonSchema::from_value(&normalized) {
        panic!("deserializer rejected {normalized}: {e}");
    }
    normalized
}

#[test]
fn it_passes_a_plain_object_schema_through_unchanged() {
    let raw = json!({
        "type" : "object",
        "properties" : {"name" : {"type" : "string", "description" : "A name."}},
        "required" : ["name"],
    });

    assert_eq!(normalize(raw.clone()), raw);
}

#[test]
fn it_preserves_a_nullable_anyof_when_the_framework_supports_it_natively() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "nickname" : {"anyOf" : [{"type" : "string", "minLength" : 1}, {"type" : "null"}]},
        },
    }));

    assert_subset(&normalized["properties"]["nickname"], json!({
        "anyOf" : [
            {"type" : "string", "minLength" : 1},
            {"type" : "null"},
        ],
    }));
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_collapses_a_nullable_anyof_to_a_nullable_single_type_when_native_support_is_unavailable() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "nickname" : {"anyOf" : [{"type" : "string", "minLength" : 1}, {"type" : "null"}]},
        },
    }));

    assert_subset(&normalized["properties"]["nickname"], json!({
        "type" : ["string", "null"],
        "minLength" : 1,
    }));
}

#[test]
fn it_collapses_a_non_nullable_scalar_oneof_to_a_multi_type_union() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "choice" : {"oneOf" : [{"type" : "string", "maxLength" : 5}, {"type" : "integer"}]},
        },
    }));

    assert_subset(&normalized["properties"]["choice"], json!({"type" : ["string", "integer"]}));
    assert!(normalized["properties"]["choice"].get("maxLength").is_none());
}

#[test]
fn it_strips_type_specific_keywords_from_a_multi_type_union_so_it_deserializes() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "value" : {"type" : ["string", "number"], "minLength" : 3, "minimum" : 1},
        },
    }));

    assert_eq!(normalized["properties"]["value"]["type"], json!(["string", "number"]));
    assert!(normalized["properties"]["value"].get("minLength").is_none());
    assert!(normalized["properties"]["value"].get("minimum").is_none());
}

#[test]
fn it_merges_allof_branches_into_the_node() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "merged" : {"allOf" : [{"type" : "string"}, {"description" : "Merged.", "minLength" : 2}]},
        },
    }));

    assert_subset(&normalized["properties"]["merged"], json!({
        "type" : "string",
        "description" : "Merged.",
        "minLength" : 2,
    }));
}

#[test]
fn it_drops_keywords_the_deserializer_cannot_represent() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "$schema" : "http://json-schema.org/draft-07/schema#",
        "properties" : {
            "a" : {
                "type" : "string",
                "not" : {"const" : "x"},
                "patternProperties" : {"^x" : {"type" : "string"}},
                "exclusiveMinimum" : 1,
                "examples" : ["foo"],
            },
        },
    }));

    assert!(normalized.get("$schema").is_none());
    assert_eq!(normalized["properties"]["a"], json!({"type" : "string"}));
}

#[test]
fn it_drops_boolean_property_schemas() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "anything" : true,
            "name" : {"type" : "string"},
        },
        "required" : ["anything", "name"],
    }));

    assert!(normalized["properties"].get("name").is_some());
    assert!(normalized["properties"].get("anything").is_none());
    assert_eq!(normalized["required"], json!(["name"]));
}

#[test]
fn it_drops_tuple_and_boolean_array_items() {
    let tuple = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {"list" : {"type" : "array", "items" : [{"type" : "string"}, {"type" : "integer"}]}},
    }));

    assert!(tuple["properties"]["list"].get("items").is_none());

    let single = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {"list" : {"type" : "array", "items" : {"type" : "string"}}},
    }));

    assert_eq!(single["properties"]["list"]["items"], json!({"type" : "string"}));
}

#[test]
fn it_inlines_local_ref_and_drops_remote_or_unresolvable_ref() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "local" : {"$ref" : "#/$defs/Tag", "description" : "A tag."},
            "remote" : {"$ref" : "https://example.com/schema.json"},
            "missing" : {"$ref" : "#/$defs/Nope"},
        },
        "$defs" : {
            "Tag" : {"type" : "string", "enum" : ["a", "b"]},
        },
    }));

    assert_subset(&normalized["properties"]["local"], json!({
        "type" : "string",
        "enum" : ["a", "b"],
        "description" : "A tag.",
    }));
    assert_eq!(normalized["properties"]["remote"], json!({"type" : "string"}));
    assert_eq!(normalized["properties"]["missing"], json!({"type" : "string"}));
    assert!(normalized.get("$defs").is_none());
}

#[test]
fn it_breaks_circular_ref_without_infinite_recursion() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {"node" : {"$ref" : "#/$defs/Node"}},
        "$defs" : {
            "Node" : {
                "type" : "object",
                "properties" : {"child" : {"$ref" : "#/$defs/Node"}},
            },
        },
    }));

    assert_eq!(normalized["properties"]["node"]["type"], "object");
    assert_eq!(normalized["properties"]["node"]["properties"]["child"], json!({"type" : "string"}));
}

#[test]
fn it_drops_a_null_default() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {"flag" : {"type" : "boolean", "default" : null}},
    }));

    assert!(normalized["properties"]["flag"].get("default").is_none());
}

#[test]
fn it_keeps_additionalproperties_false_but_drops_permissive_forms() {
    let normalized = normalize(json!({
        "type" : "object",
        "additionalProperties" : false,
        "properties" : {
            "open" : {"type" : "object", "additionalProperties" : true, "properties" : {"x" : {"type" : "string"}}},
        },
    }));

    assert_eq!(normalized["additionalProperties"], false);
    assert!(normalized["properties"]["open"].get("additionalProperties").is_none());
}

#[test]
fn it_assigns_a_type_to_an_otherwise_typeless_allof_root_so_it_does_not_throw() {
    let normalized = normalizes_without_throwing(json!({
        "allOf" : [{"description" : "x"}, {"title" : "y"}],
    }));

    assert_eq!(normalized["type"], "string");
    assert!(normalized.get("allOf").is_none());
}

#[test]
fn it_unions_required_across_allof_branches_and_the_outer_node() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "required" : ["c"],
        "properties" : {"c" : {"type" : "string"}},
        "allOf" : [
            {"properties" : {"a" : {"type" : "string"}}, "required" : ["a"]},
            {"properties" : {"b" : {"type" : "integer"}}, "required" : ["b"]},
        ],
    }));

    assert_canonical_eq(&normalized["required"], json!(["a", "b", "c"]));
    assert_has_keys(&normalized["properties"], json!(["a", "b", "c"]));
}

#[test]
fn it_strips_unsupported_keywords_pulled_in_from_an_allof_branch() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "n" : {"allOf" : [{"type" : "integer"}, {"exclusiveMinimum" : 5, "patternProperties" : {"^x" : []}}]},
        },
    }));

    assert_eq!(normalized["properties"]["n"], json!({"type" : "integer"}));
}

#[test]
fn it_preserves_object_shape_inside_nullable_anyof_when_the_framework_supports_it_natively() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "addr" : {"anyOf" : [
                {"properties" : {"city" : {"type" : "string"}}, "required" : ["city"]},
                {"type" : "null"},
            ]},
        },
    }));

    assert_eq!(normalized["properties"]["addr"]["anyOf"][0]["type"], "object");
    assert!(normalized["properties"]["addr"]["anyOf"][0]["properties"].get("city").is_some());
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_preserves_object_shape_for_a_nullable_object_branch_when_native_support_is_unavailable() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "addr" : {"anyOf" : [
                {"properties" : {"city" : {"type" : "string"}}, "required" : ["city"]},
                {"type" : "null"},
            ]},
        },
    }));

    assert_eq!(normalized["properties"]["addr"]["type"], json!(["object", "null"]));
    assert!(normalized["properties"]["addr"]["properties"].get("city").is_some());
}

#[test]
fn it_preserves_anyof_compositions_when_the_framework_deserializer_supports_them() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "content" : {"anyOf" : [
                {
                    "type" : "object",
                    "properties" : {"type" : {"const" : "article"}, "title" : {"type" : "string"}},
                    "required" : ["type", "title"],
                },
                {
                    "type" : "object",
                    "properties" : {"type" : {"const" : "image"}, "url" : {"type" : "string"}},
                    "required" : ["type", "url"],
                },
            ]},
        },
    }));

    assert_eq!(normalized["properties"]["content"]["anyOf"].len(), 2);
    assert_eq!(normalized["properties"]["content"]["anyOf"][0]["properties"]["type"], json!({
        "enum" : ["article"],
        "type" : "string",
    }));
}

#[test]
fn it_folds_outer_object_siblings_into_each_branch_so_the_deserializer_keeps_them() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {"kind" : {"type" : "string"}},
        "required" : ["kind"],
        "anyOf" : [
            {"type" : "object", "properties" : {"name" : {"type" : "string"}}, "required" : ["name"]},
            {"type" : "object", "properties" : {"age" : {"type" : "integer"}}, "required" : ["age"]},
        ],
    }));

    assert!(normalized.get("properties").is_none());
    assert_eq!(normalized["anyOf"].len(), 2);

    assert_has_keys(&normalized["anyOf"][0]["properties"], json!(["kind", "name"]));
    assert_canonical_eq(&normalized["anyOf"][0]["required"], json!(["kind", "name"]));
    assert_has_keys(&normalized["anyOf"][1]["properties"], json!(["kind", "age"]));
    assert_canonical_eq(&normalized["anyOf"][1]["required"], json!(["kind", "age"]));
}

#[test]
fn it_keeps_the_shared_base_property_after_round_tripping_a_sibling_anyof_through_the_deserializer() {
    let t = JsonSchema::from_value(&normalize(json!({
        "type" : "object",
        "properties" : {"kind" : {"type" : "string"}},
        "required" : ["kind"],
        "anyOf" : [
            {"type" : "object", "properties" : {"name" : {"type" : "string"}}, "required" : ["name"]},
            {"type" : "object", "properties" : {"age" : {"type" : "integer"}}, "required" : ["age"]},
        ],
    })));

    assert!(t.unwrap().to_value().to_string().contains("\"kind\""));
}

#[test]
fn it_keeps_the_outer_description_on_a_preserved_anyof_composition() {
    let normalized = normalizes_without_throwing(json!({
        "description" : "A union.",
        "anyOf" : [{"type" : "string"}, {"type" : "integer"}],
    }));

    assert_eq!(normalized["description"], "A union.");
    assert_eq!(normalized["anyOf"].len(), 2);
}

#[test]
fn it_drops_empty_branches_from_a_preserved_anyof_instead_of_inventing_a_string_branch() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "v" : {"anyOf" : [[], {"type" : "string"}, {"type" : "integer"}]},
        },
    }));

    assert_eq!(normalized["properties"]["v"]["anyOf"], json!([
        {"type" : "string"},
        {"type" : "integer"},
    ]));
}

#[test]
fn it_drops_a_cyclic_anyof_branch_instead_of_inventing_a_string_branch() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {"node" : {"$ref" : "#/$defs/Node"}},
        "$defs" : {
            "Node" : {"anyOf" : [{"$ref" : "#/$defs/Node"}, {"type" : "integer"}]},
        },
    }));

    assert_eq!(normalized["properties"]["node"]["anyOf"], json!([{"type" : "integer"}]));
}

#[test]
fn it_drops_a_preserved_anyof_made_up_entirely_of_null_branches() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "v" : {"anyOf" : [{"type" : "null"}, {"type" : "null"}]},
        },
    }));

    assert!(normalized["properties"]["v"].get("anyOf").is_none());
    assert_eq!(normalized["properties"]["v"]["type"], "string");
}

#[test]
fn it_types_heterogeneous_empty_and_homogeneous_enums_without_throwing() {
    for (enum_values, expected) in [
        (json!(["low", 0, true]), "string"),
        (json!([]), "string"),
        (json!([1, 2, 3]), "integer"),
    ] {
        let normalized = normalizes_without_throwing(json!({
            "type" : "object",
            "properties" : {"e" : {"enum" : enum_values}},
        }));

        assert_eq!(normalized["properties"]["e"]["type"], expected);
    }
}

#[test]
fn it_replaces_a_null_only_type_with_a_scalar_so_it_deserializes() {
    for raw in [json!({"type" : "null"}), json!({"type" : ["null"]})] {
        let normalized = normalizes_without_throwing(json!({
            "type" : "object",
            "properties" : {"n" : raw},
        }));

        assert_eq!(normalized["properties"]["n"]["type"], "string");
    }
}

#[test]
fn it_re_infers_a_type_when_the_declared_type_is_not_a_known_json_schema_type() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "a" : {"type" : "frobnicate"},
            "b" : {"type" : "widget", "properties" : {"x" : {"type" : "string"}}},
        },
    }));

    assert_eq!(normalized["properties"]["a"]["type"], "string");
    assert_eq!(normalized["properties"]["b"]["type"], "object");
    assert!(normalized["properties"]["b"]["properties"].get("x").is_some());
}

#[test]
fn it_drops_unknown_members_from_a_multi_type_union_but_keeps_the_rest() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "v" : {"type" : ["string", "frobnicate", "integer"]},
            "n" : {"type" : ["string", "frobnicate", "null"]},
            "only" : {"type" : ["frobnicate"]},
        },
    }));

    assert_eq!(normalized["properties"]["v"]["type"], json!(["string", "integer"]));
    assert_eq!(normalized["properties"]["n"]["type"], json!(["string", "null"]));
    assert_eq!(normalized["properties"]["only"]["type"], "string");
}

#[test]
fn it_produces_an_objecttype_for_a_gnarly_real_world_schema() {
    let t = JsonSchema::from_value(&normalize(json!({
        "$schema" : "http://json-schema.org/draft-07/schema#",
        "type" : "object",
        "properties" : {
            "mode" : {"oneOf" : [{"const" : "fast"}, {"const" : "slow"}]},
            "value" : {"type" : ["string", "number", "boolean"]},
            "tags" : {"type" : "array", "items" : {"anyOf" : [{"type" : "string"}, {"type" : "null"}]}},
            "opts" : {"allOf" : [{"type" : "object"}, {"properties" : {"x" : {"type" : "integer"}}}]},
        },
        "required" : ["value"],
        "additionalProperties" : false,
    })));

    assert!(matches!(t.unwrap().kind(), Kind::Object { .. }));
}

#[test]
fn it_terminates_on_a_recursive_allof_instead_of_hanging() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {"node" : {"$ref" : "#/$defs/Node"}},
        "$defs" : {
            "Node" : {
                "type" : "object",
                "allOf" : [{"$ref" : "#/$defs/Node"}],
                "properties" : {"v" : {"type" : "string"}},
            },
        },
    }));

    assert_eq!(normalized["properties"]["node"]["type"], "object");
    assert!(normalized["properties"]["node"]["properties"].get("v").is_some());
}

#[test]
fn it_terminates_on_a_nullable_recursive_union_instead_of_hanging() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {"node" : {"$ref" : "#/$defs/Node"}},
        "$defs" : {
            "Node" : {
                "type" : "object",
                "properties" : {
                    "child" : {"anyOf" : [{"$ref" : "#/$defs/Node"}, {"type" : "null"}]},
                },
            },
        },
    }));

    assert!(normalized["properties"]["node"]["properties"].get("child").is_some());
}

#[test]
fn it_resolves_arbitrary_local_json_pointers_including_escaped_keys() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "a" : {"$ref" : "#/$defs/a~1b"},
            "b" : {"$ref" : "#/properties/a"},
        },
        "$defs" : {
            "a/b" : {"type" : "integer", "minimum" : 1},
        },
    }));

    assert_subset(&normalized["properties"]["a"], json!({"type" : "integer", "minimum" : 1}));
    assert_subset(&normalized["properties"]["b"], json!({"type" : "integer", "minimum" : 1}));
}

#[test]
fn it_converts_const_to_a_single_value_enum() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {"mode" : {"const" : "fast"}},
    }));

    assert_eq!(normalized["properties"]["mode"], json!({"enum" : ["fast"], "type" : "string"}));
}

#[test]
fn it_infers_object_type_from_additionalproperties() {
    for raw in [json!({"additionalProperties" : {"type" : "string"}}), json!({"additionalProperties" : false})] {
        let normalized = normalizes_without_throwing(json!({
            "type" : "object",
            "properties" : {"opts" : raw},
        }));

        assert_eq!(normalized["properties"]["opts"]["type"], "object");
    }
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_merges_all_object_variants_from_anyof_instead_of_discarding_all_but_the_first() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "questions" : {
                "type" : "array",
                "items" : {
                    "anyOf" : [
                        {
                            "type" : "object",
                            "properties" : {"type" : {"type" : "string", "enum" : ["open"]}, "text" : {"type" : "string"}},
                            "required" : ["type", "text"],
                        },
                        {
                            "type" : "object",
                            "properties" : {"type" : {"type" : "string", "enum" : ["multiple_choice"]}, "choices" : {"type" : "array"}},
                            "required" : ["type", "choices"],
                        },
                        {
                            "type" : "object",
                            "properties" : {"type" : {"type" : "string", "enum" : ["rating"]}, "scale" : {"type" : "integer"}},
                            "required" : ["type"],
                        },
                    ],
                },
            },
        },
    }));

    let item = &normalized["properties"]["questions"]["items"];

    assert_eq!(item["type"], "object");
    assert_has_keys(&item["properties"], json!(["type", "text", "choices", "scale"]));
    assert_eq!(item["required"], json!(["type"]));
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_falls_back_to_the_single_object_branch_when_fewer_than_two_object_variants_are_present() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "value" : {
                "anyOf" : [
                    {"type" : "object", "properties" : {"x" : {"type" : "string"}}},
                    {"type" : "string"},
                ],
            },
        },
    }));

    assert_eq!(normalized["properties"]["value"]["type"], "object");
    assert!(normalized["properties"]["value"]["properties"].get("x").is_some());
    assert!(normalized["properties"]["value"]["properties"].get("y").is_none());
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_merges_the_object_variants_and_ignores_scalar_branches_when_two_or_more_objects_are_present() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "value" : {
                "anyOf" : [
                    {"type" : "object", "properties" : {"x" : {"type" : "string"}}},
                    {"type" : "object", "properties" : {"y" : {"type" : "integer"}}},
                    {"type" : "string"},
                ],
            },
        },
    }));

    assert_eq!(normalized["properties"]["value"]["type"], "object");
    assert_has_keys(&normalized["properties"]["value"]["properties"], json!(["x", "y"]));
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_recursively_merges_branch_refinements_into_a_generic_outer_property() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {"kind" : {"type" : "string"}},
        "anyOf" : [
            {"type" : "object", "properties" : {"kind" : {"const" : "a"}}},
            {"type" : "object", "properties" : {"kind" : {"const" : "b"}}},
        ],
    }));

    assert_eq!(normalized["properties"]["kind"]["enum"], json!(["a", "b"]));
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_recursively_merges_duplicate_nested_object_properties_across_object_variants() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "item" : {
                "anyOf" : [
                    {"type" : "object", "properties" : {"payload" : {"type" : "object", "properties" : {"a" : {"type" : "string"}}}}},
                    {"type" : "object", "properties" : {"payload" : {"type" : "object", "properties" : {"b" : {"type" : "string"}}}}},
                ],
            },
        },
    }));

    assert_has_keys(&normalized["properties"]["item"]["properties"]["payload"]["properties"], json!(["a", "b"]));
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_ignores_a_no_opinion_variant_when_intersecting_required_on_a_nested_object_property() {
    let normalized = normalizes_without_throwing(json!({
        "anyOf" : [
            {"type" : "object", "properties" : {"payload" : {"type" : "object", "properties" : {"a" : {"type" : "string"}, "b" : {"type" : "string"}}, "required" : ["a"]}}},
            {"type" : "object", "properties" : {"payload" : {"type" : "object", "properties" : {"a" : {"type" : "string"}, "c" : {"type" : "string"}}, "required" : ["a"]}}},
            {"type" : "object", "properties" : {"payload" : {"type" : "object", "properties" : {"a" : {"type" : "string"}, "d" : {"type" : "string"}}}}},
        ],
    }));

    assert_eq!(normalized["properties"]["payload"]["required"], json!(["a"]));
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_keeps_a_nested_object_property_open_unless_every_variant_closes_it() {
    let normalized = normalizes_without_throwing(json!({
        "anyOf" : [
            {"type" : "object", "properties" : {"payload" : {"type" : "object", "properties" : {"a" : {"type" : "string"}}, "additionalProperties" : false}}},
            {"type" : "object", "properties" : {"payload" : {"type" : "object", "properties" : {"a" : {"type" : "string"}}}}},
        ],
    }));

    assert!(normalized["properties"]["payload"].get("additionalProperties").is_none());
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_closes_a_nested_object_property_only_when_every_variant_closes_it() {
    let normalized = normalizes_without_throwing(json!({
        "anyOf" : [
            {"type" : "object", "properties" : {"payload" : {"type" : "object", "properties" : {"a" : {"type" : "string"}}, "additionalProperties" : false}}},
            {"type" : "object", "properties" : {"payload" : {"type" : "object", "properties" : {"b" : {"type" : "string"}}, "additionalProperties" : false}}},
        ],
    }));

    assert_eq!(normalized["properties"]["payload"]["additionalProperties"], false);
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_unions_scalar_property_types_when_the_same_key_differs_across_object_variants() {
    let normalized = normalizes_without_throwing(json!({
        "anyOf" : [
            {"type" : "object", "properties" : {"id" : {"type" : "string"}}},
            {"type" : "object", "properties" : {"id" : {"type" : "integer"}}},
        ],
    }));

    assert_eq!(normalized["properties"]["id"]["type"], json!(["string", "integer"]));
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_keeps_the_nested_object_shape_when_one_variant_types_a_property_as_an_object() {
    let normalized = normalizes_without_throwing(json!({
        "anyOf" : [
            {"type" : "object", "properties" : {"id" : {"type" : "object", "properties" : {"n" : {"type" : "string"}}}}},
            {"type" : "object", "properties" : {"id" : {"type" : "string"}}},
        ],
    }));

    assert_eq!(normalized["properties"]["id"]["type"], "object");
    assert!(normalized["properties"]["id"]["properties"].get("n").is_some());
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_does_not_throw_when_an_object_variant_has_a_malformed_scalar_properties_value() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "item" : {
                "anyOf" : [
                    {"type" : "object", "properties" : "malformed-scalar"},
                    {"type" : "object", "properties" : {"b" : {"type" : "string"}}},
                ],
            },
        },
    }));

    assert!(normalized["properties"]["item"]["properties"].get("b").is_some());
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_preserves_outer_schema_properties_and_required_when_merging_anyof_object_variants() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {"kind" : {"type" : "string"}},
        "required" : ["kind"],
        "anyOf" : [
            {"type" : "object", "properties" : {"name" : {"type" : "string"}}, "required" : ["name"]},
            {"type" : "object", "properties" : {"age" : {"type" : "integer"}}, "required" : ["age"]},
        ],
    }));

    assert_has_keys(&normalized["properties"], json!(["kind", "name", "age"]));
    assert_contains(&normalized["required"], "kind");
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_treats_a_branch_with_no_required_key_as_no_opinion_rather_than_zero_required() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "questions" : {
                "type" : "array",
                "items" : {
                    "anyOf" : [
                        {"type" : "object", "properties" : {"type" : {"type" : "string"}, "text" : {"type" : "string"}}, "required" : ["type", "text"]},
                        {"type" : "object", "properties" : {"type" : {"type" : "string"}, "choices" : {"type" : "array"}}, "required" : ["type"]},
                        {"type" : "object", "properties" : {"type" : {"type" : "string"}, "scale" : {"type" : "integer"}}},
                    ],
                },
            },
        },
    }));

    let item = &normalized["properties"]["questions"]["items"];

    assert_eq!(item["type"], "object");
    assert_has_keys(&item["properties"], json!(["type", "text", "choices", "scale"]));
    assert_eq!(item["required"], json!(["type"]));
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_merges_nullable_object_variants_and_marks_result_nullable() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "payload" : {
                "anyOf" : [
                    {"type" : ["object", "null"], "properties" : {"x" : {"type" : "string"}}},
                    {"type" : "object", "properties" : {"y" : {"type" : "integer"}}},
                ],
            },
        },
    }));

    assert_eq!(normalized["properties"]["payload"]["type"], json!(["object", "null"]));
    assert_has_keys(&normalized["properties"]["payload"]["properties"], json!(["x", "y"]));
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_does_not_promote_required_fields_when_only_one_of_multiple_branches_declares_required() {
    let normalized = normalizes_without_throwing(json!({
        "anyOf" : [
            {"type" : "object", "properties" : {"id" : {"type" : "string"}, "name" : {"type" : "string"}}, "required" : ["id"]},
            {"type" : "object", "properties" : {"code" : {"type" : "string"}}},
        ],
    }));

    assert!(normalized.get("required").is_none());
    assert_has_keys(&normalized["properties"], json!(["id", "name", "code"]));
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_unions_enum_values_for_overlapping_discriminator_properties_across_anyof_variants() {
    let normalized = normalizes_without_throwing(json!({
        "anyOf" : [
            {"type" : "object", "properties" : {"kind" : {"type" : "string", "enum" : ["open"]},    "text" : {"type" : "string"}}},
            {"type" : "object", "properties" : {"kind" : {"type" : "string", "enum" : ["choice"]},  "choices" : {"type" : "array"}}},
            {"type" : "object", "properties" : {"kind" : {"type" : "string", "enum" : ["rating"]},  "scale" : {"type" : "integer"}}},
        ],
    }));

    assert_contains(&normalized["properties"]["kind"]["enum"], "open");
    assert_contains(&normalized["properties"]["kind"]["enum"], "choice");
    assert_contains(&normalized["properties"]["kind"]["enum"], "rating");
    assert_has_keys(&normalized["properties"], json!(["kind", "text", "choices", "scale"]));
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_does_not_bleed_branch_specific_keys_like_additionalproperties_into_the_merged_result() {
    let normalized = normalizes_without_throwing(json!({
        "type" : "object",
        "properties" : {
            "value" : {
                "anyOf" : [
                    {"type" : "object", "properties" : {"x" : {"type" : "string"}}, "additionalProperties" : false},
                    {"type" : "object", "properties" : {"y" : {"type" : "integer"}}},
                ],
            },
        },
    }));

    assert_has_keys(&normalized["properties"]["value"]["properties"], json!(["x", "y"]));
    assert!(normalized["properties"]["value"].get("additionalProperties").is_none());
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_prefers_the_object_branch_over_a_scalar_branch_regardless_of_branch_order() {
    let string_first = normalizes_without_throwing(json!({
        "anyOf" : [
            {"type" : "string"},
            {"type" : "object", "properties" : {"id" : {"type" : "string"}}, "required" : ["id"]},
        ],
    }));

    let object_first = normalizes_without_throwing(json!({
        "anyOf" : [
            {"type" : "object", "properties" : {"id" : {"type" : "string"}}, "required" : ["id"]},
            {"type" : "string"},
        ],
    }));

    assert_eq!(string_first["type"], "object");
    assert!(string_first["properties"].get("id").is_some());
    assert_eq!(string_first["required"], json!(["id"]));
    assert_eq!(object_first, string_first);
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_skips_an_empty_no_opinion_branch_when_intersecting_required_across_object_variants() {
    let normalized = normalizes_without_throwing(json!({
        "anyOf" : [
            {"type" : "object", "properties" : {"type" : {"type" : "string", "enum" : ["behavioral"]}, "key" : {"type" : "string"}, "value" : {"type" : "string"}, "event_type" : {"type" : "string"}}, "required" : ["type", "key", "value", "event_type"]},
            {"type" : "object", "properties" : {"type" : {"type" : "string", "enum" : ["person"]}, "key" : {"type" : "string"}, "value" : {"type" : "string"}}, "required" : ["type", "key", "value"]},
            {"type" : "object", "properties" : {"type" : {"type" : "string", "enum" : ["cohort"]}, "key" : {"type" : "string"}}, "required" : ["type", "key"]},
            [],
        ],
    }));

    assert_eq!(normalized["type"], "object");
    assert_eq!(normalized["required"], json!(["type", "key"]));
    assert_eq!(normalized["properties"]["type"]["enum"], json!(["behavioral", "person", "cohort"]));
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_skips_a_leading_empty_branch_instead_of_degrading_the_union_to_a_string() {
    let normalized = normalizes_without_throwing(json!({
        "anyOf" : [
            [],
            {"type" : "object", "properties" : {"a" : {"type" : "string"}}, "required" : ["a"]},
            {"type" : "object", "properties" : {"b" : {"type" : "integer"}}, "required" : ["b"]},
        ],
    }));

    assert_eq!(normalized["type"], "object");
    assert_has_keys(&normalized["properties"], json!(["a", "b"]));
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_carries_the_first_object_branch_description_into_the_merged_result() {
    let normalized = normalizes_without_throwing(json!({
        "anyOf" : [
            {"type" : "object", "description" : "Variant A", "properties" : {"a" : {"type" : "string"}}},
            {"type" : "object", "properties" : {"b" : {"type" : "integer"}}},
        ],
    }));

    assert_eq!(normalized["description"], "Variant A");
    assert_has_keys(&normalized["properties"], json!(["a", "b"]));
}

#[test]
#[ignore = "skipped in PHP too: native anyOf support is available"]
fn it_keeps_additionalproperties_false_only_when_every_merged_object_branch_agrees() {
    let unanimous = normalizes_without_throwing(json!({
        "anyOf" : [
            {"type" : "object", "properties" : {"a" : {"type" : "string"}}, "additionalProperties" : false},
            {"type" : "object", "properties" : {"b" : {"type" : "integer"}}, "additionalProperties" : false},
        ],
    }));

    let mixed = normalizes_without_throwing(json!({
        "anyOf" : [
            {"type" : "object", "properties" : {"a" : {"type" : "string"}}, "additionalProperties" : false},
            {"type" : "object", "properties" : {"b" : {"type" : "integer"}}},
        ],
    }));

    assert_eq!(unanimous["additionalProperties"], false);
    assert!(mixed.get("additionalProperties").is_none());
}

#[test]
fn it_deep_merges_overlapping_properties_across_allof_branches() {
    let normalized = normalizes_without_throwing(json!({
        "allOf" : [
            {"properties" : {"value" : {"type" : "string", "minLength" : 5}}},
            {"properties" : {"value" : {"type" : "string", "maxLength" : 10}}},
        ],
    }));

    assert_subset(&normalized["properties"]["value"], json!({
        "type" : "string",
        "minLength" : 5,
        "maxLength" : 10,
    }));
}

#[test]
fn it_inlines_a_ref_shared_by_sibling_properties_at_every_use() {
    let normalized = normalize(json!({
        "type" : "object",
        "properties" : {
            "billing" : {"$ref" : "#/$defs/Address"},
            "shipping" : {"$ref" : "#/$defs/Address", "description" : "Ship to."},
            "returns" : {"type" : "array", "items" : {"$ref" : "#/$defs/Address"}},
        },
        "$defs" : {
            "Address" : {
                "type" : "object",
                "properties" : {"city" : {"type" : "string"}},
                "required" : ["city"],
            },
        },
    }));

    let address = json!({
        "type" : "object",
        "properties" : {"city" : {"type" : "string"}},
        "required" : ["city"],
    });

    assert_eq!(normalized, json!({
        "type" : "object",
        "properties" : {
            "billing" : address,
            "shipping" : {"type" : "object", "properties" : {"city" : {"type" : "string"}}, "required" : ["city"], "description" : "Ship to."},
            "returns" : {"type" : "array", "items" : address},
        },
    }));
}

#[test]
fn it_rejects_a_schema_whose_shared_ref_expansion_exceeds_the_node_budget() {
    let mut defs = json!({"a13" : {"type" : "string"}});

    for i in 0..13 {
        defs[format!("a{i}")] = json!({
            "type" : "object",
            "properties" : {
                "left" : {"$ref" : format!("#/$defs/a{}", i + 1)},
                "right" : {"$ref" : format!("#/$defs/a{}", i + 1)},
            },
        });
    }

    let error = SchemaNormalizer::normalize(&json!({"$ref" : "#/$defs/a0", "$defs" : defs})).unwrap_err();
    assert_eq!(error.to_string(), "Schema expands to more than 10000 nodes.");
}

//! Ported from tests/Unit/ObjectSchemaTest.php

use laravel_ai_rs::json_schema::JsonSchema as S;
use laravel_ai_rs::object_schema::ObjectSchema;

#[test]
fn nested_objects_include_additional_properties_false() {
    let result = ObjectSchema::new([
        ("name", S::string().required()),
        ("address", S::object([("street", S::string().required()), ("city", S::string().required())]).required()),
    ])
    .to_schema();

    assert_eq!(result["additionalProperties"], false);
    assert_eq!(result["properties"]["address"]["additionalProperties"], false);
}

#[test]
fn objects_nested_in_arrays_include_additional_properties_false() {
    let result = ObjectSchema::new([(
        "items",
        S::array()
            .items(S::object([("action", S::string().required()), ("amount", S::integer().required())]))
            .required(),
    )])
    .to_schema();

    assert_eq!(result["additionalProperties"], false);
    assert_eq!(result["properties"]["items"]["items"]["additionalProperties"], false);
}

#[test]
fn deeply_nested_objects_include_additional_properties_false() {
    let result = ObjectSchema::new([(
        "user",
        S::object([
            ("name", S::string().required()),
            ("contact", S::object([("email", S::string().required()), ("phone", S::string().required())]).required()),
        ])
        .required(),
    )])
    .to_schema();

    assert_eq!(result["additionalProperties"], false);
    assert_eq!(result["properties"]["user"]["additionalProperties"], false);
    assert_eq!(result["properties"]["user"]["properties"]["contact"]["additionalProperties"], false);
}

#[test]
fn objects_in_nested_arrays_include_additional_properties_false() {
    let result = ObjectSchema::new([(
        "matrix",
        S::array().items(S::array().items(S::object([("value", S::integer().required())]))).required(),
    )])
    .to_schema();

    assert_eq!(result["properties"]["matrix"]["items"]["items"]["additionalProperties"], false);
}

#[test]
fn nullable_nested_objects_include_additional_properties_false() {
    let result = ObjectSchema::new([
        ("name", S::string().required()),
        ("address", S::object([("street", S::string().required()), ("city", S::string().required())]).nullable()),
    ])
    .to_schema();

    assert_eq!(result["additionalProperties"], false);
    assert_eq!(result["properties"]["address"]["additionalProperties"], false);
}

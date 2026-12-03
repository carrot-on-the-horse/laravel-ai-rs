//! Ported from tests/Feature/FakeJsonSchemaDataTest.php.
//!
//! PHP's `generate_fake_data_for_json_schema_type()` is `testing::fake_data`, given the
//! schema's JSON.

use laravel_ai_rs::json_schema::JsonSchema;
use laravel_ai_rs::testing::fake_data;

#[test]
fn structured_data_can_be_faked() {
    let schema = JsonSchema::object([
        ("name", JsonSchema::string().required()),
        ("age", JsonSchema::integer().required().min(1).max(120)),
        ("address", JsonSchema::object([("line_one", JsonSchema::string()), ("line_two", JsonSchema::string())]).without_additional_properties()),
        ("role", JsonSchema::string().required().enum_values(["admin", "editor"])),
        ("skills", JsonSchema::array().required().min(5).items(JsonSchema::string().required())),
        ("active", JsonSchema::boolean()),
    ])
    .without_additional_properties();

    let response = fake_data(&schema.to_value());

    assert!(response["name"].is_string());
    assert!(response["age"].is_number());
    assert!(response["address"].is_object());
    assert!(["admin", "editor"].contains(&response["role"].as_str().unwrap()));
    assert!(response["skills"].is_array());
    assert!(response["active"].is_boolean());
}

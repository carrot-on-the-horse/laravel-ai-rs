//! Ported from tests/Unit/Gateway/Concerns/ComposesSchemaInstructionsTest.php.
//!
//! PHP's `ComposesSchemaInstructions::composeInstructions()` is
//! `gateway::concerns::compose_instructions()`.

use laravel_ai_rs::gateway::SchemaProperties;
use laravel_ai_rs::gateway::concerns::compose_instructions;
use laravel_ai_rs::json_schema::JsonSchema;

fn schema(description: &str) -> SchemaProperties {
    vec![("name".into(), JsonSchema::string().description(description))]
}

#[test]
fn returns_instructions_unchanged_when_schema_is_blank() {
    assert_eq!(compose_instructions(Some("Be helpful."), None).as_deref(), Some("Be helpful."));
}

#[test]
fn returns_null_when_both_instructions_and_schema_are_blank() {
    assert_eq!(compose_instructions(None, None), None);
}

#[test]
fn appends_schema_instruction_when_instructions_are_blank() {
    let result = compose_instructions(None, Some(&schema("The name"))).unwrap();

    assert!(result.contains("JSON object"));
}

#[test]
fn prepends_instructions_before_schema_instruction() {
    let result = compose_instructions(Some("Be concise."), Some(&schema("The name"))).unwrap();

    assert!(result.starts_with("Be concise."));
    assert!(result.contains("JSON object"));
}

#[test]
fn non_ascii_characters_in_schema_descriptions_are_not_unicode_escaped() {
    let result = compose_instructions(None, Some(&schema("名前を入力してください"))).unwrap();

    assert!(result.contains("名前を入力してください"));
    assert!(!result.contains("\\u"));
}

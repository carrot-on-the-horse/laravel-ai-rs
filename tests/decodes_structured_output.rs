//! Ported from tests/Unit/Gateway/Concerns/DecodesStructuredOutputTest.php.

use laravel_ai_rs::gateway::decode_structured_output;
use serde_json::{Value, json};

fn decode(text: &str) -> Value {
    decode_structured_output(Some(text))
}

#[test]
fn decodes_plain_json_object() {
    assert_eq!(decode(r#"{"name":"Ada","age":36}"#), json!({"name": "Ada", "age": 36}));
}

#[test]
fn strips_json_fence_and_decodes() {
    assert_eq!(decode("```json\n{\"ok\":true}\n```"), json!({"ok": true}));
}

#[test]
fn strips_bare_fence_and_decodes() {
    assert_eq!(decode("```\n{\"ok\":true}\n```"), json!({"ok": true}));
}

#[test]
fn tolerates_leading_and_trailing_whitespace_around_the_fence() {
    assert_eq!(decode("  \n\n```json\n{\"value\":42}\n```  \n"), json!({"value": 42}));
}

#[test]
fn handles_uppercase_json_fence_language_tag() {
    assert_eq!(decode("```JSON\n{\"ok\":true}\n```"), json!({"ok": true}));
}

#[test]
fn handles_mixed_case_json_fence_language_tag() {
    assert_eq!(decode("```Json\n{\"ok\":true}\n```"), json!({"ok": true}));
    assert_eq!(decode("```jSoN\n{\"ok\":true}\n```"), json!({"ok": true}));
}

#[test]
fn strips_a_fence_wrapped_in_conversational_prose() {
    assert_eq!(decode("Here's the JSON you asked for:\n\n```json\n{\"symbol\":\"Au\"}\n```"), json!({"symbol": "Au"}));
    assert_eq!(decode("```json\n{\"symbol\":\"Au\"}\n```\n\nHope that helps!"), json!({"symbol": "Au"}));
}

#[test]
fn returns_empty_array_for_invalid_json() {
    assert_eq!(decode("not json at all"), json!({}));
    assert_eq!(decode("```json\n{invalid}\n```"), json!({}));
}

#[test]
fn returns_empty_array_for_null_or_empty_input() {
    assert_eq!(decode_structured_output(None), json!({}));
    assert_eq!(decode(""), json!({}));
    assert_eq!(decode("   "), json!({}));
}

#[test]
fn does_not_mangle_json_containing_triple_backtick_substrings_inside_string_values() {
    let payload = "{\"snippet\":\"```js\\nconsole.log(1)\\n```\",\"ok\":true}";

    assert_eq!(decode(payload), json!({"snippet": "```js\nconsole.log(1)\n```", "ok": true}));
}

#[test]
fn returns_empty_array_when_json_decodes_to_a_non_array_scalar() {
    assert_eq!(decode(r#""just a string""#), json!({}));
    assert_eq!(decode("42"), json!({}));
}

#[test]
fn escapes_quotes_left_unescaped_inside_object_keys() {
    let payload = r#"{"expected_attributes":{"Jutiklinė juosta ("Touch Bar")":"Yra","Ekrano įstrižainė":"16\""}}"#;

    assert_eq!(
        decode(payload),
        json!({"expected_attributes": {"Jutiklinė juosta (\"Touch Bar\")": "Yra", "Ekrano įstrižainė": "16\""}})
    );
}

#[test]
fn escapes_unescaped_key_quotes_inside_arrays_and_fences_without_touching_values() {
    let payload = "```json\n{\"items\": [{\"Écran 16\"\" : \"oui, \\\"mat\\\"\"}, {\"plain\": [\"a\", \"b\"]}]}\n```";

    assert_eq!(decode(payload), json!({"items": [{"Écran 16\"": "oui, \"mat\""}, {"plain": ["a", "b"]}]}));
}

#[test]
fn strips_backticks_that_do_not_pair_into_a_fence() {
    assert_eq!(decode(r#"``{"ok":true}"#), json!({"ok": true}));
    assert_eq!(decode(r#"{"ok":true}``"#), json!({"ok": true}));
    assert_eq!(decode(r#"``{"ok":true}``"#), json!({"ok": true}));
}

#[test]
fn ignores_a_comment_after_the_stray_closing_backticks() {
    assert_eq!(decode("{\"ok\":true}\n``{/* asked for the rest */}"), json!({"ok": true}));
}

#[test]
fn decodes_a_json_fence_that_is_never_closed() {
    assert_eq!(decode("```json\n{\"ok\":true}"), json!({"ok": true}));
}

#[test]
fn returns_empty_array_rather_than_picking_an_object_out_of_surrounding_text() {
    assert_eq!(decode(r#"{"a":1}{"b":2}"#), json!({}));
    assert_eq!(decode(r#"{"ok":true} hope this helps"#), json!({}));
    assert_eq!(decode(r#"Example: {"name":"x"} Answer: ``{"real":1}``"#), json!({}));
}

#[test]
fn keeps_backticks_inside_string_values_when_the_fence_lost_its_delimiters() {
    assert_eq!(decode(r#"``{"reply":"type ``x`` here"}``"#), json!({"reply": "type ``x`` here"}));
    assert_eq!(decode("``{\"code\":\"```php\\necho 1;\\n```\"}``"), json!({"code": "```php\necho 1;\n```"}));
}

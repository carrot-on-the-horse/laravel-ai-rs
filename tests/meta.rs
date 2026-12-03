//! Ported from tests/Unit/Responses/Data/MetaTest.php.

use laravel_ai_rs::responses::data::Meta;
use serde_json::json;

#[test]
fn meta_extracts_provider_and_model_from_response() {
    let meta = Meta::new("openai", "gpt-4o");

    assert_eq!(meta.provider.as_deref(), Some("openai"));
    assert_eq!(meta.model.as_deref(), Some("gpt-4o"));
}

#[test]
fn meta_accepts_null_provider_and_model() {
    let meta = Meta::default();

    assert_eq!(meta.provider, None);
    assert_eq!(meta.model, None);
}

#[test]
fn meta_returns_empty_citations_when_not_provided() {
    assert!(Meta::new("openai", "gpt-4o").citations.is_empty());
}

#[test]
fn meta_to_array_includes_provider_model_and_citations() {
    let array = serde_json::to_value(Meta::new("openai", "gpt-4o")).unwrap();

    assert_eq!(array, json!({"provider": "openai", "model": "gpt-4o", "citations": []}));
}

#[test]
fn meta_json_serialize_returns_to_array() {
    let json: serde_json::Value = serde_json::from_str(&serde_json::to_string(&Meta::new("anthropic", "claude-3-opus")).unwrap()).unwrap();

    assert_eq!(json["provider"], "anthropic");
    assert_eq!(json["model"], "claude-3-opus");
}

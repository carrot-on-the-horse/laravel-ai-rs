//! Ported from tests/Unit/Responses/EmbeddingsResponseTest.php.

use laravel_ai_rs::embeddings::EmbeddingsResponse;
use laravel_ai_rs::responses::data::{Meta, Usage};

#[test]
fn embeddings_response_serializes_its_usage_under_a_usage_key() {
    let response = EmbeddingsResponse::new(vec![vec![0.1, 0.2]], Usage { input_tokens: 10, ..Usage::default() }, Meta::new("openai", "text-embedding-3-small"));

    let serialized = serde_json::to_value(&response).unwrap();

    assert!(serialized.get("tokens").is_none());
    assert_eq!(serialized["usage"]["input_tokens"], 10);
}

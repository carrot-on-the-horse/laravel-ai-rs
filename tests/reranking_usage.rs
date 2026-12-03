//! Ported from tests/Unit/Responses/Data/RerankingUsageTest.php.

use laravel_ai_rs::reranking::RerankingUsage;

#[test]
fn reranking_usage_to_array_appends_the_search_units_to_the_base_usage_counts() {
    let usage = RerankingUsage { input_tokens: 320, search_units: Some(2.5) };

    assert_eq!(serde_json::to_string(&usage).unwrap(), r#"{"input_tokens":320,"output_tokens":0,"search_units":2.5}"#);
}

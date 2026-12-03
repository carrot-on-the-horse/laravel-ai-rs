//! Ported from tests/Unit/Responses/Data/TextUsageTest.php.

use laravel_ai_rs::responses::data::TextUsage;
use serde_json::json;

fn usage(input: u64, output: u64, cache_read: Option<u64>, cache_write: Option<u64>, reasoning: Option<u64>) -> TextUsage {
    TextUsage { input_tokens: input, output_tokens: output, cache_read_input_tokens: cache_read, cache_write_input_tokens: cache_write, reasoning_tokens: reasoning }
}

#[test]
fn usage_defaults_to_zero_tokens_and_unreported_details() {
    let usage = TextUsage::default();

    assert_eq!((usage.input_tokens, usage.output_tokens), (0, 0));
    assert_eq!(usage.cache_read_input_tokens, None);
    assert_eq!(usage.cache_write_input_tokens, None);
    assert_eq!(usage.reasoning_tokens, None);
}

#[test]
fn usage_derives_totals_from_the_inclusive_input_and_output_counts() {
    let usage = usage(100, 50, Some(30), Some(20), Some(5));

    assert_eq!(usage.total_tokens(), 150);
    assert_eq!(usage.uncached_input_tokens(), 50);
}

#[test]
fn usage_treats_unreported_cache_counts_as_zero_when_deriving_the_uncached_input() {
    assert_eq!(TextUsage::new(100, 50).uncached_input_tokens(), 100);
}

#[test]
fn usage_add_sums_every_count() {
    let combined = usage(100, 50, Some(10), Some(25), Some(5)).add(&usage(50, 25, Some(5), Some(10), Some(0)));

    assert_eq!(combined, usage(150, 75, Some(15), Some(35), Some(5)));
}

#[test]
fn usage_add_keeps_a_detail_null_only_when_neither_side_reported_it() {
    let combined = usage(1, 1, Some(7), None, None).add(&usage(1, 1, None, None, Some(3)));

    assert_eq!(combined.cache_read_input_tokens, Some(7));
    assert_eq!(combined.reasoning_tokens, Some(3));
    assert_eq!(combined.cache_write_input_tokens, None);
}

#[test]
fn usage_from_array_restores_what_to_array_serialized() {
    let usage = usage(100, 50, Some(10), Some(25), None);

    assert_eq!(TextUsage::from_value(&usage.to_value()), usage);
    assert_eq!(TextUsage::from_value(&json!([])), TextUsage::default());
    assert_eq!(TextUsage::from_value(&json!({})), TextUsage::default());
}

#[test]
fn usage_to_array_serializes_every_count() {
    let usage = usage(100, 50, Some(10), Some(25), None);

    assert_eq!(
        serde_json::to_string(&usage.to_value()).unwrap(),
        r#"{"input_tokens":100,"output_tokens":50,"cache_read_input_tokens":10,"cache_write_input_tokens":25,"reasoning_tokens":null}"#
    );
    assert_eq!(serde_json::to_value(usage).unwrap(), usage.to_value());
}

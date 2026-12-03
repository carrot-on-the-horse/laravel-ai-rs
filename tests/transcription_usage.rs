//! Ported from tests/Unit/Responses/Data/TranscriptionUsageTest.php.

use laravel_ai_rs::responses::data::TextUsage;
use laravel_ai_rs::transcription::TranscriptionUsage;

#[test]
fn transcription_usage_to_array_extends_the_base_usage_array_with_the_audio_duration() {
    let usage = TranscriptionUsage::from_text(TextUsage::new(14, 8), Some(203.5));

    assert_eq!(
        serde_json::to_string(&usage).unwrap(),
        r#"{"input_tokens":14,"output_tokens":8,"cache_read_input_tokens":null,"cache_write_input_tokens":null,"reasoning_tokens":null,"audio_seconds":203.5}"#
    );
}

#[test]
fn transcription_usage_can_be_created_from_a_text_usage() {
    let text = TextUsage { input_tokens: 14, output_tokens: 8, cache_read_input_tokens: Some(4), cache_write_input_tokens: Some(2), reasoning_tokens: Some(6) };

    let usage = TranscriptionUsage::from_text(text, Some(203.5));

    assert_eq!(
        serde_json::to_string(&usage).unwrap(),
        r#"{"input_tokens":14,"output_tokens":8,"cache_read_input_tokens":4,"cache_write_input_tokens":2,"reasoning_tokens":6,"audio_seconds":203.5}"#
    );
}

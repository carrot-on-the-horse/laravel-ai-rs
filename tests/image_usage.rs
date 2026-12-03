//! Ported from tests/Unit/Responses/Data/ImageUsageTest.php.

use laravel_ai_rs::image::ImageUsage;

#[test]
fn image_usage_to_array_appends_the_image_token_counts_to_the_text_usage_counts() {
    let usage = ImageUsage {
        input_tokens: 100,
        output_tokens: 50,
        cache_read_input_tokens: Some(10),
        cache_write_input_tokens: None,
        reasoning_tokens: Some(5),
        image_input_tokens: Some(8),
        image_output_tokens: Some(40),
    };

    assert_eq!(
        serde_json::to_string(&usage).unwrap(),
        r#"{"input_tokens":100,"output_tokens":50,"cache_read_input_tokens":10,"cache_write_input_tokens":null,"reasoning_tokens":5,"image_input_tokens":8,"image_output_tokens":40}"#
    );
}

//! Ported from tests/Unit/Gateway/Bedrock/BedrockImageGatewayTest.php.
//!
//! PHP calls the gateway's protected helpers through a subclass; here they are the public
//! functions of `gateway::bedrock::image`.

use laravel_ai_rs::gateway::bedrock::image::{parse_image_response, parse_size, prepare_image_request_body};
use serde_json::{Value, json};

/// PHP's `callPrepareBody()`: the quality defaults to `standard`.
fn prepare(model: &str, prompt: &str, size: Option<&str>, quality: Option<&str>) -> Value {
    prepare_image_request_body(model, prompt, size, quality.unwrap_or("standard"))
}

fn images(model: &str, result: Value) -> Vec<(String, Option<String>)> {
    parse_image_response(model, &result).into_iter().map(|image| (image.image.clone(), image.mime.clone())).collect()
}

#[test]
fn parse_size_converts_2_3_ratio_to_portrait_dimensions() {
    assert_eq!(parse_size(Some("2:3")), (768, 1152));
}

#[test]
fn parse_size_converts_3_2_ratio_to_landscape_dimensions() {
    assert_eq!(parse_size(Some("3:2")), (1152, 768));
}

#[test]
fn parse_size_defaults_to_square_dimensions() {
    assert_eq!(parse_size(None), (1024, 1024));
    assert_eq!(parse_size(Some("1:1")), (1024, 1024));
}

#[test]
fn stability_body_uses_prompt_and_aspect_ratio() {
    assert_eq!(
        prepare("stability.sd3-5-large-v1:0", "a cat", Some("2:3"), Some("standard")),
        json!({"prompt": "a cat", "aspect_ratio": "2:3", "output_format": "png"})
    );
}

#[test]
fn stability_body_omits_aspect_ratio_when_size_is_null() {
    assert_eq!(prepare("stability.stable-image-ultra-v1:0", "a cat", None, Some("standard")), json!({"prompt": "a cat", "output_format": "png"}));
}

#[test]
fn titan_image_body_uses_text_to_image_params() {
    assert_eq!(
        prepare("amazon.titan-image-generator-v1", "a dog", Some("2:3"), Some("premium")),
        json!({
            "taskType": "TEXT_IMAGE",
            "textToImageParams": {"text": "a dog"},
            "imageGenerationConfig": {"numberOfImages": 1, "quality": "premium", "height": 1152, "width": 768, "cfgScale": 7.0},
        })
    );
}

#[test]
fn titan_image_body_defaults_quality_to_standard() {
    let body = prepare("amazon.titan-image-generator-v1", "a dog", None, None);

    assert_eq!(body["imageGenerationConfig"]["quality"], "standard");
}

#[test]
fn nova_canvas_body_uses_text_to_image_params() {
    assert_eq!(
        prepare("amazon.nova-canvas-v1:0", "a bird", Some("3:2"), Some("standard")),
        json!({
            "taskType": "TEXT_IMAGE",
            "textToImageParams": {"text": "a bird"},
            "imageGenerationConfig": {"numberOfImages": 1, "quality": "standard", "width": 1152, "height": 768},
        })
    );
}

#[test]
fn unknown_model_family_falls_back_to_plain_prompt_body() {
    assert_eq!(prepare("unknown-model", "something", Some("1:1"), Some("high")), json!({"prompt": "something"}));
}

#[test]
fn stability_response_is_parsed_from_images_array() {
    let images = images("stability.sd3-5-large-v1:0", json!({"images": ["sd-image-1", "sd-image-2"]}));

    assert_eq!(images.len(), 2);
    assert_eq!(images[0], ("sd-image-1".into(), Some("image/png".into())));
    assert_eq!(images[1].0, "sd-image-2");
}

#[test]
fn titan_response_is_parsed_from_images_array() {
    let images = images("amazon.titan-image-generator-v1", json!({"images": ["titan-image-1", "titan-image-2"]}));

    assert_eq!(images.len(), 2);
    assert_eq!(images[0], ("titan-image-1".into(), Some("image/png".into())));
}

#[test]
fn nova_canvas_response_is_parsed_from_images_array() {
    let images = images("amazon.nova-canvas-v1:0", json!({"images": ["nova-image-1"]}));

    assert_eq!(images.len(), 1);
    assert_eq!(images[0].0, "nova-image-1");
}

#[test]
fn unknown_model_family_returns_empty_collection() {
    assert!(images("unknown-model", json!({"artifacts": [{"base64": "ignored"}], "images": ["ignored"]})).is_empty());
}

#[test]
fn missing_images_key_yields_empty_collection() {
    assert!(images("stability.sd3-5-large-v1:0", json!({})).is_empty());
    assert!(images("amazon.titan-image-v1", json!({})).is_empty());
    assert!(images("amazon.nova-canvas-v1", json!({})).is_empty());
}

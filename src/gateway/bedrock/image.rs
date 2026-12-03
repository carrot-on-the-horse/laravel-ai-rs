//! PHP's `BedrockImageGateway` request bodies and responses, per model family.

use serde_json::{Value, json};

use crate::image::GeneratedImage;

/// The model families with a known request and response shape.
const FAMILIES: [&str; 3] = ["stability.", "amazon.titan-image", "amazon.nova-canvas"];

/// PHP's `parseSize()`: the width and height of an aspect ratio, square by default.
pub fn parse_size(size: Option<&str>) -> (u32, u32) {
    match size {
        Some("2:3") => (768, 1152),
        Some("3:2") => (1152, 768),
        _ => (1024, 1024),
    }
}

/// PHP's `prepareImageRequestBody()`.
pub fn prepare_image_request_body(model: &str, prompt: &str, size: Option<&str>, quality: &str) -> Value {
    let (width, height) = parse_size(size);
    if model.starts_with("stability.") {
        let mut body = json!({"prompt": prompt, "output_format": "png"});
        if let Some(size) = size.filter(|s| matches!(*s, "1:1" | "2:3" | "3:2")) {
            body["aspect_ratio"] = size.into();
        }
        body
    } else if model.starts_with("amazon.titan-image") {
        json!({
            "taskType": "TEXT_IMAGE",
            "textToImageParams": {"text": prompt},
            "imageGenerationConfig": {"numberOfImages": 1, "quality": quality, "height": height, "width": width, "cfgScale": 7.0},
        })
    } else if model.starts_with("amazon.nova-canvas") {
        json!({
            "taskType": "TEXT_IMAGE",
            "textToImageParams": {"text": prompt},
            "imageGenerationConfig": {"numberOfImages": 1, "quality": quality, "width": width, "height": height},
        })
    } else {
        json!({"prompt": prompt})
    }
}

/// PHP's `parseImageResponse()`: the base64 PNGs of a known model family.
pub fn parse_image_response(model: &str, result: &Value) -> Vec<GeneratedImage> {
    if !FAMILIES.iter().any(|prefix| model.starts_with(prefix)) {
        return Vec::new();
    }
    result
        .get("images")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|image| GeneratedImage::new(image.as_str().unwrap_or_default(), Some("image/png")))
        .collect()
}

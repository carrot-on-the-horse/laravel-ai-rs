//! Ported from tests/Unit/Responses/Data/GeneratedImageTest.php.
//!
//! PHP's `toArray()` and `jsonSerialize()` are the image's serde serialization here.

use laravel_ai_rs::image::GeneratedImage;
use serde_json::json;

#[test]
fn generated_image_stores_base64_encoded_image() {
    let image = GeneratedImage::new("SGVsbG8gV29ybGQ=", Some("image/png"));

    assert_eq!(image.image, "SGVsbG8gV29ybGQ=");
    assert_eq!(image.mime.as_deref(), Some("image/png"));
}

#[test]
fn generated_image_accepts_null_mime_type() {
    let image = GeneratedImage::new("YmFzZTY0IGRhdGE=", None);

    assert_eq!(image.image, "YmFzZTY0IGRhdGE=");
    assert_eq!(image.mime, None);
}

#[test]
fn generated_image_content_decodes_base64_to_string() {
    assert_eq!(GeneratedImage::new("SGVsbG8gV29ybGQ=", None).content(), b"Hello World");
}

#[test]
fn generated_image_to_array_includes_image_and_mime() {
    let array = serde_json::to_value(GeneratedImage::new("dGVzdCBpbWFnZQ==", Some("image/jpeg"))).unwrap();

    assert_eq!(array, json!({"image": "dGVzdCBpbWFnZQ==", "mime": "image/jpeg"}));
}

#[test]
fn generated_image_json_serialize_returns_to_array() {
    let json: serde_json::Value = serde_json::from_str(&serde_json::to_string(&GeneratedImage::new("ZGF0YQ==", Some("image/webp"))).unwrap()).unwrap();

    assert_eq!(json["image"], "ZGF0YQ==");
    assert_eq!(json["mime"], "image/webp");
}

#[test]
fn generated_image_to_string_returns_decoded_content() {
    assert_eq!(GeneratedImage::new("VGVzdA==", None).to_string(), "Test");
}

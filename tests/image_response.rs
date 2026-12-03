//! Ported from tests/Unit/Responses/ImageResponseTest.php.
//!
//! PHP's `toHtml()` alt text defaults to empty; Rust's `to_html()` takes it, and returns the
//! missing-image error as a result.

use laravel_ai_rs::Error;
use laravel_ai_rs::image::{GeneratedImage, ImageResponse, ImageUsage};
use laravel_ai_rs::responses::data::Meta;

fn response(images: Vec<GeneratedImage>) -> ImageResponse {
    ImageResponse::new(images, ImageUsage::default(), Meta::new("openai", "gpt-image-1"))
}

#[test]
fn mime_falls_back_to_image_png_when_no_mime_type_is_set() {
    assert_eq!(GeneratedImage::new("aGVsbG8=", None).mime(), "image/png");
    assert_eq!(GeneratedImage::new("aGVsbG8=", Some("image/webp")).mime(), "image/webp");
}

#[test]
fn tohtml_renders_an_img_tag_with_the_image_mime_type() {
    let response = response(vec![GeneratedImage::new("aGVsbG8=", Some("image/jpeg"))]);

    assert_eq!(response.to_html("").unwrap(), r#"<img src="data:image/jpeg;base64,aGVsbG8=" alt="" />"#);
}

#[test]
fn tohtml_falls_back_to_image_png_when_the_image_has_no_mime_type() {
    let response = response(vec![GeneratedImage::new("aGVsbG8=", None)]);

    assert_eq!(response.to_html("").unwrap(), r#"<img src="data:image/png;base64,aGVsbG8=" alt="" />"#);
}

#[test]
fn tohtml_escapes_the_image_attributes() {
    let response = response(vec![GeneratedImage::new(r#"aGVsbG8=" onload="alert(2)"#, Some(r#"image/png" onerror="alert(1)"#))]);

    assert_eq!(
        response.to_html(r#""><script>alert(1)</script>"#).unwrap(),
        r#"<img src="data:image/png&quot; onerror=&quot;alert(1);base64,aGVsbG8=&quot; onload=&quot;alert(2)" alt="&quot;&gt;&lt;script&gt;alert(1)&lt;/script&gt;" />"#
    );
}

#[test]
fn firstimage_throws_when_the_response_contains_no_images() {
    match response(Vec::new()).first_image() {
        Err(Error::Runtime(message)) => assert_eq!(message, "The image response does not contain any images."),
        other => panic!("expected a RuntimeException, got {other:?}"),
    }
}

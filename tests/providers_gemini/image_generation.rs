//! Ported from tests/Feature/Providers/Gemini/ImageGenerationTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::files::Image as ImageFile;
use laravel_ai_rs::image::{Image, ImageResponse, PendingImageGeneration};
use laravel_ai_rs::Error;
use serde_json::{Value, json};

use crate::common::gemini::{self, body};

const HOST: &str = "generativelanguage.googleapis.com/*";
const MODEL: &str = "gemini-3.1-flash-image-preview";

fn app() -> Application {
    gemini::app_with(|settings| {
        settings.insert("key".into(), "test-key".into());
    })
}

fn base64(bytes: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// `fakeGeminiImageInteraction()`.
fn interaction(steps: Value, usage: Option<Value>) -> FakeResponse {
    let mut data = json!({"id": "int_image", "status": "completed", "steps": steps});
    if let Some(usage) = usage {
        data["usage"] = usage;
    }
    client::response().json(data)
}

/// `geminiImageBlock()`.
fn image_block(mime: &str) -> Value {
    json!({"type": "image", "mime_type": mime, "data": base64("fake-image")})
}

/// `fakeGeminiImageResponse()`.
fn image_response(mime: &str) -> FakeResponse {
    interaction(json!([{"type": "model_output", "content": [image_block(mime)]}]), None)
}

async fn generate(pending: PendingImageGeneration) -> Result<ImageResponse, Error> {
    pending.provider("gemini").model(MODEL).generate().await
}

/// Generates against a default image response and returns the sent body.
async fn sent_body(pending: PendingImageGeneration) -> Value {
    let http = client::fake().with(HOST, image_response("image/png"));
    generate(pending).await.unwrap();
    body(&http.sent()[0])
}

#[laravel::test(app = app)]
async fn image_request_posts_the_prompt_to_the_interactions_endpoint(_app: Application) {
    let http = client::fake().with(HOST, image_response("image/png"));

    generate(Image::of("A red apple")).await.unwrap();

    let sent = http.sent();
    assert!(sent[0].url().ends_with("/interactions"));
    let data = body(&sent[0]);
    assert_eq!(data["model"], MODEL);
    assert_eq!(data["store"], false);
    assert_eq!(data["input"][0]["type"], "text");
    assert_eq!(data["input"][0]["text"], "A red apple");
}

#[laravel::test(app = app)]
async fn image_request_asks_for_an_image_response_format(_app: Application) {
    assert_eq!(sent_body(Image::of("A red apple")).await["response_format"]["type"], "image");
}

#[laravel::test(app = app)]
async fn image_request_includes_default_image_size_when_quality_not_specified(_app: Application) {
    assert_eq!(sent_body(Image::of("A red apple")).await["response_format"]["image_size"], "1K");
}

#[laravel::test(app = app)]
async fn image_request_maps_quality_to_image_size(app: Application) {
    for (quality, expected) in [("low", "1K"), ("medium", "2K"), ("high", "4K")] {
        app.scope(async || {
            assert_eq!(sent_body(Image::of("A red apple").quality(quality)).await["response_format"]["image_size"], expected, "{quality}");
        })
        .await;
    }
}

#[laravel::test(app = app)]
async fn image_request_maps_size_to_aspect_ratio(_app: Application) {
    assert_eq!(sent_body(Image::of("A red apple").square()).await["response_format"]["aspect_ratio"], "1:1");
}

#[laravel::test(app = app)]
async fn image_request_does_not_include_aspect_ratio_when_size_not_specified(_app: Application) {
    assert!(sent_body(Image::of("A red apple")).await["response_format"].get("aspect_ratio").is_none());
}

#[laravel::test(app = app)]
async fn image_attachment_is_appended_to_the_input_blocks(_app: Application) {
    let attachment = ImageFile::from_base64(base64("ref-image"), Some("image/jpeg"));

    let data = sent_body(Image::of("A red apple").attachments([attachment])).await;

    let input = data["input"].as_array().unwrap();
    assert_eq!(input.len(), 2);
    assert_eq!(input[0]["text"], "A red apple");
    assert_eq!(input[1]["type"], "image");
    assert_eq!(input[1]["mime_type"], "image/jpeg");
}

fn text_then_image() -> FakeResponse {
    interaction(json!([{"type": "model_output", "content": [{"type": "text", "text": "Here is your image:"}, image_block("image/png")]}]), None)
}

#[laravel::test(app = app)]
async fn only_image_blocks_are_returned_when_the_response_mixes_text_and_images(_app: Application) {
    let _http = client::fake().with(HOST, text_then_image());

    let response = generate(Image::of("A red apple")).await.unwrap();

    assert_eq!(response.len(), 1);
    assert_eq!(response.images[0].mime.as_deref(), Some("image/png"));
}

#[laravel::test(app = app)]
async fn first_image_works_when_the_response_leads_with_a_text_block(_app: Application) {
    let _http = client::fake().with(HOST, text_then_image());

    let response = generate(Image::of("A red apple")).await.unwrap();

    let image = response.first_image().unwrap();
    assert_eq!(image.mime.as_deref(), Some("image/png"));
    assert_eq!(image.image, base64("fake-image"));
    assert_eq!(image.content(), b"fake-image");
}

#[laravel::test(app = app)]
async fn images_interleaved_across_several_steps_are_all_collected(_app: Application) {
    let _http = client::fake().with(
        HOST,
        interaction(
            json!([
                {"type": "model_output", "content": [image_block("image/png")]},
                {"type": "model_output", "content": [image_block("image/jpeg")]},
            ]),
            None,
        ),
    );

    let response = generate(Image::of("Two apples")).await.unwrap();

    assert_eq!(response.len(), 2);
    assert_eq!(response.images[1].mime.as_deref(), Some("image/jpeg"));
}

#[laravel::test(app = app)]
async fn image_response_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with(HOST, image_response("image/png"));

    let response = generate(Image::of("A red apple")).await.unwrap();

    assert_eq!(response.len(), 1);
    assert_eq!(response.images[0].image, base64("fake-image"));
    assert_eq!(response.images[0].mime.as_deref(), Some("image/png"));
    assert_eq!(response.meta.provider.as_deref(), Some("gemini"));
}

#[laravel::test(app = app)]
async fn request_sends_x_goog_api_key_header(_app: Application) {
    let http = client::fake().with(HOST, image_response("image/png"));

    generate(Image::of("A red apple")).await.unwrap();

    assert_eq!(http.sent()[0].header("x-goog-api-key"), Some("test-key"));
}

#[laravel::test(app = app)]
async fn image_response_includes_usage_when_returned(_app: Application) {
    let _http = client::fake().with(
        HOST,
        interaction(
            json!([{"type": "model_output", "content": [image_block("image/png")]}]),
            Some(json!({"total_input_tokens": 12, "total_output_tokens": 1290, "total_tokens": 1302})),
        ),
    );

    let response = generate(Image::of("A red apple")).await.unwrap();

    assert_eq!(response.usage.input_tokens, 12);
    assert_eq!(response.usage.output_tokens, 1290);
}

#[laravel::test(app = app)]
async fn image_response_defaults_to_zero_usage_when_usage_is_absent(_app: Application) {
    let _http = client::fake().with(HOST, image_response("image/png"));

    let response = generate(Image::of("A red apple")).await.unwrap();

    assert_eq!(response.usage.input_tokens, 0);
    assert_eq!(response.usage.output_tokens, 0);
}

async fn generate_with_error(error: Value, status: u16) -> Error {
    let _http = client::fake().with(HOST, client::response().status(status).json(json!({"error": error})));
    generate(Image::of("A red apple")).await.unwrap_err()
}

#[laravel::test(app = app)]
async fn image_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = generate_with_error(json!({"code": 429, "message": "Resource has been exhausted", "status": "RESOURCE_EXHAUSTED"}), 429).await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn image_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error =
        generate_with_error(json!({"code": 503, "message": "The model is overloaded. Please try again later.", "status": "UNAVAILABLE"}), 503).await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn image_http_error_response_throws_request_exception(_app: Application) {
    let error = generate_with_error(json!({"code": 400, "message": "Invalid value at prompt", "status": "INVALID_ARGUMENT"}), 400).await;

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn image_response_is_empty_when_the_interaction_returns_no_steps(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::response().json(json!({
            "id": "int_blocked",
            "status": "failed",
            "steps": [],
            "errors": [{"code": "BLOCKED_SAFETY", "message": "Blocked for safety reasons."}],
        })),
    );

    let response = generate(Image::of("A red apple")).await.unwrap();

    assert!(response.is_empty());
}

#[laravel::test(app = app)]
async fn image_response_is_empty_when_the_step_carries_no_content(_app: Application) {
    let _http = client::fake().with(HOST, interaction(json!([{"type": "model_output"}]), None));

    let response = generate(Image::of("A red apple")).await.unwrap();

    assert!(response.is_empty());
}

#[laravel::test(app = app)]
async fn a_response_format_provider_option_is_merged_beneath_the_core_format(_app: Application) {
    let data =
        sent_body(Image::of("A red apple").with_provider_options(json!({"response_format": {"mime_type": "image/jpeg", "type": "text"}}))).await;

    assert_eq!(data["response_format"]["mime_type"], "image/jpeg");
    assert_eq!(data["response_format"]["type"], "image");
}

#[laravel::test(app = app)]
async fn image_response_reports_the_image_modality_token_counts(_app: Application) {
    let _http = client::fake().with(
        HOST,
        interaction(
            json!([{"type": "model_output", "content": [image_block("image/png")]}]),
            Some(json!({
                "total_input_tokens": 270,
                "total_output_tokens": 1290,
                "total_tokens": 1560,
                "input_tokens_by_modality": [{"modality": "TEXT", "tokens": 12}, {"modality": "IMAGE", "tokens": 258}],
                "output_tokens_by_modality": [{"modality": "IMAGE", "tokens": 1290}],
            })),
        ),
    );

    let response = generate(Image::of("A red apple")).await.unwrap();

    assert_eq!(response.usage.image_input_tokens, Some(258));
    assert_eq!(response.usage.image_output_tokens, Some(1290));
}

#[laravel::test(app = app)]
async fn image_response_leaves_the_image_modality_counts_null_when_no_details_are_returned(_app: Application) {
    let _http = client::fake().with(HOST, image_response("image/png"));

    let response = generate(Image::of("A red apple")).await.unwrap();

    assert_eq!(response.usage.image_input_tokens, None);
    assert_eq!(response.usage.image_output_tokens, None);
}

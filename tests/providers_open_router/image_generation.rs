//! Ported from tests/Feature/Providers/OpenRouter/ImageGenerationTest.php.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::files::Image as ImageFile;
use laravel_ai_rs::image::PendingImageGeneration;
use laravel_ai_rs::{Error, Image};
use serde_json::{Value, json};

use crate::helpers::{self, HOST, body};

const GEMINI: &str = "google/gemini-2.5-flash-image";

/// `fakeOpenRouterImageResponse()`.
fn image_response(mime: &str, content: &str) -> FakeResponse {
    client::response().json(json!({
        "created": 1748372400,
        "data": [{"b64_json": STANDARD.encode(content), "media_type": mime}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 20, "cost": 0.04},
    }))
}

async fn sent(pending: PendingImageGeneration) -> Request {
    let http = client::fake().with(HOST, image_response("image/png", "fake-image"));
    pending.provider("openrouter").generate().await.unwrap();
    http.sent().remove(0)
}

async fn image_error(response: Value, status: u16) -> Error {
    let _http = client::fake().with(HOST, client::response().status(status).json(response));
    Image::of("A blue circle").provider("openrouter").model(GEMINI).generate().await.unwrap_err()
}

#[laravel::test(app = helpers::app)]
async fn the_raw_http_response_exposes_provider_specific_image_usage(_app: Application) {
    let _http = client::fake().with(HOST, image_response("image/png", "fake-image"));

    let response = Image::of("A blue circle").provider("openrouter").model("black-forest-labs/flux.2-pro").generate().await.unwrap();

    assert_eq!(response.raw.as_ref().unwrap().json()["usage"]["cost"], 0.04);
}

#[laravel::test(app = helpers::app)]
async fn image_request_is_sent_to_the_images_endpoint_with_model_and_prompt(_app: Application) {
    let request = sent(Image::of("A blue circle").model("black-forest-labs/flux.2-pro")).await;

    assert_eq!(request.url(), "https://openrouter.ai/api/v1/images");
    assert_eq!(body(&request), json!({"model": "black-forest-labs/flux.2-pro", "prompt": "A blue circle"}));
}

#[laravel::test(app = helpers::app)]
async fn image_request_maps_size_to_aspect_ratio(_app: Application) {
    assert_eq!(body(&sent(Image::of("A sunset").landscape().model(GEMINI)).await)["aspect_ratio"], "3:2");
}

#[laravel::test(app = helpers::app)]
async fn image_request_maps_quality_to_resolution(_app: Application) {
    for (quality, resolution) in [("low", "1K"), ("medium", "2K"), ("high", "4K")] {
        assert_eq!(body(&sent(Image::of("A sunset").quality(quality).model(GEMINI)).await)["resolution"], resolution, "{quality}");
    }
}

#[laravel::test(app = helpers::app)]
async fn image_config_provider_options_are_sent_as_top_level_image_fields(_app: Application) {
    let request = sent(
        Image::of("A sunset").with_provider_options(json!({"image_config": {"aspect_ratio": "21:9", "image_size": "2K"}})).model(GEMINI),
    )
    .await;

    assert_eq!(body(&request), json!({"aspect_ratio": "21:9", "resolution": "2K", "model": GEMINI, "prompt": "A sunset"}));
}

#[laravel::test(app = helpers::app)]
async fn image_size_and_quality_take_precedence_over_image_config_provider_options(_app: Application) {
    let request = sent(
        Image::of("A sunset")
            .landscape()
            .quality("high")
            .with_provider_options(json!({"image_config": {"aspect_ratio": "21:9", "image_size": "1K"}}))
            .model(GEMINI),
    )
    .await;

    let body = body(&request);
    assert_eq!(body["aspect_ratio"], "3:2");
    assert_eq!(body["resolution"], "4K");
}

#[laravel::test(app = helpers::app)]
async fn image_response_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with(HOST, image_response("image/webp", "fake-image"));

    let response = Image::of("A blue circle").provider("openrouter").model(GEMINI).generate().await.unwrap();

    assert_eq!(response.images.len(), 1);
    assert_eq!(response.images[0].image, STANDARD.encode("fake-image"));
    assert_eq!(response.images[0].mime(), "image/webp");
    assert_eq!(response.meta.provider.as_deref(), Some("openrouter"));
    assert_eq!(response.meta.model.as_deref(), Some(GEMINI));
}

#[laravel::test(app = helpers::app)]
async fn usage_tokens_are_parsed_from_response(_app: Application) {
    let _http = client::fake().with(HOST, image_response("image/png", "fake-image"));

    let response = Image::of("A blue circle").provider("openrouter").model(GEMINI).generate().await.unwrap();

    assert_eq!(response.usage.input_tokens, 10);
    assert_eq!(response.usage.output_tokens, 20);
}

#[laravel::test(app = helpers::app)]
async fn multiple_images_in_response_are_all_returned(_app: Application) {
    let _http = client::fake().with(
        HOST,
        client::response().json(json!({"data": [
            {"b64_json": STANDARD.encode("first"), "media_type": "image/jpeg"},
            {"b64_json": STANDARD.encode("second")},
        ]})),
    );

    let response = Image::of("Two images").provider("openrouter").model(GEMINI).generate().await.unwrap();

    assert_eq!(response.images.len(), 2);
    assert_eq!(response.images[0].image, STANDARD.encode("first"));
    assert_eq!(response.images[0].mime(), "image/jpeg");
    assert_eq!(response.images[1].image, STANDARD.encode("second"));
    assert_eq!(response.images[1].mime(), "image/png");
}

#[laravel::test(app = helpers::app)]
async fn empty_images_collection_returned_when_response_contains_no_images(_app: Application) {
    let _http = client::fake().with(HOST, client::response().json(json!({"data": []})));

    let response = Image::of("A prompt").provider("openrouter").model(GEMINI).generate().await.unwrap();

    assert!(response.images.is_empty());
}

#[laravel::test(app = helpers::app)]
async fn attachments_are_sent_as_input_references(_app: Application) {
    let request = sent(
        Image::of("Edit these images")
            .attachments([
                ImageFile::from_base64(STANDARD.encode("source-image"), Some("image/jpeg")),
                ImageFile::from_url("https://example.com/photo.jpg").with_mime_type("image/jpeg"),
            ])
            .model(GEMINI),
    )
    .await;

    assert_eq!(
        body(&request)["input_references"],
        json!([
            {"type": "image_url", "image_url": {"url": format!("data:image/jpeg;base64,{}", STANDARD.encode("source-image"))}},
            {"type": "image_url", "image_url": {"url": "https://example.com/photo.jpg"}},
        ])
    );
}

#[laravel::test(app = helpers::app)]
async fn request_sends_bearer_token_authorization(_app: Application) {
    assert_eq!(sent(Image::of("A blue circle").model(GEMINI)).await.header("Authorization"), Some("Bearer test-key"));
}

#[laravel::test(app = helpers::app)]
async fn image_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = image_error(json!({"error": {"type": "rate_limit_error", "message": "Rate limit exceeded"}}), 429).await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn image_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = image_error(json!({"error": {"type": "server_error", "message": "The server is currently overloaded. Please try again later."}}), 503).await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn image_http_error_response_throws_request_exception(_app: Application) {
    let error = image_error(json!({"error": {"type": "invalid_request_error", "message": "Invalid model"}}), 400).await;

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn falsy_provider_options_are_not_filtered_out_of_the_image_request(_app: Application) {
    let request = sent(Image::of("A blue circle").with_provider_options(json!({"stream": false})).model(GEMINI)).await;

    assert_eq!(body(&request)["stream"], false);
}

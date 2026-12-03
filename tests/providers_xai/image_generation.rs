//! Ported from tests/Feature/Providers/Xai/ImageGenerationTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::image::{Image, ImageResponse, PendingImageGeneration};
use laravel_ai_rs::Error;
use serde_json::{Value, json};

use crate::helpers::{self, HOST, body};

fn base64(bytes: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// `fakeXaiImageResponse()`.
fn image_response() -> FakeResponse {
    client::response().json(json!({"data": [{"b64_json": base64("fake-image")}]}))
}

async fn generate(pending: PendingImageGeneration) -> Result<ImageResponse, Error> {
    pending.provider("xai").model("grok-imagine-image").generate().await
}

async fn sent_body(pending: PendingImageGeneration) -> Value {
    let http = client::fake().with("*", image_response());
    generate(pending).await.unwrap();
    body(&http.sent()[0])
}

async fn fails_with(response: Value, status: u16) -> Error {
    let _http = client::fake().with(HOST, client::response().status(status).json(response));
    generate(Image::of("A red apple")).await.expect_err("the generation should fail")
}

#[laravel::test(app = helpers::app)]
async fn image_request_includes_model_prompt_and_b64_json_response_format(_app: Application) {
    let data = sent_body(Image::of("A red apple")).await;

    assert_eq!(data["model"], "grok-imagine-image");
    assert_eq!(data["prompt"], "A red apple");
    assert_eq!(data["response_format"], "b64_json");
    assert!(data.get("size").is_none());
    assert!(data.get("quality").is_none());
}

#[laravel::test(app = helpers::app)]
async fn omits_size_when_provided_because_xai_does_not_support_it(_app: Application) {
    assert!(sent_body(Image::of("A red apple").square()).await.get("size").is_none());
}

#[laravel::test(app = helpers::app)]
async fn omits_quality_when_provided_because_xai_does_not_support_it(_app: Application) {
    assert!(sent_body(Image::of("A red apple").quality("high")).await.get("quality").is_none());
}

#[laravel::test(app = helpers::app)]
async fn image_response_is_correctly_parsed(_app: Application) {
    let _http = client::fake().with("*", image_response());

    let response = generate(Image::of("A red apple")).await.unwrap();

    assert_eq!(response.images.len(), 1);
    assert_eq!(response.images[0].image, base64("fake-image"));
    assert_eq!(response.images[0].mime.as_deref(), Some("image/jpeg"));
    assert_eq!(response.meta.provider.as_deref(), Some("xai"));
}

#[laravel::test(app = helpers::app)]
async fn all_generated_images_are_returned_when_n_is_greater_than_one(_app: Application) {
    let http = client::fake().with("*", client::response().json(json!({"data": [{"b64_json": base64("image-1")}, {"b64_json": base64("image-2")}]})));

    let response = generate(Image::of("A red apple").with_provider_options(json!({"n": 2}))).await.unwrap();

    assert_eq!(response.images.len(), 2);
    assert_eq!(response.images[0].image, base64("image-1"));
    assert_eq!(response.images[1].image, base64("image-2"));
    http.assert_sent(|request| body(request)["n"] == 2);
}

#[laravel::test(app = helpers::app)]
async fn request_sends_bearer_token_authorization(_app: Application) {
    let http = client::fake().with("*", image_response());

    generate(Image::of("A red apple")).await.unwrap();

    http.assert_sent(|request| request.header("Authorization") == Some("Bearer test-key"));
}

#[laravel::test(app = helpers::app)]
async fn image_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = fails_with(json!({"error": {"type": "rate_limit_error", "message": "Rate limit exceeded"}}), 429).await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn image_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error =
        fails_with(json!({"error": {"type": "server_error", "message": "The server is currently overloaded. Please try again later."}}), 503).await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn image_http_error_response_throws_request_exception(_app: Application) {
    let error = fails_with(json!({"error": {"type": "invalid_request_error", "message": "Invalid model"}}), 400).await;

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn image_rejected_api_key_hints_at_the_key(_app: Application) {
    let error = fails_with(
        json!({"code": "invalid-argument", "error": "Incorrect API key provided. You can obtain an API key from https://console.x.ai."}),
        400,
    )
    .await;

    assert!(matches!(error, Error::InvalidApiKey { .. }), "{error:?}");
    assert!(error.to_string().contains("Missing or invalid API key for AI provider [xai]."), "{error}");
}

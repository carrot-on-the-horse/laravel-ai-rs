//! Ported from tests/Feature/Providers/OpenAi/ImageGenerationTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::image::{Image, ImageResponse, PendingImageGeneration};
use laravel_ai_rs::Error;
use serde_json::{Value, json};

use crate::common::openai::{self, body};

fn base64(bytes: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// `fakeOpenAiImageResponse()`.
fn image_response() -> FakeResponse {
    client::response().json(json!({"data": [{"b64_json": base64("fake-image")}]}))
}

async fn generate(pending: PendingImageGeneration, model: &str) -> Result<ImageResponse, Error> {
    pending.provider("openai").model(model).generate().await
}

async fn sent_body(pending: PendingImageGeneration, model: &str) -> Value {
    let http = client::fake().with("*", image_response());
    generate(pending, model).await.unwrap();
    body(&http.sent()[0])
}

async fn with_usage(usage: Value, model: &str) -> ImageResponse {
    let _http = client::fake().with("*", client::response().json(json!({"data": [{"b64_json": base64("fake-image")}], "usage": usage})));
    generate(Image::of("A red apple"), model).await.unwrap()
}

#[laravel::test(app = openai::app)]
async fn the_raw_http_response_is_exposed_on_the_image_response(_app: Application) {
    let _http = client::fake().with("*", image_response());

    let response = generate(Image::of("A red apple"), "gpt-image-1").await.unwrap();

    let raw: Value = serde_json::from_str(&response.raw.expect("a raw response").body).unwrap();
    assert_eq!(raw["data"][0]["b64_json"], base64("fake-image"));
}

#[laravel::test(app = openai::app)]
async fn image_request_does_not_include_quality_when_not_specified(_app: Application) {
    let data = sent_body(Image::of("A red apple"), "dall-e-2").await;

    assert_eq!(data["model"], "dall-e-2");
    assert!(data.get("quality").is_none());
}

#[laravel::test(app = openai::app)]
async fn image_request_does_not_include_moderation_for_non_gpt_image_models(_app: Application) {
    let data = sent_body(Image::of("A red apple"), "dall-e-3").await;

    assert_eq!(data["model"], "dall-e-3");
    assert!(data.get("moderation").is_none());
}

#[laravel::test(app = openai::app)]
async fn image_request_includes_moderation_low_for_gpt_image_models(_app: Application) {
    let data = sent_body(Image::of("A red apple"), "gpt-image-1").await;

    assert_eq!(data["model"], "gpt-image-1");
    assert_eq!(data["moderation"], "low");
}

#[laravel::test(app = openai::app)]
async fn image_request_moderation_can_be_set_through_provider_options_for_gpt_image_models(_app: Application) {
    let data = sent_body(Image::of("A red apple").with_provider_options(json!({"moderation": "auto"})), "gpt-image-1").await;

    assert_eq!(data["model"], "gpt-image-1");
    assert_eq!(data["moderation"], "auto");
}

#[laravel::test(app = openai::app)]
async fn image_request_includes_quality_when_explicitly_specified(_app: Application) {
    let data = sent_body(Image::of("A red apple").quality("high"), "dall-e-3").await;

    assert_eq!(data["quality"], "high");
    assert!(data.get("moderation").is_none());
}

#[laravel::test(app = openai::app)]
async fn image_request_includes_size_when_specified(_app: Application) {
    assert_eq!(sent_body(Image::of("A red apple").square(), "gpt-image-1").await["size"], "1024x1024");
}

#[laravel::test(app = openai::app)]
async fn image_request_does_not_include_size_when_not_specified(_app: Application) {
    assert!(sent_body(Image::of("A red apple"), "gpt-image-1").await.get("size").is_none());
}

#[laravel::test(app = openai::app)]
async fn image_response_includes_usage_tokens_when_returned_by_gpt_image(_app: Application) {
    let response = with_usage(
        json!({"input_tokens": 41, "output_tokens": 1024, "input_tokens_details": {"text_tokens": 41, "image_tokens": 0}}),
        "gpt-image-1",
    )
    .await;

    assert_eq!(response.usage.input_tokens, 41);
    assert_eq!(response.usage.output_tokens, 1024);
}

#[laravel::test(app = openai::app)]
async fn image_response_reports_cached_tokens_within_the_input_tokens(_app: Application) {
    let response = with_usage(
        json!({"input_tokens": 100, "output_tokens": 1024, "input_tokens_details": {"cached_tokens": 30, "text_tokens": 70}}),
        "gpt-image-1",
    )
    .await;

    assert_eq!(response.usage.input_tokens, 100);
    assert_eq!(response.usage.cache_read_input_tokens, Some(30));
    assert_eq!(response.usage.output_tokens, 1024);
}

#[laravel::test(app = openai::app)]
async fn image_response_defaults_to_zero_usage_when_not_returned_by_dalle(_app: Application) {
    let _http = client::fake().with("*", image_response());

    let response = generate(Image::of("A red apple"), "dall-e-3").await.unwrap();

    assert_eq!(response.usage.input_tokens, 0);
    assert_eq!(response.usage.output_tokens, 0);
}

#[laravel::test(app = openai::app)]
async fn image_generation_request_adds_response_format_b64_json_for_dall_e_models(_app: Application) {
    assert_eq!(sent_body(Image::of("A red apple"), "dall-e-3").await["response_format"], "b64_json");
}

#[laravel::test(app = openai::app)]
async fn image_generation_request_omits_response_format_for_gpt_image_models(_app: Application) {
    assert!(sent_body(Image::of("A red apple"), "gpt-image-1").await.get("response_format").is_none());
}

async fn generate_with_error(kind: &str, message: &str, status: u16) -> Error {
    let _http = client::fake().with("api.openai.com/*", client::response().status(status).json(json!({"error": {"type": kind, "message": message}})));
    generate(Image::of("A red apple"), "gpt-image-1").await.unwrap_err()
}

#[laravel::test(app = openai::app)]
async fn image_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = generate_with_error("rate_limit_error", "Rate limit exceeded", 429).await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = openai::app)]
async fn image_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = generate_with_error("server_error", "The server is currently overloaded. Please try again later.", 503).await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = openai::app)]
async fn image_http_error_response_throws_request_exception(_app: Application) {
    let error = generate_with_error("invalid_request_error", "Invalid model", 400).await;

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

#[laravel::test(app = openai::app)]
async fn image_response_reports_the_image_token_details_returned_by_gpt_image(_app: Application) {
    let response = with_usage(
        json!({
            "input_tokens": 187,
            "output_tokens": 1481,
            "input_tokens_details": {"text_tokens": 41, "image_tokens": 146},
            "output_tokens_details": {"text_tokens": 209, "image_tokens": 1272},
        }),
        "gpt-image-1",
    )
    .await;

    assert_eq!(response.usage.image_input_tokens, Some(146));
    assert_eq!(response.usage.image_output_tokens, Some(1272));
}

#[laravel::test(app = openai::app)]
async fn image_response_leaves_the_image_token_details_null_when_dalle_omits_them(_app: Application) {
    let _http = client::fake().with("*", image_response());

    let response = generate(Image::of("A red apple"), "dall-e-3").await.unwrap();

    assert_eq!(response.usage.image_input_tokens, None);
    assert_eq!(response.usage.image_output_tokens, None);
}

#[laravel::test(app = openai::app)]
async fn chatgpt_image_models_are_generated_as_gpt_image_models(_app: Application) {
    let data = sent_body(Image::of("A red apple"), "chatgpt-image-latest").await;

    assert_eq!(data["moderation"], "low");
    assert!(data.get("response_format").is_none());
}

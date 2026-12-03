//! Ported from tests/Feature/Providers/AzureOpenAi/ImageGenerationTest.php.

use laravel::http::client::{self, FakeResponse};
use laravel::testing::prelude::*;
use laravel_ai_rs::files::Image as ImageFile;
use laravel_ai_rs::image::{Image, ImageResponse, PendingImageGeneration};
use laravel_ai_rs::Error;
use serde_json::{Value, json};

use crate::helpers::{self, PROVIDER, body};

const HOST: &str = "test-resource.openai.azure.com/*";

fn app() -> Application {
    helpers::app_with(|settings| {
        settings.insert("url".into(), "https://test-resource.openai.azure.com".into());
    })
}

fn no_image_deployment_app() -> Application {
    helpers::app_with(|settings| {
        settings.insert("url".into(), "https://test-resource.openai.azure.com".into());
        settings.insert("image_deployment".into(), Value::Null);
    })
}

fn base64(bytes: &str) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// `fakeAzureImageResponse()`.
fn image_response() -> FakeResponse {
    client::response().json(json!({"data": [{"b64_json": base64("fake-image")}]}))
}

async fn generate(pending: PendingImageGeneration) -> Result<ImageResponse, Error> {
    pending.provider(PROVIDER).model("gpt-image-1").generate().await
}

async fn sent_body(pending: PendingImageGeneration) -> Value {
    let http = client::fake().with("*", image_response());
    generate(pending).await.unwrap();
    body(&http.sent()[0])
}

async fn respond(usage: Value) -> ImageResponse {
    let _http = client::fake().with("*", client::response().json(json!({"data": [{"b64_json": base64("fake-image")}], "usage": usage})));
    generate(Image::of("A red apple")).await.unwrap()
}

async fn fails_with(response: Value, status: u16) -> Error {
    let _http = client::fake().with(HOST, client::response().status(status).json(response));
    generate(Image::of("A red apple")).await.expect_err("the generation should fail")
}

#[laravel::test(app = app)]
async fn image_request_uses_correct_deployment_and_url(_app: Application) {
    let http = client::fake().with("*", image_response());

    generate(Image::of("A red apple")).await.unwrap();

    http.assert_sent(|request| {
        request.url() == "https://test-resource.openai.azure.com/openai/v1/images/generations" && body(request)["model"] == "gpt-image-1"
    });
}

#[laravel::test(app = app)]
async fn image_request_does_not_include_quality_when_not_specified(_app: Application) {
    assert!(sent_body(Image::of("A red apple")).await.get("quality").is_none());
}

#[laravel::test(app = app)]
async fn image_request_includes_quality_when_explicitly_specified(_app: Application) {
    assert_eq!(sent_body(Image::of("A red apple").quality("high")).await["quality"], "high");
}

#[laravel::test(app = app)]
async fn image_request_includes_size_when_specified(_app: Application) {
    assert_eq!(sent_body(Image::of("A red apple").square()).await["size"], "1024x1024");
}

#[laravel::test(app = app)]
async fn image_request_does_not_include_size_when_not_specified(_app: Application) {
    assert!(sent_body(Image::of("A red apple")).await.get("size").is_none());
}

#[laravel::test(app = app)]
async fn image_request_includes_moderation_low_by_default(_app: Application) {
    assert_eq!(sent_body(Image::of("A red apple")).await["moderation"], "low");
}

#[laravel::test(app = app)]
async fn image_request_moderation_can_be_set_through_provider_options(_app: Application) {
    assert_eq!(sent_body(Image::of("A red apple").with_provider_options(json!({"moderation": "auto"}))).await["moderation"], "auto");
}

#[laravel::test(app = app)]
async fn image_generation_throws_when_attachments_are_passed(_app: Application) {
    let _http = client::fake().with("*", image_response());
    let path = format!("{}/tests/fixtures/images/red.png", env!("CARGO_MANIFEST_DIR"));

    let error = generate(Image::of("Add a leaf to the apple").attachments([ImageFile::from_path(&path)])).await.unwrap_err();

    assert!(matches!(&error, Error::Logic(message) if message == "Azure OpenAI does not support image editing."), "{error:?}");
}

#[laravel::test(app = app)]
async fn image_generation_request_omits_response_format(_app: Application) {
    assert!(sent_body(Image::of("A red apple")).await.get("response_format").is_none());
}

#[laravel::test(app = app)]
async fn image_response_includes_usage_tokens(_app: Application) {
    let response =
        respond(json!({"input_tokens": 41, "output_tokens": 1024, "input_tokens_details": {"text_tokens": 41, "image_tokens": 0}})).await;

    assert_eq!(response.usage.input_tokens, 41);
    assert_eq!(response.usage.output_tokens, 1024);
}

#[laravel::test(app = app)]
async fn image_response_reports_cached_tokens_within_the_input_tokens(_app: Application) {
    let response =
        respond(json!({"input_tokens": 100, "output_tokens": 1024, "input_tokens_details": {"cached_tokens": 30, "text_tokens": 70}})).await;

    assert_eq!(response.usage.input_tokens, 100);
    assert_eq!(response.usage.cache_read_input_tokens, Some(30));
    assert_eq!(response.usage.output_tokens, 1024);
}

#[laravel::test(app = app)]
async fn image_response_defaults_to_zero_usage_when_not_returned(_app: Application) {
    let _http = client::fake().with("*", image_response());

    let response = generate(Image::of("A red apple")).await.unwrap();

    assert_eq!(response.usage.input_tokens, 0);
    assert_eq!(response.usage.output_tokens, 0);
}

#[laravel::test(app = no_image_deployment_app)]
async fn default_image_model_falls_back_to_gpt_image_1(_app: Application) {
    let http = client::fake().with("*", image_response());

    Image::of("A red apple").provider(PROVIDER).generate().await.unwrap();

    http.assert_sent(|request| body(request)["model"] == "gpt-image-2.5-flare");
}

#[laravel::test(app = app)]
async fn image_rate_limit_response_throws_rate_limited_exception(_app: Application) {
    let error = fails_with(
        json!({"error": {"code": "429", "message": "Requests to the Generations_Create Operation under Azure OpenAI API have exceeded call rate limit of your current OpenAI S0 pricing tier."}}),
        429,
    )
    .await;

    assert!(matches!(error, Error::RateLimited(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn image_overloaded_response_throws_provider_overloaded_exception(_app: Application) {
    let error = fails_with(json!({"error": {"code": "ServiceUnavailable", "message": "The server is currently overloaded. Please try again later."}}), 503).await;

    assert!(matches!(error, Error::ProviderOverloaded(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn image_http_error_response_throws_request_exception(_app: Application) {
    let error = fails_with(
        json!({"error": {
            "code": "contentFilter",
            "message": "Your task failed as a result of our safety system. Image generations failure reason: The generated image was filtered as a result of our content policy.",
            "innererror": {
                "code": "ResponsibleAIPolicyViolation",
                "content_filter_result": {
                    "sexual": {"filtered": false, "severity": "safe"},
                    "violence": {"filtered": true, "severity": "medium"},
                },
            },
        }}),
        400,
    )
    .await;

    assert!(matches!(error, Error::Request(_)), "{error:?}");
}

#[laravel::test(app = app)]
async fn image_response_reports_the_image_token_details_returned_by_gpt_image(_app: Application) {
    let response = respond(json!({
        "input_tokens": 187,
        "output_tokens": 1481,
        "input_tokens_details": {"image_tokens": 146},
        "output_tokens_details": {"image_tokens": 1272},
    }))
    .await;

    assert_eq!(response.usage.image_input_tokens, Some(146));
    assert_eq!(response.usage.image_output_tokens, Some(1272));
}

#[laravel::test(app = app)]
async fn image_response_leaves_the_image_token_details_null_when_the_api_version_omits_them(_app: Application) {
    let _http = client::fake().with("*", image_response());

    let response = generate(Image::of("A red apple")).await.unwrap();

    assert_eq!(response.usage.image_input_tokens, None);
    assert_eq!(response.usage.image_output_tokens, None);
}

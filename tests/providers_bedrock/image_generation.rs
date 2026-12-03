//! Ported from tests/Feature/Providers/Bedrock/ImageGenerationTest.php.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::gateway::bedrock::BedrockGateway;
use laravel_ai_rs::image::ImageGateway;
use serde_json::json;

use crate::helpers::{self, body, model_id, result};

#[laravel::test(app = helpers::app)]
async fn nested_provider_options_are_merged_beneath_the_core_image_body(_app: Application) {
    let http = client::fake().with("*", result(json!({"images": [STANDARD.encode("fake-image")]})));
    let options = json!({"imageGenerationConfig": {"seed": 42, "numberOfImages": 5}});

    let response = BedrockGateway::new()
        .generate_image(&helpers::provider(), "amazon.titan-image-generator-v2:0", "A red apple", &[], None, None, None, options.as_object().unwrap())
        .await
        .unwrap();

    let request = &http.sent()[0];
    let body = body(request);
    assert_eq!(model_id(request), "amazon.titan-image-generator-v2:0");
    assert_eq!(body["imageGenerationConfig"]["seed"], 42);
    assert_eq!(body["imageGenerationConfig"]["numberOfImages"], 1);
    assert_eq!(body["textToImageParams"]["text"], "A red apple");
    assert_eq!(response.images.len(), 1);
}

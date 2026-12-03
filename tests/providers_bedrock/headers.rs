//! Ported from tests/Feature/Providers/Bedrock/HeadersTest.php.

use std::sync::Arc;

use laravel::http::client::{self, HttpFake};
use laravel::testing::prelude::*;
use laravel_ai_rs::gateway::bedrock::BedrockGateway;
use laravel_ai_rs::gateway::{StepContext, StepRequest, TextGateway, TextGenerationOptions};
use laravel_ai_rs::messages::Message;
use laravel_ai_rs::providers::Provider;
use serde_json::{Map, json};

use crate::helpers::{self, MODEL, text_result};

/// `generateBedrockStep()`: one Converse step on the provider.
async fn generate_step(provider: Arc<Provider>) -> HttpFake {
    let http = client::fake().with("*", text_result("Hello", 7, 5));

    BedrockGateway::new()
        .generate_text_step(StepRequest {
            provider,
            model: MODEL.into(),
            instructions: None,
            messages: vec![Message::user("Hi")],
            tools: vec![],
            schema: None,
            options: Some(TextGenerationOptions::default()),
            timeout: None,
            context: StepContext::default(),
        })
        .await
        .unwrap();

    http
}

#[laravel::test(app = helpers::app)]
async fn custom_headers_are_included_in_bedrock_requests(_app: Application) {
    let headers: Map<_, _> = json!({"X-Custom-Header": "bedrock-value"}).as_object().cloned().unwrap();

    let http = generate_step(Arc::new(helpers::provider().with_headers(&headers))).await;

    assert_eq!(http.sent().last().unwrap().header("X-Custom-Header"), Some("bedrock-value"));
}

#[laravel::test(app = helpers::app)]
async fn bedrock_requests_do_not_include_custom_headers_when_none_are_set(_app: Application) {
    let http = generate_step(helpers::provider()).await;

    assert!(http.sent().last().unwrap().header("X-Custom-Header").is_none());
}

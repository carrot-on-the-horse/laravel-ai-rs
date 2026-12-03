//! Ported from tests/Unit/Providers/BedrockProviderTest.php.
//!
//! PHP's `providerCredentials()` and `additionalConfiguration()` are `BedrockSettings` here.
//! PHP checks each gateway's class; here the configured provider's text, embeddings, image and
//! reranking requests are checked to reach the Bedrock runtime API.
//!
//! Skipped: "reuses reranking gateway instance". The Bedrock gateway is a stateless unit
//! struct and reranking gateways are not held by the provider, so there is no instance to reuse.

mod common;

use std::sync::Arc;

use laravel::http::client;
use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use laravel_ai_rs::gateway::bedrock::BedrockGateway;
use laravel_ai_rs::gateway::bedrock::settings::{AssumeRoleSettings, BedrockSettings};
use laravel_ai_rs::manager::AiManager;
use laravel_ai_rs::providers::Provider;
use laravel_ai_rs::{Embeddings, Image, Promptable, Reranking, agent};
use serde_json::{Value, json};

fn provider(config: Value) -> Provider {
    let mut settings = json!({"name": "bedrock", "driver": "bedrock"});
    settings.as_object_mut().unwrap().extend(config.as_object().cloned().unwrap());
    Provider::new(settings.as_object().cloned().unwrap(), Arc::new(BedrockGateway::new()))
}

fn settings(config: Value) -> BedrockSettings {
    BedrockSettings::from_provider(&provider(config))
}

fn app() -> Application {
    common::configure()
        .with_config(|config, _| {
            let settings = config.section_mut::<AiConfig>().provider_mut("bedrock");
            settings.insert("driver".into(), "bedrock".into());
            settings.insert("key".into(), "bedrock-token".into());
            settings.insert("region".into(), "us-east-1".into());
        })
        .create()
}

/// Whether every request went to the Bedrock runtime API.
fn sent_to_bedrock(http: &client::HttpFake) -> bool {
    let sent = http.sent();
    !sent.is_empty() && sent.iter().all(|request| request.url().starts_with("https://bedrock-runtime.us-east-1.amazonaws.com/model/"))
}

#[test]
fn can_be_instantiated_with_config() {
    let provider = provider(json!({"access_key_id": "test-key", "secret_access_key": "test-secret", "region": "us-east-1"}));

    assert_eq!(provider.driver(), "bedrock");
    assert_eq!(provider.name(), "bedrock");
}

#[test]
fn returns_iam_credentials() {
    let credentials = settings(json!({"access_key_id": "test-key", "secret_access_key": "test-secret", "session_token": "test-session"})).credentials;

    assert_eq!(credentials.access_key_id.as_deref(), Some("test-key"));
    assert_eq!(credentials.secret_access_key.as_deref(), Some("test-secret"));
    assert_eq!(credentials.session_token.as_deref(), Some("test-session"));
}

#[test]
fn filters_out_empty_credential_values() {
    let credentials = settings(json!({"access_key_id": "test-key", "secret_access_key": "test-secret", "session_token": null})).credentials;

    assert!(credentials.access_key_id.is_some());
    assert!(credentials.secret_access_key.is_some());
    assert!(credentials.session_token.is_none());
}

#[test]
fn returns_additional_configuration_with_region() {
    let settings = settings(json!({"region": "us-west-2", "use_default_credential_provider": true}));

    assert_eq!(settings.region, "us-west-2");
    assert!(settings.use_default_credential_provider);
}

#[test]
fn returns_configured_headers() {
    let settings = settings(json!({"headers": {"X-Session-Affinity": "abc-123"}}));

    assert_eq!(Value::Object(settings.headers), json!({"X-Session-Affinity": "abc-123"}));
}

#[test]
fn preserves_false_value_for_use_default_credential_provider() {
    assert!(!settings(json!({"region": "us-east-1", "use_default_credential_provider": false})).use_default_credential_provider);
}

#[test]
fn returns_bearer_token_credential_when_provided() {
    assert_eq!(settings(json!({"key": "bedrock-bearer-token"})).credentials.key.as_deref(), Some("bedrock-bearer-token"));
}

#[test]
fn defaults_to_us_east_1_region_when_not_specified() {
    assert_eq!(settings(json!({})).region, "us-east-1");
}

#[test]
fn allows_custom_text_models_in_config() {
    let provider = provider(json!({"models": {"text": {"default": "custom-model", "cheapest": "custom-cheapest", "smartest": "custom-smartest"}}}));

    assert_eq!(provider.default_text_model(), "custom-model");
    assert_eq!(provider.cheapest_text_model(), "custom-cheapest");
    assert_eq!(provider.smartest_text_model(), "custom-smartest");
}

#[test]
fn returns_default_embeddings_model() {
    assert_eq!(provider(json!({})).default_embeddings_model(), "amazon.titan-embed-text-v2:0");
}

#[test]
fn returns_default_embeddings_dimensions() {
    assert_eq!(provider(json!({})).default_embeddings_dimensions(), 1024);
}

#[test]
fn allows_custom_embeddings_config() {
    let provider = provider(json!({"models": {"embeddings": {"default": "custom-embed-model", "dimensions": 1536}}}));

    assert_eq!(provider.default_embeddings_model(), "custom-embed-model");
    assert_eq!(provider.default_embeddings_dimensions(), 1536);
}

#[test]
fn returns_default_image_model() {
    assert_eq!(provider(json!({})).default_image_model(), "amazon.nova-canvas-v1:0");
}

#[test]
fn returns_default_image_options() {
    let options = provider(json!({})).default_image_options(None, None);

    assert_eq!(options["quality"], "standard");
    assert_eq!(options["size"], "1024x1024");
}

#[test]
fn converts_size_ratios_to_dimensions_for_images() {
    let provider = provider(json!({}));

    assert_eq!(provider.default_image_options(Some("1:1"), None)["size"], "1024x1024");
    assert_eq!(provider.default_image_options(Some("2:3"), None)["size"], "768x1152");
    assert_eq!(provider.default_image_options(Some("3:2"), None)["size"], "1152x768");
}

#[test]
fn normalizes_canonical_quality_values_to_bedrock_values() {
    let provider = provider(json!({}));
    let quality = |quality: &str| provider.default_image_options(None, Some(quality))["quality"].clone();

    assert_eq!(quality("low"), "standard");
    assert_eq!(quality("medium"), "standard");
    assert_eq!(quality("high"), "premium");
    assert_eq!(quality("standard"), "standard");
    assert_eq!(quality("premium"), "premium");
}

#[laravel::test(app = app)]
async fn creates_text_gateway(_app: Application) {
    let http = client::fake().with(
        "*",
        client::response().json(json!({
            "output": {"message": {"role": "assistant", "content": [{"text": "Hi"}]}},
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 1},
        })),
    );

    agent().prompt("Hello").provider("bedrock").await.unwrap();

    assert!(sent_to_bedrock(&http));
    assert!(http.sent()[0].url().ends_with("/converse"));
}

#[laravel::test(app = app)]
async fn creates_embedding_gateway(_app: Application) {
    let http = client::fake().with("*", client::response().json(json!({"embedding": [0.1, 0.2], "inputTextTokenCount": 2})));

    Embeddings::of(["Hello"]).provider("bedrock").generate().await.unwrap();

    assert!(sent_to_bedrock(&http));
    assert!(http.sent()[0].url().ends_with("/invoke"));
}

#[laravel::test(app = app)]
async fn creates_image_gateway(_app: Application) {
    let http = client::fake().with("*", client::response().json(json!({"images": ["aW1hZ2U="]})));

    Image::of("A red apple").provider("bedrock").generate().await.unwrap();

    assert!(sent_to_bedrock(&http));
}

#[laravel::test(app = app)]
async fn creates_reranking_gateway(_app: Application) {
    let http = client::fake().with("*", client::response().json(json!({"results": [{"index": 0, "relevance_score": 0.9}]})));

    Reranking::of(["Doc A"]).provider("bedrock").rerank("query").await.unwrap();

    assert!(sent_to_bedrock(&http));
}

#[test]
fn returns_default_reranking_model() {
    assert_eq!(provider(json!({})).default_reranking_model(), "cohere.rerank-v3-5:0");
}

#[test]
fn returns_configured_reranking_model() {
    assert_eq!(provider(json!({"models": {"reranking": {"default": "amazon.rerank-v1:0"}}})).default_reranking_model(), "amazon.rerank-v1:0");
}

#[laravel::test(app = app)]
async fn reuses_gateway_instances(_app: Application) {
    let provider = AiManager::current().text_provider("bedrock").unwrap();

    assert!(Arc::ptr_eq(&provider.gateway(), &provider.gateway()));
}

#[test]
fn returns_assume_role_configuration_when_provided() {
    let settings = settings(json!({
        "region": "us-west-2",
        "assume_role": {
            "arn": "arn:aws:iam::123456789012:role/test-role",
            "session_name": "my-session",
            "duration_seconds": 900,
            "external_id": "ext-123",
        },
    }));

    assert_eq!(
        settings.assume_role,
        AssumeRoleSettings {
            arn: Some("arn:aws:iam::123456789012:role/test-role".into()),
            session_name: Some("my-session".into()),
            duration_seconds: Some(900),
            external_id: Some("ext-123".into()),
        }
    );
}

#[test]
fn assume_role_configuration_defaults_to_null_when_not_set() {
    assert_eq!(settings(json!({})).assume_role, AssumeRoleSettings::default());
}

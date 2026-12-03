//! Ported from tests/Unit/Gateway/Bedrock/CreatesBedrockClientTest.php.
//!
//! PHP checks the AWS SDK client config `resolveAuthConfig()` returns; here `auth::resolve()`
//! returns the same choices as an `AuthConfig`: `Bearer` (PHP's token config), `Static` (key
//! and secret), `AssumeRole` (the callable credential provider), `DefaultChain` (`[]`) and
//! `Disabled` (`credentials => false`). STS is called over its query API, so PHP's mocked STS
//! handler is a faked `sts.*` response, and PHP's per-instance memo is process-wide here, so
//! each test configures its own provider name.

mod common;

use std::sync::Arc;

use laravel::http::client::{self, FakeResponse, Request};
use laravel::testing::prelude::*;
use laravel_ai_rs::embeddings::{EmbeddingGateway, EmbeddingInput};
use laravel_ai_rs::gateway::bedrock::BedrockGateway;
use laravel_ai_rs::gateway::bedrock::auth::{self, AuthConfig, Credentials};
use laravel_ai_rs::providers::Provider;
use serde_json::{Map, Value, json};

fn app() -> Application {
    common::create()
}

fn provider(config: Value) -> Provider {
    Provider::new(config.as_object().cloned().unwrap(), Arc::new(BedrockGateway::new()))
}

/// `assumeRoleConfig()` under the given provider name.
fn assume_role_config(name: &str, assume_role: Value, config: Value) -> Value {
    let mut role = json!({"arn": "arn:aws:iam::123456789012:role/test-role"});
    role.as_object_mut().unwrap().extend(assume_role.as_object().cloned().unwrap_or_default());
    let mut settings = json!({"name": name, "driver": "bedrock", "region": "us-west-2", "assume_role": role});
    settings.as_object_mut().unwrap().extend(config.as_object().cloned().unwrap_or_default());
    settings
}

/// `stsAssumeRoleResult()`.
fn sts_assume_role_result() -> FakeResponse {
    client::response().header("Content-Type", "text/xml").body(
        "<AssumeRoleResponse xmlns=\"https://sts.amazonaws.com/doc/2011-06-15/\"><AssumeRoleResult><Credentials>\
         <AccessKeyId>ASIA-ASSUMED</AccessKeyId><SecretAccessKey>assumed-secret</SecretAccessKey>\
         <SessionToken>assumed-token</SessionToken><Expiration>2099-01-01T00:00:00Z</Expiration>\
         </Credentials></AssumeRoleResult></AssumeRoleResponse>",
    )
}

/// The decoded form parameters of an STS request.
fn form(request: &Request) -> Map<String, Value> {
    let decode = |s: &str| {
        let bytes = s.as_bytes();
        let mut out = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'%' && i + 2 < bytes.len() {
                out.push(u8::from_str_radix(&s[i + 1..i + 3], 16).unwrap());
                i += 3;
            } else {
                out.push(if bytes[i] == b'+' { b' ' } else { bytes[i] });
                i += 1;
            }
        }
        String::from_utf8(out).unwrap()
    };
    std::str::from_utf8(request.body())
        .unwrap()
        .split('&')
        .filter_map(|pair| pair.split_once('='))
        .map(|(key, value)| (decode(key), Value::String(decode(value))))
        .collect()
}

fn assumed(config: &AuthConfig) -> &Arc<auth::AssumeRoleProvider> {
    match config {
        AuthConfig::AssumeRole(provider) => provider,
        other => panic!("expected an assume role provider, got {other:?}"),
    }
}

#[test]
fn bearer_token_credentials_use_http_bearer_auth_scheme() {
    let config = auth::resolve(&provider(json!({"name": "bearer", "key": "bedrock-token"})));

    assert_eq!(config, AuthConfig::Bearer("bedrock-token".into()));
}

#[laravel::test(app = app)]
async fn configured_headers_are_added_before_request_signing(_app: Application) {
    let http = client::fake().with("*", client::response().json(json!({"embedding": [0.1], "inputTextTokenCount": 1})));
    let provider = provider(json!({
        "name": "headers",
        "access_key_id": "test-key",
        "secret_access_key": "test-secret",
        "region": "us-east-1",
        "headers": {"X-Session-Affinity": "abc-123"},
    }));

    BedrockGateway::new()
        .generate_embeddings(&provider, "amazon.titan-embed-text-v2:0", &[EmbeddingInput::from("hi")], 1024, 30, &Map::new())
        .await
        .unwrap();

    let request = &http.sent()[0];
    assert_eq!(request.header("X-Session-Affinity"), Some("abc-123"));
    assert!(request.header("Authorization").unwrap().contains("x-session-affinity"));
}

#[test]
fn bearer_token_takes_priority_over_iam_credentials() {
    let config =
        auth::resolve(&provider(json!({"name": "bearer-iam", "key": "bedrock-token", "access_key_id": "ignored-key", "secret_access_key": "ignored-secret"})));

    assert_eq!(config, AuthConfig::Bearer("bedrock-token".into()));
}

#[test]
fn iam_credentials_produce_key_and_secret() {
    let config = auth::resolve(&provider(json!({"name": "iam", "access_key_id": "AKIA123", "secret_access_key": "secret"})));

    assert_eq!(config, AuthConfig::Static(Credentials { access_key_id: "AKIA123".into(), secret_access_key: "secret".into(), session_token: None }));
}

#[test]
fn session_token_is_included_when_provided_with_iam_credentials() {
    let config =
        auth::resolve(&provider(json!({"name": "iam-session", "access_key_id": "AKIA123", "secret_access_key": "secret", "session_token": "session"})));

    assert_eq!(
        config,
        AuthConfig::Static(Credentials { access_key_id: "AKIA123".into(), secret_access_key: "secret".into(), session_token: Some("session".into()) })
    );
}

#[test]
fn empty_credentials_with_default_provider_enabled_returns_empty_config() {
    assert_eq!(auth::resolve(&provider(json!({"name": "empty"}))), AuthConfig::DefaultChain);
}

#[test]
fn empty_credentials_with_default_provider_disabled_returns_false_credentials() {
    let config = auth::resolve(&provider(json!({"name": "disabled", "use_default_credential_provider": false})));

    assert_eq!(config, AuthConfig::Disabled);
}

#[test]
fn partial_iam_credentials_fall_back_to_default_provider() {
    assert_eq!(auth::resolve(&provider(json!({"name": "partial", "access_key_id": "AKIA123"}))), AuthConfig::DefaultChain);
}

#[test]
fn assume_role_produces_a_callable_credential_provider() {
    let config = auth::resolve(&provider(assume_role_config("callable", json!({}), json!({}))));

    assert!(matches!(config, AuthConfig::AssumeRole(_)), "{config:?}");
}

#[laravel::test(app = app)]
async fn assume_role_sends_the_configured_parameters_to_sts(_app: Application) {
    let http = client::fake().with("sts.*", sts_assume_role_result());
    let config = auth::resolve(&provider(assume_role_config(
        "parameters",
        json!({"session_name": "my-session", "duration_seconds": 900, "external_id": "ext-123"}),
        json!({}),
    )));

    let credentials = assumed(&config).credentials().await.unwrap();

    let request = http.sent().last().cloned().unwrap();
    let parameters = form(&request);
    assert_eq!(request.url(), "https://sts.us-west-2.amazonaws.com/");
    assert_eq!(parameters["Action"], "AssumeRole");
    assert_eq!(parameters["RoleArn"], "arn:aws:iam::123456789012:role/test-role");
    assert_eq!(parameters["RoleSessionName"], "my-session");
    assert_eq!(parameters["DurationSeconds"], "900");
    assert_eq!(parameters["ExternalId"], "ext-123");
    assert_eq!(credentials.access_key_id, "ASIA-ASSUMED");
    assert_eq!(credentials.session_token.as_deref(), Some("assumed-token"));
}

#[laravel::test(app = app)]
async fn assume_role_omits_duration_seconds_when_not_configured(_app: Application) {
    let http = client::fake().with("sts.*", sts_assume_role_result());
    let config = auth::resolve(&provider(assume_role_config("no-duration", json!({}), json!({}))));

    assumed(&config).credentials().await.unwrap();

    assert!(!form(&http.sent()[0]).contains_key("DurationSeconds"));
}

#[laravel::test(app = app)]
async fn assume_role_omits_external_id_when_not_configured(_app: Application) {
    let http = client::fake().with("sts.*", sts_assume_role_result());
    let config = auth::resolve(&provider(assume_role_config("no-external-id", json!({}), json!({}))));

    assumed(&config).credentials().await.unwrap();

    assert!(!form(&http.sent()[0]).contains_key("ExternalId"));
}

#[laravel::test(app = app)]
async fn assume_role_uses_a_stable_default_session_name(_app: Application) {
    let http = client::fake().with("sts.*", sts_assume_role_result());
    let first = auth::resolve(&provider(assume_role_config("session-first", json!({}), json!({}))));
    let second = auth::resolve(&provider(assume_role_config("session-second", json!({}), json!({}))));

    assumed(&first).credentials().await.unwrap();
    assumed(&second).credentials().await.unwrap();

    let sessions: Vec<Value> = http.sent().iter().map(|request| form(request)["RoleSessionName"].clone()).collect();
    assert_eq!(sessions, [json!("laravel-ai-bedrock"), json!("laravel-ai-bedrock")]);
}

#[laravel::test(app = app)]
async fn assume_role_credentials_are_memoized_across_client_creations(_app: Application) {
    let http = client::fake().with("sts.*", sts_assume_role_result());

    let first = auth::resolve(&provider(assume_role_config("memoized", json!({}), json!({}))));
    let second = auth::resolve(&provider(assume_role_config("memoized", json!({}), json!({}))));
    assert_eq!(first, second);

    let first_credentials = assumed(&first).credentials().await.unwrap();
    let second_credentials = assumed(&second).credentials().await.unwrap();

    assert_eq!(http.sent().len(), 1);
    assert_eq!(second_credentials.access_key_id, first_credentials.access_key_id);
}

#[test]
fn assume_role_providers_are_memoized_per_region_and_role() {
    let west = auth::resolve(&provider(assume_role_config("per-region", json!({}), json!({}))));
    let east = auth::resolve(&provider(assume_role_config("per-region", json!({}), json!({"region": "us-east-1"}))));

    assert_ne!(west, east);
}

#[test]
fn assume_role_is_not_used_when_arn_is_empty() {
    assert_eq!(auth::resolve(&provider(json!({"name": "null-arn", "assume_role": {"arn": null}}))), AuthConfig::DefaultChain);
}

#[test]
fn assume_role_is_not_used_when_arn_is_an_empty_string() {
    assert_eq!(auth::resolve(&provider(json!({"name": "empty-arn", "assume_role": {"arn": ""}}))), AuthConfig::DefaultChain);
}

#[test]
fn assume_role_is_not_used_when_not_configured_at_all() {
    assert_eq!(auth::resolve(&provider(json!({"name": "no-role", "region": "us-west-2"}))), AuthConfig::DefaultChain);
}

#[test]
fn bearer_token_takes_priority_over_assume_role() {
    let config = auth::resolve(&provider(assume_role_config("bearer-role", json!({}), json!({"key": "bedrock-token"}))));

    assert_eq!(config, AuthConfig::Bearer("bedrock-token".into()));
}

#[test]
fn assume_role_takes_priority_over_static_iam_credentials() {
    let config = auth::resolve(&provider(assume_role_config(
        "role-over-iam",
        json!({}),
        json!({"access_key_id": "AKIA123", "secret_access_key": "secret"}),
    )));

    assert!(matches!(config, AuthConfig::AssumeRole(_)), "{config:?}");
}

#[test]
fn static_iam_credentials_are_used_as_the_assume_role_source() {
    let config = auth::resolve(&provider(assume_role_config(
        "iam-source",
        json!({}),
        json!({"access_key_id": "AKIA123", "secret_access_key": "secret", "session_token": "session"}),
    )));

    assert_eq!(
        assumed(&config).source,
        AuthConfig::Static(Credentials { access_key_id: "AKIA123".into(), secret_access_key: "secret".into(), session_token: Some("session".into()) })
    );
}

#[test]
fn assume_role_source_uses_the_default_credential_chain_when_no_static_credentials_exist() {
    let config = auth::resolve(&provider(assume_role_config("chain-source", json!({}), json!({}))));

    assert_eq!(assumed(&config).source, AuthConfig::DefaultChain);
}

#[test]
fn assume_role_source_honors_a_disabled_default_credential_provider() {
    let config = auth::resolve(&provider(assume_role_config("disabled-source", json!({}), json!({"use_default_credential_provider": false}))));

    assert_eq!(assumed(&config).source, AuthConfig::Disabled);
}

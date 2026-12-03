//! A Bedrock provider's settings (PHP's `BedrockProvider::providerCredentials()` and
//! `additionalConfiguration()`), read from its configuration.

use serde_json::{Map, Value};

use crate::providers::Provider;

/// The credentials a Bedrock provider is configured with; empty values are left out.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BedrockCredentials {
    /// A Bedrock API key, sent as a bearer token.
    pub key: Option<String>,
    pub access_key_id: Option<String>,
    pub secret_access_key: Option<String>,
    pub session_token: Option<String>,
}

/// The role to assume through STS before calling Bedrock.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AssumeRoleSettings {
    pub arn: Option<String>,
    pub session_name: Option<String>,
    pub duration_seconds: Option<u64>,
    pub external_id: Option<String>,
}

/// Everything a Bedrock provider is configured with besides its models.
#[derive(Debug, Clone, PartialEq)]
pub struct BedrockSettings {
    pub credentials: BedrockCredentials,
    /// The AWS region, `us-east-1` unless configured.
    pub region: String,
    /// Whether the default credential chain is used when no static credentials are set.
    pub use_default_credential_provider: bool,
    /// Headers added to (and signed with) every request.
    pub headers: Map<String, Value>,
    pub assume_role: AssumeRoleSettings,
}

impl BedrockSettings {
    pub fn from_provider(provider: &Provider) -> Self {
        Self::from_config(provider.config())
    }

    pub fn from_config(config: &Map<String, Value>) -> Self {
        let role = config.get("assume_role").and_then(Value::as_object);
        let role_string = |key: &str| role.and_then(|role| string(role.get(key)));
        Self {
            credentials: BedrockCredentials {
                key: string(config.get("key")),
                access_key_id: string(config.get("access_key_id")),
                secret_access_key: string(config.get("secret_access_key")),
                session_token: string(config.get("session_token")),
            },
            region: string(config.get("region")).unwrap_or_else(|| "us-east-1".into()),
            use_default_credential_provider: enabled(config.get("use_default_credential_provider")),
            headers: config.get("headers").and_then(Value::as_object).cloned().unwrap_or_default(),
            assume_role: AssumeRoleSettings {
                arn: role_string("arn"),
                session_name: role_string("session_name"),
                duration_seconds: role.and_then(|role| match role.get("duration_seconds") {
                    Some(Value::Number(n)) => n.as_u64(),
                    Some(Value::String(s)) => s.trim().parse().ok(),
                    _ => None,
                }),
                external_id: role_string("external_id"),
            },
        }
    }
}

/// A non-empty string setting.
fn string(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::String(s) if !s.is_empty() => Some(s.clone()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

/// PHP's `filter_var(..., FILTER_VALIDATE_BOOL)` for a setting that defaults to true.
fn enabled(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => true,
        Some(Value::Bool(enabled)) => *enabled,
        Some(Value::Number(n)) => n.as_f64() != Some(0.0),
        Some(Value::String(s)) => !matches!(s.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no" | ""),
        Some(_) => true,
    }
}

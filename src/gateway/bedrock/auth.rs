//! Authenticating Bedrock requests (PHP's `CreatesBedrockClient::resolveAuthConfig()`): a
//! Bedrock API key as a bearer token, or AWS Signature Version 4 with static or environment
//! credentials. The signing uses `sha2` with a hand-rolled HMAC, so no AWS SDK is needed.

use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::providers::Provider;
use crate::Error;

/// AWS credentials for Signature Version 4.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Credentials {
    pub access_key_id: String,
    pub secret_access_key: String,
    pub session_token: Option<String>,
}

/// How a request to Bedrock is authenticated.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Auth {
    Bearer(String),
    SigV4(Credentials),
    /// No credentials: the request is sent unsigned (AWS rejects it).
    Anonymous,
}

fn setting<'a>(provider: &'a Provider, key: &str) -> Option<&'a str> {
    provider.config().get(key).and_then(Value::as_str).filter(|value| !value.is_empty())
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

/// PHP's `resolveAuthConfig()`.
pub(crate) fn resolve(provider: &Provider) -> Result<Auth, Error> {
    if let Some(key) = setting(provider, "key") {
        return Ok(Auth::Bearer(key.to_string()));
    }

    if provider.config().get("assume_role").and_then(|role| role.get("arn")).and_then(Value::as_str).is_some_and(|arn| !arn.is_empty()) {
        return Err(Error::Runtime(format!(
            "The [{}] Bedrock provider cannot assume a role: STS role assumption is not supported. Configure a Bedrock API key or static credentials instead.",
            provider.name()
        )));
    }

    if let (Some(access_key_id), Some(secret_access_key)) = (setting(provider, "access_key_id"), setting(provider, "secret_access_key")) {
        return Ok(Auth::SigV4(Credentials {
            access_key_id: access_key_id.into(),
            secret_access_key: secret_access_key.into(),
            session_token: setting(provider, "session_token").map(str::to_string),
        }));
    }

    if !enabled(provider.config().get("use_default_credential_provider")) {
        return Ok(Auth::Anonymous);
    }

    // The default credential chain, as far as the environment goes.
    let env = |key: &str| std::env::var(key).ok().filter(|value| !value.is_empty());
    Ok(match (env("AWS_ACCESS_KEY_ID"), env("AWS_SECRET_ACCESS_KEY")) {
        (Some(access_key_id), Some(secret_access_key)) => {
            Auth::SigV4(Credentials { access_key_id, secret_access_key, session_token: env("AWS_SESSION_TOKEN") })
        }
        _ => Auth::Anonymous,
    })
}

pub(crate) fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

pub(crate) fn sha256_hex(data: &[u8]) -> String {
    hex(&Sha256::digest(data))
}

/// HMAC-SHA256 (RFC 2104).
fn hmac(key: &[u8], data: &[u8]) -> Vec<u8> {
    const BLOCK: usize = 64;
    let mut block = [0u8; BLOCK];
    if key.len() > BLOCK {
        block[..32].copy_from_slice(&Sha256::digest(key));
    } else {
        block[..key.len()].copy_from_slice(key);
    }
    let pad = |byte: u8| block.iter().map(|b| b ^ byte).collect::<Vec<u8>>();
    let inner = Sha256::new().chain_update(pad(0x36)).chain_update(data).finalize();
    Sha256::new().chain_update(pad(0x5c)).chain_update(inner).finalize().to_vec()
}

/// The `YYYYMMDDTHHMMSSZ` timestamp of a moment, in UTC.
pub(crate) fn amz_date(time: SystemTime) -> String {
    let seconds = time.duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    let (days, rem) = (seconds.div_euclid(86_400), seconds.rem_euclid(86_400));
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("{year:04}{month:02}{day:02}T{:02}{:02}{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

/// A request to sign: the canonical parts Signature Version 4 hashes.
pub(crate) struct Signable<'a> {
    pub method: &'a str,
    /// The canonical (already URI-encoded) path.
    pub path: &'a str,
    pub query: &'a str,
    /// The headers to sign, lowercase names, sorted by name.
    pub headers: &'a [(&'a str, &'a str)],
    pub payload_hash: &'a str,
    pub region: &'a str,
    pub service: &'a str,
    pub amz_date: &'a str,
}

/// The `Authorization` header value for a request (AWS Signature Version 4).
pub(crate) fn authorization(request: &Signable<'_>, credentials: &Credentials) -> String {
    let canonical_headers: String = request.headers.iter().map(|(name, value)| format!("{name}:{}\n", value.trim())).collect();
    let signed_headers = request.headers.iter().map(|(name, _)| *name).collect::<Vec<_>>().join(";");
    let canonical_request = format!(
        "{}\n{}\n{}\n{canonical_headers}\n{signed_headers}\n{}",
        request.method, request.path, request.query, request.payload_hash
    );

    let date = &request.amz_date[..8];
    let scope = format!("{date}/{}/{}/aws4_request", request.region, request.service);
    let string_to_sign = format!("AWS4-HMAC-SHA256\n{}\n{scope}\n{}", request.amz_date, sha256_hex(canonical_request.as_bytes()));

    let key = hmac(format!("AWS4{}", credentials.secret_access_key).as_bytes(), date.as_bytes());
    let key = hmac(&key, request.region.as_bytes());
    let key = hmac(&key, request.service.as_bytes());
    let key = hmac(&key, b"aws4_request");
    let signature = hex(&hmac(&key, string_to_sign.as_bytes()));

    format!("AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders={signed_headers}, Signature={signature}", credentials.access_key_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hmac_matches_rfc_4231_test_case_2() {
        assert_eq!(hex(&hmac(b"Jefe", b"what do ya want for nothing?")), "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");
    }

    #[test]
    fn signs_the_aws_documentation_example_request() {
        let credentials = Credentials {
            access_key_id: "AKIDEXAMPLE".into(),
            secret_access_key: "wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY".into(),
            session_token: None,
        };
        let request = Signable {
            method: "GET",
            path: "/",
            query: "Action=ListUsers&Version=2010-05-08",
            headers: &[
                ("content-type", "application/x-www-form-urlencoded; charset=utf-8"),
                ("host", "iam.amazonaws.com"),
                ("x-amz-date", "20150830T123600Z"),
            ],
            payload_hash: &sha256_hex(b""),
            region: "us-east-1",
            service: "iam",
            amz_date: "20150830T123600Z",
        };

        assert_eq!(
            authorization(&request, &credentials),
            "AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/iam/aws4_request, SignedHeaders=content-type;host;x-amz-date, Signature=5d672d79c15b13162d9279b0855cfba6789a8edb4c82c400e06b5924a6f2b5d7"
        );
    }

    #[test]
    fn formats_utc_timestamps() {
        assert_eq!(amz_date(UNIX_EPOCH + std::time::Duration::from_secs(1_440_938_160)), "20150830T123600Z");
        assert_eq!(amz_date(UNIX_EPOCH + std::time::Duration::from_secs(951_782_400)), "20000229T000000Z");
    }
}

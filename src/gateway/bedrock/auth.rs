//! Authenticating Bedrock requests (PHP's `CreatesBedrockClient`): a Bedrock API key as a
//! bearer token, or AWS Signature Version 4 with static, environment or assumed-role
//! credentials. The signing uses `sha2` with a hand-rolled HMAC, and roles are assumed with
//! the STS query API, so no AWS SDK is needed.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::Value;
use sha2::{Digest, Sha256};

use super::settings::{AssumeRoleSettings, BedrockSettings};
use crate::gateway::http::create_client;
use crate::providers::Provider;
use crate::Error;

/// AWS credentials for Signature Version 4.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Credentials {
    pub access_key_id: String,
    pub secret_access_key: String,
    pub session_token: Option<String>,
}

/// PHP's `resolveAuthConfig()` result: how a Bedrock client authenticates.
#[derive(Debug, Clone)]
pub enum AuthConfig {
    /// A Bedrock API key, sent as a bearer token.
    Bearer(String),
    /// Static IAM credentials.
    Static(Credentials),
    /// Credentials of an assumed role, fetched from STS and memoized.
    AssumeRole(Arc<AssumeRoleProvider>),
    /// The default credential chain (PHP's empty config); here the `AWS_*` environment variables.
    DefaultChain,
    /// No credentials (PHP's `'credentials' => false`): requests are sent unsigned.
    Disabled,
}

impl AuthConfig {
    /// The credentials to sign with, or `None` for a bearer token or unsigned request.
    pub async fn credentials(&self) -> Result<Option<Credentials>, Error> {
        Ok(match self {
            AuthConfig::Bearer(_) | AuthConfig::Disabled => None,
            AuthConfig::Static(credentials) => Some(credentials.clone()),
            AuthConfig::AssumeRole(provider) => Some(provider.credentials().await?),
            AuthConfig::DefaultChain => environment_credentials(),
        })
    }
}

impl PartialEq for AuthConfig {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (AuthConfig::Bearer(a), AuthConfig::Bearer(b)) => a == b,
            (AuthConfig::Static(a), AuthConfig::Static(b)) => a == b,
            (AuthConfig::AssumeRole(a), AuthConfig::AssumeRole(b)) => Arc::ptr_eq(a, b),
            (AuthConfig::DefaultChain, AuthConfig::DefaultChain) | (AuthConfig::Disabled, AuthConfig::Disabled) => true,
            _ => false,
        }
    }
}

/// The default credential chain, as far as the environment goes.
fn environment_credentials() -> Option<Credentials> {
    let env = |key: &str| std::env::var(key).ok().filter(|value| !value.is_empty());
    Some(Credentials { access_key_id: env("AWS_ACCESS_KEY_ID")?, secret_access_key: env("AWS_SECRET_ACCESS_KEY")?, session_token: env("AWS_SESSION_TOKEN") })
}

/// PHP's `resolveAuthConfig()`: a bearer token wins, then an assumed role, then the source
/// credentials.
pub fn resolve(provider: &Provider) -> AuthConfig {
    let settings = BedrockSettings::from_provider(provider);
    if let Some(key) = &settings.credentials.key {
        return AuthConfig::Bearer(key.clone());
    }
    if settings.assume_role.arn.is_some() {
        return AuthConfig::AssumeRole(assume_role_provider(provider, &settings));
    }
    resolve_source(&settings)
}

/// PHP's `resolveSourceAuthConfig()`: static credentials, else the default chain unless it is
/// disabled.
pub fn resolve_source(settings: &BedrockSettings) -> AuthConfig {
    let credentials = &settings.credentials;
    if let (Some(access_key_id), Some(secret_access_key)) = (&credentials.access_key_id, &credentials.secret_access_key) {
        return AuthConfig::Static(Credentials {
            access_key_id: access_key_id.clone(),
            secret_access_key: secret_access_key.clone(),
            session_token: credentials.session_token.clone(),
        });
    }
    if !settings.use_default_credential_provider {
        // Disabling the default chain without static credentials leaves an assume-role source empty; STS will reject it.
        return AuthConfig::Disabled;
    }
    AuthConfig::DefaultChain
}

/// The memoized assume role providers, keyed by the provider's whole configuration.
static ASSUME_ROLE_PROVIDERS: LazyLock<Mutex<HashMap<String, Arc<AssumeRoleProvider>>>> = LazyLock::new(Mutex::default);

fn assume_role_provider(provider: &Provider, settings: &BedrockSettings) -> Arc<AssumeRoleProvider> {
    let key = Value::Object(provider.config().clone()).to_string();
    let mut providers = ASSUME_ROLE_PROVIDERS.lock().unwrap_or_else(|e| e.into_inner());
    providers
        .entry(key)
        .or_insert_with(|| {
            Arc::new(AssumeRoleProvider {
                source: resolve_source(settings),
                region: settings.region.clone(),
                parameters: assume_role_parameters(&settings.assume_role),
                cached: Mutex::default(),
            })
        })
        .clone()
}

/// PHP's `assumeRoleParameters()`: the STS `AssumeRole` parameters, without empty ones.
fn assume_role_parameters(role: &AssumeRoleSettings) -> Vec<(String, String)> {
    let mut parameters = vec![
        ("RoleArn".to_string(), role.arn.clone().unwrap_or_default()),
        ("RoleSessionName".to_string(), role.session_name.clone().unwrap_or_else(|| "laravel-ai-bedrock".into())),
    ];
    if let Some(duration) = role.duration_seconds.filter(|d| *d > 0) {
        parameters.push(("DurationSeconds".into(), duration.to_string()));
    }
    if let Some(external_id) = &role.external_id {
        parameters.push(("ExternalId".into(), external_id.clone()));
    }
    parameters
}

/// Assumes a role through STS and memoizes its credentials until shortly before they expire
/// (PHP's memoized `AssumeRoleCredentialProvider`).
#[derive(Debug)]
pub struct AssumeRoleProvider {
    /// The credentials STS is called with (PHP's `resolveSourceAuthConfig()`).
    pub source: AuthConfig,
    pub region: String,
    /// The `AssumeRole` parameters, in request order.
    pub parameters: Vec<(String, String)>,
    cached: Mutex<Option<(Credentials, Option<u64>)>>,
}

impl AssumeRoleProvider {
    /// The assumed role's credentials, from STS the first time and again once they expire.
    pub async fn credentials(&self) -> Result<Credentials, Error> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        if let Some((credentials, expires)) = self.cached.lock().unwrap_or_else(|e| e.into_inner()).clone()
            && expires.is_none_or(|expires| now + 60 < expires)
        {
            return Ok(credentials);
        }
        let (credentials, expires) = self.assume_role().await?;
        *self.cached.lock().unwrap_or_else(|e| e.into_inner()) = Some((credentials.clone(), expires));
        Ok(credentials)
    }

    async fn assume_role(&self) -> Result<(Credentials, Option<u64>), Error> {
        let host = format!("sts.{}.amazonaws.com", self.region);
        let mut form = vec![("Action".to_string(), "AssumeRole".to_string()), ("Version".to_string(), "2011-06-15".to_string())];
        form.extend(self.parameters.iter().cloned());
        let payload = form.iter().map(|(k, v)| format!("{}={}", uri_encode(k), uri_encode(v))).collect::<Vec<_>>().join("&");
        let content_type = "application/x-www-form-urlencoded; charset=utf-8";

        let mut headers = vec![("Content-Type".to_string(), content_type.to_string())];
        // The source is never itself an assumed role.
        let source = match &self.source {
            AuthConfig::Static(credentials) => Some(credentials.clone()),
            AuthConfig::DefaultChain => environment_credentials(),
            _ => None,
        };
        if let Some(credentials) = source {
            headers.extend(sign(
                &SignatureRequest { method: "POST", host: &host, path: "/", query: "", region: &self.region, service: "sts" },
                payload.as_bytes(),
                &headers,
                &credentials,
                SystemTime::now(),
            ));
        }
        let headers: Vec<(&str, String)> = headers.iter().map(|(name, value)| (name.as_str(), value.clone())).collect();
        let response = create_client(&format!("https://{host}"), &headers, None, Some(30))
            .post("/")
            .body(payload.into_bytes(), content_type)
            .ensure_successful()
            .send()
            .await
            .map_err(|error| {
                let detail = error.response().map(|r| xml_value(&r.text(), "Message").unwrap_or_default()).unwrap_or_else(|| error.to_string());
                Error::Ai(format!("AWS STS could not assume role [{}]: {detail}", self.parameters[0].1))
            })?;

        let body = response.text().into_owned();
        let value = |tag: &str| xml_value(&body, tag).ok_or_else(|| Error::Ai(format!("AWS STS returned no [{tag}] for the assumed role.")));
        let credentials = Credentials { access_key_id: value("AccessKeyId")?, secret_access_key: value("SecretAccessKey")?, session_token: Some(value("SessionToken")?) };
        Ok((credentials, xml_value(&body, "Expiration").as_deref().and_then(parse_timestamp)))
    }
}

/// The text of the first `<tag>` element.
fn xml_value(xml: &str, tag: &str) -> Option<String> {
    let start = xml.find(&format!("<{tag}>"))? + tag.len() + 2;
    let end = start + xml[start..].find(&format!("</{tag}>"))?;
    Some(
        xml[start..end]
            .trim()
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&quot;", "\"")
            .replace("&apos;", "'")
            .replace("&amp;", "&"),
    )
}

/// Seconds since the epoch of an ISO 8601 UTC timestamp such as `2026-12-03T12:00:00Z`.
fn parse_timestamp(timestamp: &str) -> Option<u64> {
    let digits = |range: std::ops::Range<usize>| timestamp.get(range)?.parse::<i64>().ok();
    let (year, month, day) = (digits(0..4)?, digits(5..7)?, digits(8..10)?);
    let (hour, minute, second) = (digits(11..13)?, digits(14..16)?, digits(17..19)?);
    // Howard Hinnant's days_from_civil.
    let y = if month <= 2 { year - 1 } else { year };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (if month > 2 { month - 3 } else { month + 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    u64::try_from(days * 86_400 + hour * 3600 + minute * 60 + second).ok()
}

/// Percent-encode a value (RFC 3986 unreserved characters are kept), as AWS canonical
/// requests and form bodies expect.
pub(crate) fn uri_encode(value: &str) -> String {
    value
        .bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

/// Where a signed request goes.
pub(crate) struct SignatureRequest<'a> {
    pub method: &'a str,
    pub host: &'a str,
    /// The canonical (already URI-encoded) path.
    pub path: &'a str,
    pub query: &'a str,
    pub region: &'a str,
    pub service: &'a str,
}

/// The headers that sign a request with Signature Version 4: `X-Amz-Date`,
/// `X-Amz-Content-Sha256`, `X-Amz-Security-Token` and `Authorization`. Every header in
/// `headers` is signed too, so configured headers are covered by the signature.
pub(crate) fn sign(
    request: &SignatureRequest<'_>,
    payload: &[u8],
    headers: &[(String, String)],
    credentials: &Credentials,
    time: SystemTime,
) -> Vec<(String, String)> {
    let amz_date = amz_date(time);
    let payload_hash = sha256_hex(payload);

    let mut signed: Vec<(String, String)> = headers.iter().map(|(name, value)| (name.to_ascii_lowercase(), value.trim().to_string())).collect();
    signed.push(("host".into(), request.host.into()));
    signed.push(("x-amz-content-sha256".into(), payload_hash.clone()));
    signed.push(("x-amz-date".into(), amz_date.clone()));
    if let Some(token) = &credentials.session_token {
        signed.push(("x-amz-security-token".into(), token.clone()));
    }
    signed.sort_by(|a, b| a.0.cmp(&b.0));
    signed.dedup_by(|a, b| a.0 == b.0);
    let pairs: Vec<(&str, &str)> = signed.iter().map(|(name, value)| (name.as_str(), value.as_str())).collect();

    let authorization = authorization(
        &Signable {
            method: request.method,
            path: request.path,
            query: request.query,
            headers: &pairs,
            payload_hash: &payload_hash,
            region: request.region,
            service: request.service,
            amz_date: &amz_date,
        },
        credentials,
    );

    let mut out = vec![("X-Amz-Date".to_string(), amz_date), ("X-Amz-Content-Sha256".to_string(), payload_hash)];
    if let Some(token) = &credentials.session_token {
        out.push(("X-Amz-Security-Token".into(), token.clone()));
    }
    out.push(("Authorization".into(), authorization));
    out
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

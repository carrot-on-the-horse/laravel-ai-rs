//! Ported from tests/Unit/Gateway/Bedrock/BedrockExceptionTest.php.
//!
//! PHP maps a `BedrockRuntimeException` by its AWS error code, and any other exception by its
//! message; here `exception::from_aws()` takes the error code and `exception::from_message()`
//! the message. Rust errors carry no status code or previous exception, so those PHP
//! assertions have no counterpart.

use laravel_ai_rs::Error;
use laravel_ai_rs::gateway::bedrock::exception::{from_aws, from_message};

fn aws(code: &str) -> Error {
    from_aws("bedrock", code, "Bedrock error")
}

#[test]
fn throttling_maps_to_rate_limited_exception() {
    assert!(matches!(aws("ThrottlingException"), Error::RateLimited(provider) if provider == "bedrock"));
}

#[test]
fn service_unavailable_maps_to_provider_overloaded() {
    assert!(matches!(aws("ServiceUnavailableException"), Error::ProviderOverloaded(_)));
}

#[test]
fn model_not_ready_maps_to_provider_overloaded() {
    assert!(matches!(aws("ModelNotReadyException"), Error::ProviderOverloaded(_)));
}

#[test]
fn model_timeout_maps_to_provider_overloaded() {
    assert!(matches!(aws("ModelTimeoutException"), Error::ProviderOverloaded(_)));
}

#[test]
fn model_stream_error_maps_to_provider_overloaded() {
    assert!(matches!(aws("ModelStreamErrorException"), Error::ProviderOverloaded(_)));
}

#[test]
fn internal_server_error_maps_to_provider_overloaded() {
    assert!(matches!(aws("InternalServerException"), Error::ProviderOverloaded(_)));
}

#[test]
fn service_quota_exceeded_maps_to_insufficient_credits() {
    assert!(matches!(aws("ServiceQuotaExceededException"), Error::InsufficientCredits(_)));
}

#[test]
fn unknown_bedrock_error_falls_through_to_generic_ai_exception() {
    let error = from_aws("bedrock", "SomethingElseException", "weird error");

    assert!(matches!(&error, Error::Ai(message) if message.contains("bedrock") && message.contains("weird error")), "{error:?}");
}

#[test]
fn non_bedrock_exception_with_credit_balance_message_maps_to_insufficient_credits() {
    assert!(matches!(from_message("bedrock", "Your credit balance is too low"), Error::InsufficientCredits(_)));
}

#[test]
fn non_bedrock_exception_with_quota_exceeded_message_maps_to_insufficient_credits() {
    assert!(matches!(from_message("bedrock", "You have exceeded your current quota"), Error::InsufficientCredits(_)));
}

#[test]
fn non_bedrock_generic_exception_wraps_as_ai_exception() {
    let error = from_message("bedrock", "Some network failure");

    assert!(matches!(&error, Error::Ai(message) if message == "Some network failure"), "{error:?}");
}

//! PHP's `BedrockException::toAiException()`: AWS error codes, and other failures by their
//! message, as the failover-aware errors.

use crate::Error;

/// Patterns that indicate an insufficient credits or quota error.
const INSUFFICIENT_CREDIT_PATTERNS: &[&str] =
    &["credit balance", "insufficient", "quota exceeded", "exceeded your current quota", "billing", "service quota"];

/// An AWS error code (`ThrottlingException`, ...) as the failover-aware error.
pub fn from_aws(provider: &str, code: &str, message: &str) -> Error {
    match code {
        "ThrottlingException" => Error::RateLimited(provider.to_string()),
        "ServiceUnavailableException" | "ModelNotReadyException" | "ModelTimeoutException" | "ModelStreamErrorException" | "InternalServerException" => {
            Error::ProviderOverloaded(provider.to_string())
        }
        "ServiceQuotaExceededException" => Error::InsufficientCredits(provider.to_string()),
        _ => Error::Ai(format!("AWS Bedrock error for provider [{provider}]: {message}")),
    }
}

/// A failure that is not an AWS error response, by its message.
pub fn from_message(provider: &str, message: &str) -> Error {
    if is_insufficient_credits(message) {
        return Error::InsufficientCredits(provider.to_string());
    }
    Error::Ai(message.to_string())
}

pub(crate) fn is_insufficient_credits(message: &str) -> bool {
    let message = message.to_lowercase();
    INSUFFICIENT_CREDIT_PATTERNS.iter().any(|pattern| message.contains(pattern))
}

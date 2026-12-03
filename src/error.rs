/// Errors raised by the SDK. Variants mirror the PHP exceptions tests assert on.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// PHP's `InvalidArgumentException`.
    #[error("{0}")]
    InvalidArgument(String),
    /// PHP's `RuntimeException`.
    #[error("{0}")]
    Runtime(String),
    /// PHP's `LogicException`.
    #[error("{0}")]
    Logic(String),
    /// PHP's `NoSuchToolException`.
    #[error("Model tried to call unavailable tool '{0}'.")]
    NoSuchTool(String),
    #[error(transparent)]
    Schema(#[from] crate::json_schema::SchemaError),
    #[error("{0}")]
    Laravel(laravel::Error),
    /// PHP's `AiException`, for errors a provider reports in a successful response.
    #[error("{0}")]
    Ai(String),
    /// PHP's `RateLimitedException`.
    #[error("Application rate limited by AI provider [{0}].")]
    RateLimited(String),
    /// PHP's `InsufficientCreditsException`.
    #[error("AI provider [{0}] has insufficient credits or quota.")]
    InsufficientCredits(String),
    /// PHP's `ProviderOverloadedException`.
    #[error("AI provider [{0}] is overloaded.")]
    ProviderOverloaded(String),
    /// PHP's `ProviderConnectionException`.
    #[error("Could not connect to AI provider [{provider}].")]
    ProviderConnection { provider: String, source: laravel::http::client::Error },
    /// PHP's `InvalidApiKeyException`.
    #[error("Missing or invalid API key for AI provider [{provider}]. {}", request_exception_message(source))]
    InvalidApiKey { provider: String, source: laravel::http::client::Error },
    /// PHP's `StreamErrorException`: the provider reported an error in the stream, or ended it
    /// without completing the step.
    #[error("{}", .0.as_ref().map_or("The provider ended the stream without completing the step.", |e| e.message.as_str()))]
    Stream(Option<Box<crate::streaming::events::Error>>),
    /// PHP's `EmbeddingsCountMismatchException`.
    #[error("Provider returned {actual} embeddings for {expected} inputs.")]
    EmbeddingsCountMismatch { expected: usize, actual: usize },
    /// PHP's `RequestException`: the provider answered with an error status, or the request
    /// could not be sent.
    #[error(transparent)]
    Request(#[from] laravel::http::client::Error),
    /// PHP's `ApprovalMismatchException`: approval decisions that don't match the pending tool
    /// calls, with the approvals that actually are pending. It renders as a `409`.
    #[error("{message}")]
    ApprovalMismatch { message: String, pending: Vec<crate::approvals::PendingApproval> },
    /// PHP's `ToolExecutionException`: a tool's own handler failed, with the handler's message.
    #[error("{0}")]
    ToolExecution(String),
    /// Symfony's YAML `ParseException`: a skill's frontmatter is not valid YAML.
    #[error("{0}")]
    Parse(String),
    /// A run paused for tool approval, but the agent keeps no history to resume it from.
    #[error("Tool approval requires a conversational agent so pending tool calls can be resumed from history.")]
    ApprovalNotResumable,
}

impl From<laravel::Error> for Error {
    fn from(error: laravel::Error) -> Self {
        Error::Laravel(error)
    }
}

/// PHP's `ApprovalMismatchException::render()`: a `409` carrying the approvals that are pending.
/// Other errors render as a plain `500` without their details.
impl laravel::http::IntoResponse for Error {
    fn into_response(self) -> laravel::http::Response {
        use laravel::http::{Json, StatusCode};
        match self {
            Error::ApprovalMismatch { message, pending } => {
                let approvals: Vec<serde_json::Value> = pending.iter().map(crate::approvals::PendingApproval::to_value).collect();
                (StatusCode::CONFLICT, Json(serde_json::json!({"message": message, "approvals": approvals}))).into_response()
            }
            _ => (StatusCode::INTERNAL_SERVER_ERROR, Json(serde_json::json!({"message": "Server Error"}))).into_response(),
        }
    }
}

/// Laravel's `RequestException` message: the status, then the body cut at 120 characters.
fn request_exception_message(error: &laravel::http::client::Error) -> String {
    let Some(response) = error.response() else {
        return error.to_string();
    };
    let body = response.text();
    let summary = match body.char_indices().nth(120) {
        Some((cut, _)) => format!("{} (truncated...)", &body[..cut]),
        None => body.into_owned(),
    };
    format!("HTTP request returned status code {}:\n{summary}\n", response.status().as_u16())
}

impl Error {
    pub(crate) fn invalid(message: impl Into<String>) -> Self {
        Error::InvalidArgument(message.into())
    }

    /// Whether another provider in a failover list should be tried.
    pub fn is_failoverable(&self) -> bool {
        matches!(
            self,
            Error::RateLimited(_) | Error::InsufficientCredits(_) | Error::ProviderOverloaded(_) | Error::ProviderConnection { .. }
        )
    }

    /// The provider's HTTP response, for errors raised from one.
    pub fn response(&self) -> Option<&laravel::http::client::Response> {
        match self {
            Error::Request(error) | Error::InvalidApiKey { source: error, .. } | Error::ProviderConnection { source: error, .. } => error.response(),
            _ => None,
        }
    }
}

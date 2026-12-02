/// Errors raised by the SDK. Variants mirror the PHP exceptions tests assert on.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// PHP's `InvalidArgumentException`.
    #[error("{0}")]
    InvalidArgument(String),
    /// PHP's `RuntimeException`.
    #[error("{0}")]
    Runtime(String),
    /// PHP's `NoSuchToolException`.
    #[error("Tool [{0}] does not exist.")]
    NoSuchTool(String),
    #[error(transparent)]
    Schema(#[from] crate::json_schema::SchemaError),
    #[error("{0}")]
    Laravel(laravel::Error),
}

impl Error {
    pub(crate) fn invalid(message: impl Into<String>) -> Self {
        Error::InvalidArgument(message.into())
    }

    /// Whether another provider in a failover list should be tried.
    pub fn is_failoverable(&self) -> bool {
        false
    }
}

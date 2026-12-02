/// Errors raised by the SDK. Variants mirror the PHP exceptions tests assert on.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// PHP's `InvalidArgumentException`.
    #[error("{0}")]
    InvalidArgument(String),
    #[error(transparent)]
    Schema(#[from] crate::json_schema::SchemaError),
}

impl Error {
    pub(crate) fn invalid(message: impl Into<String>) -> Self {
        Error::InvalidArgument(message.into())
    }
}

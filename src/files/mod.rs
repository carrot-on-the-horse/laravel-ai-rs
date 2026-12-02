//! File attachments (PHP's `Laravel\Ai\Files`). Placeholder until the files phase.

#[derive(Debug, Clone, PartialEq)]
pub enum Attachment {
    /// A document or image by URL.
    Url { url: String, mime_type: Option<String> },
    /// Raw bytes, base64-encoded when sent.
    Base64 { data: String, mime_type: String, name: Option<String> },
    /// A file already uploaded to the provider.
    ProviderId { id: String },
}

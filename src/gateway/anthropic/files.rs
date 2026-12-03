//! PHP's `AnthropicFileGateway`: the Anthropic Files API, behind its beta header.

use laravel::http::client::{Attachment, PendingRequest};
use serde_json::Value;

use crate::files::File;
use crate::files::uploads::{FileGateway, FileResponse, StoredFileResponse, form_fields, prepare_storable_file, resource_id, with_file_headers};
use crate::gateway::http::{FailoverErrors, create_client, with_error_handling};
use crate::providers::Provider;
use crate::Error;

use super::AnthropicGateway;

const PROVIDER_OPTIONS_KEY: &str = "anthropic";

/// Talks to the Anthropic Files API.
#[derive(Debug, Clone, Default)]
pub struct AnthropicFileGateway;

impl FailoverErrors for AnthropicFileGateway {
    fn overloaded_status_codes(&self) -> &[u16] {
        // 529 is Anthropic's own "overloaded" status, plus the shared transient gateway and Cloudflare codes.
        &[529, 502, 503, 504, 520, 522, 524]
    }
}

impl AnthropicFileGateway {
    /// The Files API client: the text client's credentials, with the Files API beta.
    fn client(provider: &Provider) -> PendingRequest {
        let config = provider.config();
        let version = match config.get("version") {
            Some(Value::String(version)) => version.clone(),
            Some(Value::Null) | None => "2023-06-01".to_string(),
            Some(other) => other.to_string(),
        };
        let headers: Vec<(&str, String)> = [
            ("x-api-key", provider.key().unwrap_or_default().to_string()),
            ("anthropic-version", version),
            ("anthropic-beta", "files-api-2025-04-14".to_string()),
        ]
        .into_iter()
        .filter(|(_, value)| !value.is_empty())
        .collect();
        create_client(&AnthropicGateway::base_url(provider), &headers, config.get("headers").and_then(Value::as_object), Some(60))
    }
}

#[async_trait::async_trait]
impl FileGateway for AnthropicFileGateway {
    async fn get_file(&self, provider: &Provider, file_id: &str) -> Result<FileResponse, Error> {
        let request = Self::client(provider).get(format!("files/{}", resource_id(file_id)?));
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;
        Ok(FileResponse::new(data.get("id").and_then(Value::as_str).unwrap_or_default(), data.get("mime_type").and_then(Value::as_str), None)
            .with_raw_response(&response))
    }

    async fn put_file(&self, provider: &Provider, file: &File) -> Result<StoredFileResponse, Error> {
        let (content, mime, name) = prepare_storable_file(file).await?;
        let provider = with_file_headers(provider, file, PROVIDER_OPTIONS_KEY);

        let mut fields = Vec::new();
        form_fields(None, &Value::Object(file.provider_options(PROVIDER_OPTIONS_KEY)), &mut fields);

        let request = Self::client(&provider).attach("file", Attachment::from_data(content, name).mime(mime)).post("files").form(&fields);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;
        Ok(StoredFileResponse::new(data.get("id").and_then(Value::as_str).unwrap_or_default()).with_raw_response(&response))
    }

    async fn delete_file(&self, provider: &Provider, file_id: &str) -> Result<(), Error> {
        let request = Self::client(provider).delete(format!("files/{}", resource_id(file_id)?));
        with_error_handling(self, provider.name(), request).await?;
        Ok(())
    }
}

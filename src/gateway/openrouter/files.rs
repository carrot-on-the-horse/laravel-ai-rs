//! PHP's `OpenRouterFileGateway`: OpenRouter's Files API, always on the global endpoint, which
//! rejects the in-region ones with a 403.

use laravel::http::client::Attachment;
use serde_json::Value;

use crate::files::File;
use crate::files::uploads::{FileGateway, FileResponse, StoredFileResponse, form_fields, prepare_storable_file, resource_id, with_file_headers};
use crate::gateway::http::{FailoverErrors, with_error_handling};
use crate::lab::Lab;
use crate::providers::Provider;
use crate::Error;

const FILES_URL: &str = "https://openrouter.ai/api/v1";

/// Manages files uploaded to OpenRouter.
#[derive(Debug, Clone, Default)]
pub struct OpenRouterFileGateway;

impl FailoverErrors for OpenRouterFileGateway {}

#[async_trait::async_trait]
impl FileGateway for OpenRouterFileGateway {
    async fn get_file(&self, provider: &Provider, file_id: &str) -> Result<FileResponse, Error> {
        let request = super::client(provider, FILES_URL, None).get(format!("files/{}", resource_id(file_id)?));
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;
        Ok(FileResponse::new(
            data.get("id").and_then(Value::as_str).unwrap_or_default(),
            data.get("mime_type").and_then(Value::as_str),
            None,
        )
        .with_raw_response(&response))
    }

    async fn put_file(&self, provider: &Provider, file: &File) -> Result<StoredFileResponse, Error> {
        let (content, mime, name) = prepare_storable_file(file).await?;
        let lab = Lab::OpenRouter.as_str();
        let provider = with_file_headers(provider, file, lab);

        let mut fields = Vec::new();
        form_fields(None, &Value::Object(file.provider_options(lab)), &mut fields);

        let request = super::client(&provider, FILES_URL, None).attach("file", Attachment::from_data(content, name).mime(mime)).post("files").form(&fields);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;
        Ok(StoredFileResponse::new(data.get("id").and_then(Value::as_str).unwrap_or_default()).with_raw_response(&response))
    }

    async fn delete_file(&self, provider: &Provider, file_id: &str) -> Result<(), Error> {
        let request = super::client(provider, FILES_URL, None).delete(format!("files/{}", resource_id(file_id)?));
        with_error_handling(self, provider.name(), request).await?;
        Ok(())
    }
}

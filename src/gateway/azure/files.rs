//! PHP's `AzureOpenAiFileGateway`: OpenAI's Files API on Azure, with the `assistants` purpose
//! and file options resolved for Azure.

use laravel::http::client::Attachment;
use serde_json::Value;

use crate::files::File;
use crate::files::uploads::{FileGateway, FileResponse, StoredFileResponse, form_fields, prepare_storable_file, resource_id, with_file_headers};
use crate::gateway::http::with_error_handling;
use crate::providers::Provider;
use crate::Error;

use super::AzureOpenAiGateway;

const PROVIDER_OPTIONS_KEY: &str = "azure";

#[async_trait::async_trait]
impl FileGateway for AzureOpenAiGateway {
    async fn get_file(&self, provider: &Provider, file_id: &str) -> Result<FileResponse, Error> {
        let request = Self::client(provider, None).get(format!("files/{}", resource_id(file_id)?));
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;
        Ok(FileResponse::new(data.get("id").and_then(Value::as_str).unwrap_or_default(), None, None).with_raw_response(&response))
    }

    async fn put_file(&self, provider: &Provider, file: &File) -> Result<StoredFileResponse, Error> {
        let (content, mime, name) = prepare_storable_file(file).await?;
        let provider = with_file_headers(provider, file, PROVIDER_OPTIONS_KEY);

        let mut body = serde_json::Map::new();
        body.insert("purpose".into(), "assistants".into());
        body.extend(file.provider_options(PROVIDER_OPTIONS_KEY));
        let mut fields = Vec::new();
        form_fields(None, &Value::Object(body), &mut fields);

        let request = Self::client(&provider, None).attach("file", Attachment::from_data(content, name).mime(mime)).post("files").form(&fields);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;
        Ok(StoredFileResponse::new(data.get("id").and_then(Value::as_str).unwrap_or_default()).with_raw_response(&response))
    }

    async fn delete_file(&self, provider: &Provider, file_id: &str) -> Result<(), Error> {
        let request = Self::client(provider, None).delete(format!("files/{}", resource_id(file_id)?));
        with_error_handling(self, provider.name(), request).await?;
        Ok(())
    }
}

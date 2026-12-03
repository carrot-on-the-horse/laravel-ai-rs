//! PHP's `GeminiFileGateway`: the Files API, with uploads through `/upload/v1beta/files`.

use laravel::http::client::{Attachment, PendingRequest};
use serde_json::{Value, json};

use crate::files::File;
use crate::files::uploads::{FileGateway, FileResponse, StoredFileResponse, form_fields, prepare_storable_file, resource_id, with_file_headers};
use crate::gateway::http::{create_client, with_error_handling};
use crate::providers::Provider;
use crate::Error;

use super::GeminiGateway;

/// `files/{id}`, accepting ids with or without the prefix.
fn normalize_file_id(file_id: &str) -> Result<String, Error> {
    Ok(format!("files/{}", resource_id(file_id.strip_prefix("files/").unwrap_or(file_id))?))
}

fn client(provider: &Provider) -> PendingRequest {
    let headers: Vec<(&str, String)> =
        provider.key().filter(|key| !key.is_empty()).map(|key| ("x-goog-api-key", key.to_string())).into_iter().collect();
    create_client(&GeminiGateway::base_url(provider), &headers, provider.config().get("headers").and_then(Value::as_object), None)
}

#[async_trait::async_trait]
impl FileGateway for GeminiGateway {
    async fn get_file(&self, provider: &Provider, file_id: &str) -> Result<FileResponse, Error> {
        let url = format!("{}/{}", Self::base_url(provider), normalize_file_id(file_id)?);
        let response = with_error_handling(self, provider.name(), client(provider).get(url)).await?;
        let data: Value = response.json().map_err(Error::Request)?;
        Ok(FileResponse::new(
            data.get("name").and_then(Value::as_str).unwrap_or_default(),
            data.get("mimeType").and_then(Value::as_str),
            None,
        )
        .with_raw_response(&response))
    }

    async fn put_file(&self, provider: &Provider, file: &File) -> Result<StoredFileResponse, Error> {
        let (content, mime, name) = prepare_storable_file(file).await?;
        let upload_url = Self::base_url(provider).replace("/v1beta", "/upload/v1beta");
        let provider = with_file_headers(provider, file, "gemini");

        let mut metadata = json!({"file": {"display_name": name}});
        crate::support::replace_recursive(&mut metadata, Value::Object(file.provider_options("gemini")));
        let mut fields = Vec::new();
        form_fields(None, &metadata, &mut fields);

        let request = client(&provider).attach("file", Attachment::from_data(content, name).mime(mime)).post(format!("{upload_url}/files")).form(&fields);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;
        Ok(StoredFileResponse::new(data.pointer("/file/name").and_then(Value::as_str).unwrap_or_default()).with_raw_response(&response))
    }

    async fn delete_file(&self, provider: &Provider, file_id: &str) -> Result<(), Error> {
        let url = format!("{}/{}", Self::base_url(provider), normalize_file_id(file_id)?);
        with_error_handling(self, provider.name(), client(provider).delete(url)).await?;
        Ok(())
    }
}

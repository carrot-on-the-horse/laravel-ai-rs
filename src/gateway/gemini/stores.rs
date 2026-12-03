//! PHP's `GeminiStoreGateway`: File Search stores, whose imports run as long operations.

use std::sync::Arc;
use std::time::Duration;

use laravel::http::client::{PendingRequest, Response};
use serde_json::{Map, Value, json};

use crate::files::uploads::resource_id;
use crate::gateway::http::{create_client, with_error_handling};
use crate::providers::Provider;
use crate::stores::{Store, StoreDocument, StoreDocumentStatus, StoreFileCounts, StoreGateway};
use crate::Error;

use super::GeminiGateway;

const IMPORT_POLL_ATTEMPTS: usize = 60;
const IMPORT_POLL_INTERVAL: Duration = Duration::from_secs(5);

fn client(provider: &Provider) -> PendingRequest {
    let headers: Vec<(&str, String)> =
        provider.key().filter(|key| !key.is_empty()).map(|key| ("x-goog-api-key", key.to_string())).into_iter().collect();
    create_client(&GeminiGateway::base_url(provider), &headers, provider.config().get("headers").and_then(Value::as_object), None)
}

/// `fileSearchStores/{id}`, accepting ids with or without the prefix.
fn normalize_store_id(store_id: &str) -> Result<String, Error> {
    Ok(format!("fileSearchStores/{}", resource_id(store_id.strip_prefix("fileSearchStores/").unwrap_or(store_id))?))
}

/// `files/{id}`, accepting ids with or without the prefix.
fn normalize_file_id(file_id: &str) -> Result<String, Error> {
    Ok(format!("files/{}", resource_id(file_id.strip_prefix("files/").unwrap_or(file_id))?))
}

/// `{store}/documents/{id}`, accepting a full path or a `documents/` or `files/` prefix.
fn normalize_document_id(store_id: &str, document_id: &str) -> Result<String, Error> {
    let full = format!("{store_id}/documents/");
    let id = [full.as_str(), "documents/", "files/"]
        .iter()
        .find_map(|prefix| document_id.strip_prefix(prefix))
        .unwrap_or(document_id);
    Ok(format!("{full}{}", resource_id(id)?))
}

fn basename(name: &str) -> String {
    name.rsplit('/').next().unwrap_or(name).to_string()
}

fn json_of(response: &Response) -> Result<Value, Error> {
    if response.bytes().is_empty() {
        return Ok(Value::Null);
    }
    response.json().map_err(Error::Request)
}

/// Metadata in Gemini's `customMetadata` format.
fn format_metadata(metadata: &Map<String, Value>) -> Value {
    Value::Array(
        metadata
            .iter()
            .map(|(key, value)| match value {
                Value::Number(_) => json!({"key": key, "numericValue": value}),
                Value::String(s) if s.trim().parse::<f64>().is_ok() => json!({"key": key, "numericValue": value}),
                Value::Array(_) | Value::Object(_) => json!({"key": key, "stringListValue": {"values": value}}),
                Value::String(s) => json!({"key": key, "stringValue": s}),
                Value::Bool(b) => json!({"key": key, "stringValue": if *b { "1" } else { "" }}),
                Value::Null => json!({"key": key, "stringValue": ""}),
            })
            .collect(),
    )
}

/// Metadata read back from Gemini's `customMetadata` format.
fn parse_metadata(metadata: Option<&Value>) -> Map<String, Value> {
    metadata
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|entry| {
            let key = entry.get("key")?.as_str()?.to_string();
            let value = if let Some(number) = entry.get("numericValue").filter(|v| !v.is_null()) {
                number.clone()
            } else if let Some(list) = entry.get("stringListValue").filter(|v| !v.is_null()) {
                list.get("values").cloned().unwrap_or_else(|| json!([]))
            } else {
                entry.get("stringValue").cloned().unwrap_or(Value::Null)
            };
            Some((key, value))
        })
        .collect()
}

fn document_status(state: Option<&str>) -> Option<StoreDocumentStatus> {
    match state? {
        "STATE_ACTIVE" => Some(StoreDocumentStatus::Completed),
        "STATE_PENDING" => Some(StoreDocumentStatus::Pending),
        "STATE_FAILED" => Some(StoreDocumentStatus::Failed),
        _ => None,
    }
}

/// A query-string value, encoded as PHP's `http_build_query` does.
fn query_value(value: &str) -> String {
    url::form_urlencoded::byte_serialize(value.as_bytes()).collect()
}

impl GeminiGateway {
    /// Poll an import operation until it is done, giving up after five minutes.
    async fn wait_for_import_operation(&self, provider: &Provider, mut operation: Value) -> Result<Value, Error> {
        let name = operation.get("name").and_then(Value::as_str).unwrap_or_default().to_string();
        let mut attempt = 0;
        while !operation.get("done").and_then(Value::as_bool).unwrap_or(false) {
            if attempt >= IMPORT_POLL_ATTEMPTS {
                return Err(Error::Ai("Gemini Error: [timeout] File import operation did not complete.".into()));
            }
            crate::support::sleep(IMPORT_POLL_INTERVAL).await;
            let url = format!("{}/{name}", Self::base_url(provider));
            operation = json_of(&with_error_handling(self, provider.name(), client(provider).get(url)).await?)?;
            attempt += 1;
        }
        Ok(operation)
    }
}

#[async_trait::async_trait]
impl StoreGateway for GeminiGateway {
    async fn get_store(&self, provider: &Arc<Provider>, store_id: &str) -> Result<Store, Error> {
        let url = format!("{}/{}", Self::base_url(provider), normalize_store_id(store_id)?);
        let data = json_of(&with_error_handling(self, provider.name(), client(provider).get(url)).await?)?;
        let count = |key: &str| data.get(key).and_then(Value::as_u64).unwrap_or(0);
        Ok(Store::new(
            provider.clone(),
            data.get("name").and_then(Value::as_str).unwrap_or_default(),
            data.get("displayName").and_then(Value::as_str),
            StoreFileCounts::new(count("activeDocumentsCount"), count("pendingDocumentsCount"), count("failedDocumentsCount")),
            true,
        ))
    }

    async fn create_store(
        &self,
        provider: &Arc<Provider>,
        name: &str,
        _description: Option<&str>,
        file_ids: &[String],
        _expires_when_idle_for: Option<Duration>,
    ) -> Result<Store, Error> {
        let url = format!("{}/fileSearchStores", Self::base_url(provider));
        let request = client(provider).post(url).json(json!({"displayName": name}));
        let data = json_of(&with_error_handling(self, provider.name(), request).await?)?;
        let store = self.get_store(provider, data.get("name").and_then(Value::as_str).unwrap_or_default()).await?;
        for file_id in file_ids {
            self.add_file(provider, &store.id, file_id, &Map::new()).await?;
        }
        Ok(store)
    }

    async fn add_file(&self, provider: &Provider, store_id: &str, file_id: &str, metadata: &Map<String, Value>) -> Result<String, Error> {
        let store_id = normalize_store_id(store_id)?;
        let mut body = json!({"fileName": normalize_file_id(file_id)?});
        if !metadata.is_empty() {
            body["customMetadata"] = format_metadata(metadata);
        }
        let url = format!("{}/{store_id}:importFile", Self::base_url(provider));
        let operation = json_of(&with_error_handling(self, provider.name(), client(provider).post(url).json(&body)).await?)?;
        let operation = self.wait_for_import_operation(provider, operation).await?;

        if let Some(error) = operation.get("error").filter(|e| !e.is_null()) {
            let code = match error.get("code") {
                Some(Value::String(s)) => s.clone(),
                Some(v) if !v.is_null() => v.to_string(),
                _ => "unknown".into(),
            };
            let message = error.get("message").and_then(Value::as_str).unwrap_or("Unknown Gemini error.");
            return Err(Error::Ai(format!("Gemini Error: [{code}] {message}")));
        }

        match operation.pointer("/response/documentName").and_then(Value::as_str) {
            Some(name) if !name.is_empty() => Ok(basename(name)),
            _ => Err(Error::Ai("Gemini Error: [invalid_response] File import completed without a document name.".into())),
        }
    }

    async fn list_files(&self, provider: &Provider, store_id: &str) -> Result<Vec<StoreDocument>, Error> {
        let store_id = normalize_store_id(store_id)?;
        let mut documents = Vec::new();
        let mut page_token: Option<String> = None;
        loop {
            let mut url = format!("{}/{store_id}/documents?pageSize=20", Self::base_url(provider));
            if let Some(token) = &page_token {
                url.push_str(&format!("&pageToken={}", query_value(token)));
            }
            let data = json_of(&with_error_handling(self, provider.name(), client(provider).get(url)).await?)?;
            for document in data.get("documents").and_then(Value::as_array).into_iter().flatten() {
                let mut entry = StoreDocument::new(basename(document.get("name").and_then(Value::as_str).unwrap_or_default()));
                entry.status = document_status(document.get("state").and_then(Value::as_str));
                entry.metadata = parse_metadata(document.get("customMetadata"));
                documents.push(entry);
            }
            page_token = data.get("nextPageToken").and_then(Value::as_str).filter(|t| !t.trim().is_empty()).map(str::to_string);
            if page_token.is_none() {
                return Ok(documents);
            }
        }
    }

    async fn remove_file(&self, provider: &Provider, store_id: &str, document_id: &str) -> Result<bool, Error> {
        let store_id = normalize_store_id(store_id)?;
        let document_id = normalize_document_id(&store_id, document_id)?;
        // Gemini only accepts force as a query parameter, and refuses to delete a document that still has chunks without it.
        let url = format!("{}/{document_id}?force=true", Self::base_url(provider));
        with_error_handling(self, provider.name(), client(provider).delete(url)).await?;
        Ok(true)
    }

    async fn delete_store(&self, provider: &Provider, store_id: &str) -> Result<bool, Error> {
        let url = format!("{}/{}?force=true", Self::base_url(provider), normalize_store_id(store_id)?);
        with_error_handling(self, provider.name(), client(provider).delete(url)).await?;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn document_ids_keep_one_path_segment() {
        let store = "fileSearchStores/store123";
        assert_eq!(normalize_document_id(store, "files/doc456").unwrap(), "fileSearchStores/store123/documents/doc456");
        assert_eq!(normalize_document_id(store, "documents/../../store456").unwrap(), "fileSearchStores/store123/documents/..%2F..%2Fstore456");
    }

    #[test]
    fn metadata_round_trips() {
        let metadata: Map<String, Value> = serde_json::from_value(json!({"company": "laravel", "priority": 5, "tags": ["php"]})).unwrap();
        assert_eq!(parse_metadata(Some(&format_metadata(&metadata))), metadata);
    }
}

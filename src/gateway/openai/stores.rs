//! PHP's `OpenAiStoreGateway`, and `AzureOpenAiStoreGateway`, which extends it with only a
//! different client: OpenAI's vector stores, for any gateway that names its client.

use std::sync::Arc;
use std::time::Duration;

use laravel::http::client::{PendingRequest, Response};
use serde_json::{Map, Value, json};

use crate::files::uploads::resource_id;
use crate::gateway::http::{FailoverErrors, with_error_handling};
use crate::providers::Provider;
use crate::stores::{Store, StoreDocument, StoreDocumentStatus, StoreFileCounts, StoreGateway};
use crate::Error;

/// A gateway that speaks OpenAI's vector store API through its own client.
pub(crate) trait VectorStoreClient: FailoverErrors + Clone + Send + Sync + 'static {
    fn store_client(provider: &Provider) -> PendingRequest;
}

impl VectorStoreClient for super::OpenAiGateway {
    fn store_client(provider: &Provider) -> PendingRequest {
        Self::client(provider, None)
    }
}

impl VectorStoreClient for crate::gateway::azure::AzureOpenAiGateway {
    fn store_client(provider: &Provider) -> PendingRequest {
        Self::client(provider, None)
    }
}

fn json_of(response: &Response) -> Result<Value, Error> {
    if response.bytes().is_empty() {
        return Ok(Value::Null);
    }
    response.json().map_err(Error::Request)
}

fn document_status(status: Option<&str>) -> Option<StoreDocumentStatus> {
    match status? {
        "completed" => Some(StoreDocumentStatus::Completed),
        "in_progress" => Some(StoreDocumentStatus::Pending),
        "failed" | "cancelled" => Some(StoreDocumentStatus::Failed),
        _ => None,
    }
}

/// A query-string value, encoded as PHP's `http_build_query` does.
fn query_value(value: &str) -> String {
    url::form_urlencoded::byte_serialize(value.as_bytes()).collect()
}

#[async_trait::async_trait]
impl<G: VectorStoreClient> StoreGateway for G {
    async fn get_store(&self, provider: &Arc<Provider>, store_id: &str) -> Result<Store, Error> {
        let request = Self::store_client(provider).get(format!("vector_stores/{}", resource_id(store_id)?));
        let data = json_of(&with_error_handling(self, provider.name(), request).await?)?;
        let count = |key: &str| data.pointer(&format!("/file_counts/{key}")).and_then(Value::as_u64).unwrap_or(0);
        Ok(Store::new(
            provider.clone(),
            data.get("id").and_then(Value::as_str).unwrap_or_default(),
            data.get("name").and_then(Value::as_str),
            StoreFileCounts::new(count("completed"), count("in_progress"), count("failed")),
            data.get("status").and_then(Value::as_str) == Some("completed"),
        ))
    }

    async fn create_store(
        &self,
        provider: &Arc<Provider>,
        name: &str,
        description: Option<&str>,
        file_ids: &[String],
        expires_when_idle_for: Option<Duration>,
    ) -> Result<Store, Error> {
        let mut body = Map::new();
        body.insert("name".into(), name.into());
        if let Some(description) = description.filter(|d| !d.trim().is_empty()) {
            body.insert("metadata".into(), json!({"description": description}));
        }
        if !file_ids.is_empty() {
            body.insert("file_ids".into(), file_ids.into());
        }
        if let Some(duration) = expires_when_idle_for {
            body.insert("expires_after".into(), json!({"anchor": "last_active_at", "days": (duration.as_secs() / 86_400).max(1)}));
        }

        let request = Self::store_client(provider).post("vector_stores").json(&body);
        let data = json_of(&with_error_handling(self, provider.name(), request).await?)?;
        self.get_store(provider, data.get("id").and_then(Value::as_str).unwrap_or_default()).await
    }

    async fn add_file(&self, provider: &Provider, store_id: &str, file_id: &str, metadata: &Map<String, Value>) -> Result<String, Error> {
        let mut body = json!({"file_id": file_id});
        if !metadata.is_empty() {
            body["attributes"] = Value::Object(metadata.clone());
        }
        let request = Self::store_client(provider).post(format!("vector_stores/{}/files", resource_id(store_id)?)).json(&body);
        let data = json_of(&with_error_handling(self, provider.name(), request).await?)?;
        Ok(data.get("id").and_then(Value::as_str).unwrap_or_default().to_string())
    }

    async fn list_files(&self, provider: &Provider, store_id: &str) -> Result<Vec<StoreDocument>, Error> {
        let store_id = resource_id(store_id)?;
        let mut documents = Vec::new();
        let mut after: Option<String> = None;
        loop {
            let mut url = format!("vector_stores/{store_id}/files?limit=100");
            if let Some(after) = &after {
                url.push_str(&format!("&after={}", query_value(after)));
            }
            let data = json_of(&with_error_handling(self, provider.name(), Self::store_client(provider).get(url)).await?)?;
            for file in data.get("data").and_then(Value::as_array).into_iter().flatten() {
                let id = file.get("id").and_then(Value::as_str).unwrap_or_default();
                let mut document = StoreDocument::new(id).with_file_id(id);
                document.status = document_status(file.get("status").and_then(Value::as_str));
                document.metadata = file.get("attributes").and_then(Value::as_object).cloned().unwrap_or_default();
                documents.push(document);
            }
            after = data.get("last_id").and_then(Value::as_str).filter(|id| !id.trim().is_empty()).map(str::to_string);
            if data.get("has_more") != Some(&Value::Bool(true)) || after.is_none() {
                return Ok(documents);
            }
        }
    }

    async fn remove_file(&self, provider: &Provider, store_id: &str, document_id: &str) -> Result<bool, Error> {
        let url = format!("vector_stores/{}/files/{}", resource_id(store_id)?, resource_id(document_id)?);
        let data = json_of(&with_error_handling(self, provider.name(), Self::store_client(provider).delete(url)).await?)?;
        Ok(data.get("deleted").and_then(Value::as_bool).unwrap_or(false))
    }

    async fn delete_store(&self, provider: &Provider, store_id: &str) -> Result<bool, Error> {
        let url = format!("vector_stores/{}", resource_id(store_id)?);
        let data = json_of(&with_error_handling(self, provider.name(), Self::store_client(provider).delete(url)).await?)?;
        Ok(data.get("deleted").and_then(Value::as_bool).unwrap_or(false))
    }
}

//! PHP's `JinaGateway`: text embeddings and reranking.

use serde_json::{Map, Value, json};

use crate::embeddings::{EmbeddingGateway, EmbeddingInput, EmbeddingsResponse};
use crate::gateway::http::{FailoverErrors, create_client, with_error_handling};
use crate::providers::Provider;
use crate::reranking::{RerankingGateway, RerankingResponse, RerankingUsage, ranked_documents, rerank_body};
use crate::responses::data::{Meta, Usage};
use crate::Error;

#[derive(Debug, Clone, Default)]
pub struct JinaGateway;

impl FailoverErrors for JinaGateway {}

impl JinaGateway {
    fn client(provider: &Provider, timeout: u64) -> laravel::http::client::PendingRequest {
        let url = provider.config().get("url").and_then(Value::as_str).unwrap_or("https://api.jina.ai/v1").trim_end_matches('/');
        create_client(
            url,
            &[("Authorization", format!("Bearer {}", provider.key().unwrap_or_default())), ("Content-Type", "application/json".into())],
            provider.config().get("headers").and_then(Value::as_object),
            Some(timeout),
        )
    }
}

#[async_trait::async_trait]
impl EmbeddingGateway for JinaGateway {
    async fn generate_embeddings(
        &self,
        provider: &Provider,
        model: &str,
        inputs: &[EmbeddingInput],
        dimensions: u32,
        timeout: u64,
        provider_options: &Map<String, Value>,
    ) -> Result<EmbeddingsResponse, Error> {
        let mut body = Map::new();
        body.insert("task".into(), "retrieval.passage".into());
        body.extend(provider_options.clone());
        body.insert("model".into(), model.into());
        body.insert("input".into(), inputs.iter().filter_map(EmbeddingInput::as_text).map(|text| json!({"text": text})).collect());
        body.insert("dimensions".into(), dimensions.into());

        let request = Self::client(provider, timeout).post("/embeddings").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;

        let embeddings = data
            .get("data")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .map(|item| item.get("embedding").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_f64).collect())
            .collect();
        Ok(EmbeddingsResponse::new(
            embeddings,
            Usage { input_tokens: data.pointer("/usage/total_tokens").and_then(Value::as_u64).unwrap_or(0), output_tokens: 0 },
            Meta::new(provider.name(), model),
        )
        .with_raw_response(&response))
    }
}

#[async_trait::async_trait]
impl RerankingGateway for JinaGateway {
    async fn rerank(
        &self,
        provider: &Provider,
        model: &str,
        documents: &[String],
        query: &str,
        limit: Option<usize>,
        timeout: u64,
        provider_options: &Map<String, Value>,
    ) -> Result<RerankingResponse, Error> {
        let body = rerank_body(model, query, documents, "top_n", limit, provider_options);
        let request = Self::client(provider, timeout).post("/rerank").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;

        Ok(RerankingResponse::new(
            ranked_documents(data.get("results"), documents),
            RerankingUsage { input_tokens: data.pointer("/usage/total_tokens").and_then(Value::as_u64).unwrap_or(0), search_units: None },
            Meta::new(provider.name(), model),
        )
        .with_raw_response(&response))
    }
}

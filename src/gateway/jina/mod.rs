//! PHP's `JinaGateway`. Reranking is ported; embeddings come with their tests.

use serde_json::{Map, Value};

use crate::gateway::http::{FailoverErrors, create_client, with_error_handling};
use crate::providers::Provider;
use crate::reranking::{RerankingGateway, RerankingResponse, RerankingUsage, ranked_documents, rerank_body};
use crate::responses::data::Meta;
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

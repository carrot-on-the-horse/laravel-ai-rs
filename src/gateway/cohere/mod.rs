//! PHP's `CohereGateway`: chat, embeddings and reranking.

mod chat;
mod stream;

use std::sync::Arc;

use laravel::stream::BoxStream;
use serde_json::{Map, Value, json};

use crate::embeddings::{EmbeddingGateway, EmbeddingInput, EmbeddingsResponse};
use crate::gateway::http::{FailoverErrors, create_client, with_error_handling};
use crate::gateway::{StepRequest, StepResponse, TextGateway};
use crate::providers::Provider;
use crate::responses::RawResponse;
use crate::responses::data::{Meta, Usage};
use crate::streaming::StepItem;
use crate::Error;

#[derive(Debug, Clone, Default)]
pub struct CohereGateway;

impl FailoverErrors for CohereGateway {}

#[async_trait::async_trait]
impl TextGateway for CohereGateway {
    async fn generate_text_step(&self, request: StepRequest) -> Result<StepResponse, Error> {
        let body = chat::build_body(&request).await?;
        let http = Self::client(&request.provider, request.timeout.unwrap_or(60)).post("/chat").json(&body);
        let response = with_error_handling(self, request.provider.name(), http).await?;
        let data: Value = response.json().unwrap_or_default();

        chat::validate_text_response(&data)?;

        let has_schema = request.schema.as_ref().is_some_and(|s| !s.is_empty());
        let mut step = chat::parse_text_response(&data, &request.provider, &request.model, has_schema);
        step.raw = Some(RawResponse::from(&response));
        Ok(step)
    }

    fn generate_stream_step(self: Arc<Self>, invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
        stream::stream_step(self, invocation_id, request)
    }
}

impl CohereGateway {
    pub(crate) fn client(provider: &Provider, timeout: u64) -> laravel::http::client::PendingRequest {
        let url = provider.config().get("url").and_then(Value::as_str).unwrap_or("https://api.cohere.com/v2");
        create_client(
            url,
            &[("Authorization", format!("Bearer {}", provider.key().unwrap_or_default())), ("Content-Type", "application/json".into())],
            provider.config().get("headers").and_then(Value::as_object),
            Some(timeout),
        )
    }
}

#[async_trait::async_trait]
impl EmbeddingGateway for CohereGateway {
    async fn generate_embeddings(
        &self,
        provider: &Provider,
        model: &str,
        inputs: &[EmbeddingInput],
        _dimensions: u32,
        timeout: u64,
        provider_options: &Map<String, Value>,
    ) -> Result<EmbeddingsResponse, Error> {
        let mut body = json!({"input_type": "search_document", "embedding_types": ["float"]}).as_object().cloned().unwrap_or_default();
        body.extend(provider_options.clone());
        body.insert("model".into(), model.into());
        body.insert("texts".into(), inputs.iter().filter_map(EmbeddingInput::as_text).collect::<Vec<_>>().into());

        let request = Self::client(provider, timeout).post("/embed").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;

        Ok(EmbeddingsResponse::new(
            parse_embeddings(data.get("embeddings"))?,
            Usage { input_tokens: data.pointer("/meta/billed_units/input_tokens").and_then(Value::as_u64).unwrap_or(0), output_tokens: 0 },
            Meta::new(provider.name(), model),
        )
        .with_raw_response(&response))
    }
}

/// PHP's `parseCohereEmbeddings()`: a bare list of vectors, or the float ones of an object
/// keyed by embedding type.
pub fn parse_embeddings(embeddings: Option<&Value>) -> Result<Vec<Vec<f64>>, Error> {
    match embeddings {
        Some(Value::Object(map)) => match map.get("float") {
            Some(list) => Ok(vectors(list)),
            None => Err(Error::Ai(format!(
                "Cohere returned [{}] embeddings, but only float embeddings are supported.",
                map.keys().cloned().collect::<Vec<_>>().join(", ")
            ))),
        },
        Some(list) => Ok(vectors(list)),
        None => Ok(Vec::new()),
    }
}

pub(crate) fn vectors(list: &Value) -> Vec<Vec<f64>> {
    list.as_array()
        .into_iter()
        .flatten()
        .map(|vector| vector.as_array().into_iter().flatten().filter_map(Value::as_f64).collect())
        .collect()
}

#[async_trait::async_trait]
impl crate::reranking::RerankingGateway for CohereGateway {
    async fn rerank(
        &self,
        provider: &Provider,
        model: &str,
        documents: &[String],
        query: &str,
        limit: Option<usize>,
        timeout: u64,
        provider_options: &Map<String, Value>,
    ) -> Result<crate::reranking::RerankingResponse, Error> {
        let body = crate::reranking::rerank_body(model, query, documents, "top_n", limit, provider_options);
        let request = Self::client(provider, timeout).post("/rerank").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;

        Ok(crate::reranking::RerankingResponse::new(
            crate::reranking::ranked_documents(data.get("results"), documents),
            crate::reranking::RerankingUsage {
                input_tokens: data.pointer("/meta/billed_units/input_tokens").and_then(Value::as_u64).unwrap_or(0),
                search_units: data.pointer("/meta/billed_units/search_units").and_then(Value::as_f64),
            },
            Meta::new(provider.name(), model),
        )
        .with_raw_response(&response))
    }
}

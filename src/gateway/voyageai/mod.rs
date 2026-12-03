//! PHP's `VoyageAiGateway`: embeddings (text and multimodal) and reranking.

use serde_json::{Map, Value, json};

use crate::embeddings::{EmbeddingGateway, EmbeddingInput, EmbeddingsResponse};
use crate::files::{FileKind, FileSource};
use crate::gateway::http::{FailoverErrors, create_client, with_error_handling};
use crate::providers::Provider;
use crate::reranking::{RerankingGateway, RerankingResponse, RerankingUsage, ranked_documents, rerank_body};
use crate::responses::data::{Meta, Usage};
use crate::Error;

#[derive(Debug, Clone, Default)]
pub struct VoyageAiGateway;

impl FailoverErrors for VoyageAiGateway {}

/// The models served by Voyage AI's multimodal embeddings endpoint.
pub(crate) const MULTIMODAL_MODELS: [&str; 2] = ["voyage-multimodal-3.5", "voyage-multimodal-3"];

impl VoyageAiGateway {
    fn client(provider: &Provider, timeout: u64) -> laravel::http::client::PendingRequest {
        let url = provider.config().get("url").and_then(Value::as_str).unwrap_or("https://api.voyageai.com/v1").trim_end_matches('/');
        create_client(
            url,
            &[("Authorization", format!("Bearer {}", provider.key().unwrap_or_default()))],
            provider.config().get("headers").and_then(Value::as_object),
            Some(timeout),
        )
    }

    /// PHP's `generateMultimodalEmbeddings()`.
    async fn generate_multimodal_embeddings(
        &self,
        provider: &Provider,
        model: &str,
        inputs: &[EmbeddingInput],
        dimensions: u32,
        timeout: u64,
        provider_options: &Map<String, Value>,
    ) -> Result<EmbeddingsResponse, Error> {
        if model == "voyage-multimodal-3" && dimensions != 1024 {
            return Err(Error::invalid(
                "Model [voyage-multimodal-3] only supports 1024 dimension embeddings. Use [voyage-multimodal-3.5] for other dimensions.",
            ));
        }

        validate_multimodal_input_sources(inputs)?;

        let mut mapped = Vec::with_capacity(inputs.len());
        for input in inputs {
            mapped.push(json!({"content": [map_multimodal_input(input).await?]}));
        }

        let mut body = provider_options.clone();
        body.insert("model".into(), model.into());
        body.insert("inputs".into(), mapped.into());
        if model != "voyage-multimodal-3" {
            body.insert("output_dimension".into(), dimensions.into());
        }

        let request = Self::client(provider, timeout).post("/multimodalembeddings").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;

        let input_tokens = data.pointer("/usage/total_tokens").or_else(|| data.get("total_tokens")).and_then(Value::as_u64).unwrap_or(0);
        Ok(EmbeddingsResponse::new(embeddings(&data), Usage { input_tokens, output_tokens: 0 }, Meta::new(provider.name(), model))
            .with_raw_response(&response))
    }
}

fn embeddings(data: &Value) -> Vec<Vec<f64>> {
    data.get("data")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|item| item.get("embedding").and_then(Value::as_array).into_iter().flatten().filter_map(Value::as_f64).collect())
        .collect()
}

/// PHP's `multimodalEmbeddingInputSource()`: whether a media input is a URL or base64 content.
fn input_source(input: &EmbeddingInput) -> Option<&'static str> {
    let EmbeddingInput::File(file) = input else { return None };
    if !matches!(file.kind, FileKind::Image | FileKind::Video) {
        return None;
    }
    match file.source {
        FileSource::Remote(_) => Some("url"),
        FileSource::Provider(_) | FileSource::S3 { .. } => None,
        _ => Some("base64"),
    }
}

/// PHP's `validateMultimodalEmbeddingInputSources()`: one request may not mix URL and base64 media.
fn validate_multimodal_input_sources(inputs: &[EmbeddingInput]) -> Result<(), Error> {
    let mut source = None;
    for input_source in inputs.iter().filter_map(input_source) {
        if *source.get_or_insert(input_source) != input_source {
            return Err(Error::invalid("Voyage AI multimodal embeddings inputs must use either URL media or base64 media exclusively."));
        }
    }
    Ok(())
}

/// PHP's `mapMultimodalEmbeddingInput()`.
async fn map_multimodal_input(input: &EmbeddingInput) -> Result<Value, Error> {
    let file = match input {
        EmbeddingInput::Text(text) => return Ok(json!({"type": "text", "text": text})),
        EmbeddingInput::File(file) => file,
    };
    let (kind, default_mime) = match file.kind {
        FileKind::Image => ("image", "image/png"),
        FileKind::Video => ("video", "video/mp4"),
        _ => return Err(unsupported(file)),
    };
    match &file.source {
        FileSource::Remote(url) => Ok(json!({"type": format!("{kind}_url"), format!("{kind}_url"): url})),
        FileSource::Provider(_) | FileSource::S3 { .. } => Err(unsupported(file)),
        _ => {
            let mime = file.mime_type().unwrap_or_else(|| default_mime.to_string());
            let base64 = file.base64().await?;
            Ok(json!({"type": format!("{kind}_base64"), format!("{kind}_base64"): format!("data:{mime};base64,{base64}")}))
        }
    }
}

fn unsupported(file: &crate::files::File) -> Error {
    Error::invalid(format!("Unsupported Voyage AI multimodal embeddings input type [{:?}]", file.kind))
}

#[async_trait::async_trait]
impl EmbeddingGateway for VoyageAiGateway {
    async fn generate_embeddings(
        &self,
        provider: &Provider,
        model: &str,
        inputs: &[EmbeddingInput],
        dimensions: u32,
        timeout: u64,
        provider_options: &Map<String, Value>,
    ) -> Result<EmbeddingsResponse, Error> {
        if MULTIMODAL_MODELS.contains(&model) || inputs.iter().any(|input| input.as_text().is_none()) {
            return self.generate_multimodal_embeddings(provider, model, inputs, dimensions, timeout, provider_options).await;
        }

        let mut body = provider_options.clone();
        body.insert("model".into(), model.into());
        body.insert("input".into(), inputs.iter().filter_map(EmbeddingInput::as_text).collect::<Vec<_>>().into());
        body.insert("output_dimension".into(), dimensions.into());

        let request = Self::client(provider, timeout).post("/embeddings").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;

        Ok(EmbeddingsResponse::new(
            embeddings(&data),
            Usage { input_tokens: data.pointer("/usage/total_tokens").and_then(Value::as_u64).unwrap_or(0), output_tokens: 0 },
            Meta::new(provider.name(), model),
        )
        .with_raw_response(&response))
    }
}

#[async_trait::async_trait]
impl RerankingGateway for VoyageAiGateway {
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
        let body = rerank_body(model, query, documents, "top_k", limit, provider_options);
        let request = Self::client(provider, timeout).post("/rerank").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;

        Ok(RerankingResponse::new(
            ranked_documents(data.get("data"), documents),
            RerankingUsage { input_tokens: data.pointer("/usage/total_tokens").and_then(Value::as_u64).unwrap_or(0), search_units: None },
            Meta::new(provider.name(), model),
        )
        .with_raw_response(&response))
    }
}

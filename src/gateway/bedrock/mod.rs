//! The Amazon Bedrock gateway (PHP's `Laravel\Ai\Gateway\Bedrock`): text through the Converse
//! API, and embeddings, images and reranking through `InvokeModel`.
//!
//! PHP talks to Bedrock with the AWS SDK; here the same REST endpoints are called with the HTTP
//! client, authenticated with a Bedrock API key (bearer token) or Signature Version 4.

pub mod attachments;
pub mod auth;
mod eventstream;
pub mod exception;
pub mod image;
pub mod request;
pub mod settings;
mod stream;

use std::sync::Arc;
use std::time::SystemTime;

use laravel::http::client::{self, PendingRequest, Response, StreamedResponse};
use laravel::stream::BoxStream;
use serde_json::{Map, Value, json};

use crate::gateway::http::create_client;
use crate::gateway::text_loop::join_reasoning;
use crate::gateway::{StepRequest, StepResponse, TextGateway, decode_structured_output};
use crate::providers::Provider;
use crate::responses::RawResponse;
use crate::responses::data::{FinishReason, Meta, TextUsage, ToolCall, Usage};
use crate::streaming::StepItem;
use crate::Error;

use auth::{AuthConfig, SignatureRequest};
use settings::BedrockSettings;

/// The name of the synthetic tool that carries structured output.
pub(crate) const STRUCTURED_OUTPUT_TOOL: &str = "structured_output";

/// Models that reject a forced tool choice; a substring match on the model ID, so application
/// inference profile ARNs are not detected.
const MODELS_REJECTING_FORCED_TOOL_CHOICE: &[&str] = &["claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-1", "claude-mythos-5-1"];

/// Talks to the Bedrock runtime API.
#[derive(Debug, Clone, Default)]
pub struct BedrockGateway;

impl BedrockGateway {
    pub fn new() -> Self {
        Self
    }
}

/// PHP's `bedrockRegion()`.
fn region(provider: &Provider) -> String {
    BedrockSettings::from_provider(provider).region
}

fn host(provider: &Provider) -> String {
    format!("bedrock-runtime.{}.amazonaws.com", region(provider))
}

/// A signed (or bearer-authenticated) POST of a JSON body to `/model/{model}/{action}`. The
/// configured headers are added before signing, so they are covered by the signature.
async fn model_request(provider: &Provider, model: &str, action: &str, body: &Value, timeout: Option<u64>, accept: &str) -> Result<PendingRequest, Error> {
    let settings = BedrockSettings::from_provider(provider);
    let auth = auth::resolve(provider);
    let path = format!("/model/{}/{action}", auth::uri_encode(model));
    let payload = serde_json::to_vec(body).map_err(|e| Error::Runtime(e.to_string()))?;

    let configured: Vec<(String, String)> = settings
        .headers
        .iter()
        .map(|(name, value)| (name.clone(), value.as_str().map(str::to_string).unwrap_or_else(|| value.to_string())))
        .collect();
    let mut headers: Vec<(String, String)> = vec![("Accept".into(), accept.to_string())];
    if let AuthConfig::Bearer(token) = &auth {
        headers.push(("Authorization".into(), format!("Bearer {token}")));
    } else if let Some(credentials) = auth.credentials().await? {
        let host = host(provider);
        // Services other than S3 sign the path encoded a second time.
        let canonical_path = path.split('/').map(auth::uri_encode).collect::<Vec<_>>().join("/");
        let mut to_sign = vec![("content-type".to_string(), "application/json".to_string())];
        to_sign.extend(configured.iter().cloned());
        headers.extend(auth::sign(
            &SignatureRequest { method: "POST", host: &host, path: &canonical_path, query: "", region: &settings.region, service: "bedrock" },
            &payload,
            &to_sign,
            &credentials,
            SystemTime::now(),
        ));
    }
    headers.extend(configured);

    let headers: Vec<(&str, String)> = headers.iter().map(|(name, value)| (name.as_str(), value.clone())).collect();
    let client = create_client(&format!("https://{}", host(provider)), &headers, None, timeout);
    Ok(client.post(path).body(payload, "application/json"))
}

/// PHP's `BedrockException::toAiException()` for a failed request.
fn to_ai_error(provider: &str, error: client::Error) -> Error {
    let Some(response) = error.response() else {
        return match error {
            client::Error::Connection(_) if !exception::is_insufficient_credits(&error.to_string()) => {
                Error::ProviderConnection { provider: provider.to_string(), source: error }
            }
            other => exception::from_message(provider, &other.to_string()),
        };
    };

    let body: Value = response.json().unwrap_or_default();
    let code = response
        .header("x-amzn-ErrorType")
        .map(|t| t.split(':').next().unwrap_or_default().to_string())
        .or_else(|| body.get("__type").and_then(Value::as_str).map(|t| t.rsplit('#').next().unwrap_or_default().to_string()))
        .unwrap_or_default();
    let message = body.get("message").or_else(|| body.get("Message")).and_then(Value::as_str).unwrap_or_default();
    exception::from_aws(provider, &code, message)
}

async fn send(provider: &Provider, request: PendingRequest) -> Result<Response, Error> {
    request.ensure_successful().send().await.map_err(|error| to_ai_error(provider.name(), error))
}

async fn send_streamed(provider: &Provider, request: PendingRequest) -> Result<StreamedResponse, Error> {
    request.ensure_successful().stream().await.map_err(|error| to_ai_error(provider.name(), error))
}

/// `InvokeModel` with a JSON body.
async fn invoke(provider: &Provider, model: &str, body: &Value, timeout: Option<u64>) -> Result<Response, Error> {
    send(provider, model_request(provider, model, "invoke", body, timeout, "application/json").await?).await
}

/// PHP's `rejectsForcedToolChoice()`.
pub(crate) fn rejects_forced_tool_choice(model: &str) -> bool {
    MODELS_REJECTING_FORCED_TOOL_CHOICE.iter().any(|m| model.contains(m))
}

/// PHP's `extractUsage()`: cached input counts toward the input tokens.
pub(crate) fn extract_usage(data: &Value) -> TextUsage {
    let usage = data.get("usage").cloned().unwrap_or_default();
    let n = |key: &str| usage.get(key).and_then(Value::as_u64);
    let (cache_read, cache_write) = (n("cacheReadInputTokens"), n("cacheWriteInputTokens"));
    TextUsage {
        input_tokens: n("inputTokens").unwrap_or(0) + cache_read.unwrap_or(0) + cache_write.unwrap_or(0),
        output_tokens: n("outputTokens").unwrap_or(0),
        cache_read_input_tokens: cache_read,
        cache_write_input_tokens: cache_write,
        reasoning_tokens: None,
    }
}

/// PHP's `extractFinishReason()`.
pub(crate) fn finish_reason(stop_reason: &str) -> FinishReason {
    match stop_reason {
        "end_turn" | "stop_sequence" => FinishReason::Stop,
        "tool_use" => FinishReason::ToolCalls,
        "max_tokens" => FinishReason::Length,
        "content_filtered" | "guardrail_intervened" => FinishReason::ContentFilter,
        _ => FinishReason::Unknown,
    }
}

/// PHP's `extractReasoning()`.
fn extract_reasoning(content: &[Value]) -> String {
    let texts: Vec<&str> =
        content.iter().map(|block| block.pointer("/reasoningContent/reasoningText/text").and_then(Value::as_str).unwrap_or_default()).collect();
    join_reasoning(texts)
}

/// PHP's `parseTextResponse()`.
fn parse_text_response(result: &Value, provider: &Provider, model: &str, structured: bool) -> StepResponse {
    let mut output = String::new();
    let mut tool_calls = Vec::new();
    let mut replay_blocks = Vec::new();
    let mut structured_output: Option<String> = None;

    for block in result.pointer("/output/message/content").and_then(Value::as_array).into_iter().flatten() {
        replay_blocks.push(block.clone());

        if let Some(text) = block.get("text") {
            output.push_str(text.as_str().unwrap_or_default());
            continue;
        }
        let Some(tool_use) = block.get("toolUse") else { continue };
        let name = tool_use.get("name").and_then(Value::as_str).unwrap_or_default();
        let input = tool_use.get("input").and_then(Value::as_object).cloned().unwrap_or_default();

        if structured && name == STRUCTURED_OUTPUT_TOOL {
            structured_output = Some(Value::Object(input).to_string());
            continue;
        }

        tool_calls.push(ToolCall::new(tool_use.get("toolUseId").and_then(Value::as_str).unwrap_or_default(), name, input));
    }

    if structured && tool_calls.is_empty() && rejects_forced_tool_choice(model) {
        structured_output = Some(output.clone());
    }

    let mut finish = finish_reason(result.get("stopReason").and_then(Value::as_str).unwrap_or_default());
    if tool_calls.is_empty() && structured && finish == FinishReason::ToolCalls {
        finish = FinishReason::Stop;
    }

    let text = structured_output.unwrap_or(output);
    StepResponse {
        structured: structured.then(|| decode_structured_output(Some(&text))),
        reasoning: extract_reasoning(&replay_blocks),
        replay_blocks,
        ..StepResponse::new(text, tool_calls, finish, extract_usage(result), Meta::new(provider.name(), model))
    }
}

#[async_trait::async_trait]
impl TextGateway for BedrockGateway {
    async fn generate_text_step(&self, request: StepRequest) -> Result<StepResponse, Error> {
        let body = request::build_step_body(&request).await?;
        let http = model_request(&request.provider, &request.model, "converse", &body, request.timeout, "application/json").await?;
        let response = send(&request.provider, http).await?;
        let data: Value = response.json().unwrap_or_default();

        let structured = request.schema.as_ref().is_some_and(|s| !s.is_empty());
        let mut step = parse_text_response(&data, &request.provider, &request.model, structured);
        step.raw = Some(RawResponse::from(&response));
        Ok(step)
    }

    fn generate_stream_step(self: Arc<Self>, invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
        stream::stream_step(invocation_id, request)
    }
}

/// PHP's Cohere `ParsesEmbeddings::parseCohereEmbeddings()`.
fn parse_cohere_embeddings(embeddings: Option<&Value>) -> Result<Vec<Vec<f64>>, Error> {
    let vectors = |list: &Vec<Value>| -> Vec<Vec<f64>> {
        list.iter().map(|v| v.as_array().into_iter().flatten().filter_map(Value::as_f64).collect()).collect()
    };
    match embeddings {
        Some(Value::Array(list)) => Ok(vectors(list)),
        Some(Value::Object(by_type)) => match by_type.get("float") {
            Some(Value::Array(list)) => Ok(vectors(list)),
            _ => Err(Error::Ai(format!(
                "Cohere returned [{}] embeddings, but only float embeddings are supported.",
                by_type.keys().cloned().collect::<Vec<_>>().join(", ")
            ))),
        },
        _ => Ok(Vec::new()),
    }
}

#[async_trait::async_trait]
impl crate::embeddings::EmbeddingGateway for BedrockGateway {
    /// PHP's `BedrockTextGateway::generateEmbeddings()`: Titan embeds one input per call,
    /// Cohere all of them at once.
    async fn generate_embeddings(
        &self,
        provider: &Provider,
        model: &str,
        inputs: &[crate::embeddings::EmbeddingInput],
        dimensions: u32,
        timeout: u64,
        provider_options: &Map<String, Value>,
    ) -> Result<crate::embeddings::EmbeddingsResponse, Error> {
        let texts: Vec<&str> = inputs.iter().filter_map(crate::embeddings::EmbeddingInput::as_text).collect();

        if model.contains("cohere.embed-") {
            let mut body = Map::new();
            body.insert("input_type".into(), "search_document".into());
            body.extend(provider_options.clone());
            body.insert("texts".into(), json!(texts));
            let response = invoke(provider, model, &Value::Object(body), Some(timeout)).await?;
            let result: Value = response.json().unwrap_or_default();
            // Cohere's Bedrock response body carries no usage, but the input token count is
            // reported in the `x-amzn-bedrock-input-token-count` header.
            let input_tokens = response.header("x-amzn-bedrock-input-token-count").and_then(|t| t.trim().parse().ok()).unwrap_or(0);
            return Ok(crate::embeddings::EmbeddingsResponse::new(
                parse_cohere_embeddings(result.get("embeddings"))?,
                Usage { input_tokens, output_tokens: 0 },
                Meta::new(provider.name(), model),
            ));
        }

        let mut embeddings = Vec::new();
        let mut total_tokens = 0;
        for text in texts {
            let mut body = provider_options.clone();
            body.insert("inputText".into(), text.into());
            body.insert("dimensions".into(), dimensions.into());
            let response = invoke(provider, model, &Value::Object(body), Some(timeout)).await?;
            let result: Value = response.json().unwrap_or_default();
            if let Some(embedding) = result.get("embedding").and_then(Value::as_array) {
                embeddings.push(embedding.iter().filter_map(Value::as_f64).collect());
            }
            total_tokens += result.get("inputTextTokenCount").and_then(Value::as_u64).unwrap_or(0);
        }

        Ok(crate::embeddings::EmbeddingsResponse::new(embeddings, Usage { input_tokens: total_tokens, output_tokens: 0 }, Meta::new(provider.name(), model)))
    }
}

/// PHP's `array_replace_recursive()`: `replacement` wins, nested objects merge.
fn replace_recursive(base: &mut Map<String, Value>, replacement: Map<String, Value>) {
    for (key, value) in replacement {
        match (base.get_mut(&key), value) {
            (Some(Value::Object(existing)), Value::Object(nested)) => replace_recursive(existing, nested),
            (_, value) => {
                base.insert(key, value);
            }
        }
    }
}

#[async_trait::async_trait]
impl crate::image::ImageGateway for BedrockGateway {
    /// PHP's `BedrockImageGateway::generateImage()`.
    async fn generate_image(
        &self,
        provider: &Provider,
        model: &str,
        prompt: &str,
        _attachments: &[crate::files::File],
        size: Option<&str>,
        quality: Option<&str>,
        timeout: Option<u64>,
        provider_options: &Map<String, Value>,
    ) -> Result<crate::image::ImageResponse, Error> {
        let options = provider.default_image_options(size, quality);
        let quality = options.get("quality").and_then(Value::as_str).unwrap_or("standard");

        let mut body = provider_options.clone();
        let Value::Object(prepared) = image::prepare_image_request_body(model, prompt, size, quality) else { unreachable!() };
        replace_recursive(&mut body, prepared);

        let response = invoke(provider, model, &Value::Object(body), timeout).await?;
        let result: Value = response.json().unwrap_or_default();
        let images = image::parse_image_response(model, &result);

        Ok(crate::image::ImageResponse::new(images, crate::image::ImageUsage::default(), Meta::new(provider.name(), model)))
    }
}

#[async_trait::async_trait]
impl crate::reranking::RerankingGateway for BedrockGateway {
    /// PHP's `BedrockRerankingGateway::rerank()`.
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
        let mut body = provider_options.clone();
        body.insert("query".into(), query.into());
        body.insert("documents".into(), json!(documents));
        if let Some(limit) = limit.filter(|l| *l > 0) {
            body.insert("top_n".into(), limit.into());
        }
        if model.starts_with("cohere.") {
            body.insert("api_version".into(), 2.into());
        }

        let response = invoke(provider, model, &Value::Object(body), Some(timeout)).await?;
        let data: Value = response.json().unwrap_or_default();

        Ok(crate::reranking::RerankingResponse::new(
            crate::reranking::ranked_documents(data.get("results"), documents),
            crate::reranking::RerankingUsage::default(),
            Meta::new(provider.name(), model),
        ))
    }
}

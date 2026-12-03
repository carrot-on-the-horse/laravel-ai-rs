//! The Laravel Cloud AI gateway (PHP's `Laravel\Ai\Gateway\LaravelCloud`).
//!
//! One provider routes by model: Claude models (`anthropic/…` or `claude-…`) go to the gateway's
//! Anthropic Messages endpoint, every other model to its Open Responses endpoint. PHP subclasses
//! both gateways; here each step is rewritten for its route (the derived provider settings, the
//! merged provider options, the attachments and the replayed history) and handed to the
//! Anthropic or Open Responses step with the Laravel Cloud error hooks.

use std::sync::Arc;

use laravel::http::client::Response;
use laravel::stream::{BoxStream, StreamExt, try_stream};
use serde_json::{Map, Value};

use crate::files::{FileKind, FileSource, fallback_filename};
use crate::gateway::anthropic::AnthropicGateway;
use crate::gateway::http::FailoverErrors;
use crate::gateway::open_responses::OpenResponsesGateway;
use crate::gateway::{StepRequest, StepResponse, TextGateway};
use crate::messages::Message;
use crate::providers::Provider;
use crate::streaming::{StepItem, StreamEvent};
use crate::Error;

const DEFAULT_URL: &str = "https://gateway.laravel.cloud";

/// Routes each step to the Laravel Cloud gateway's Anthropic or Open Responses endpoint.
#[derive(Debug, Clone, Default)]
pub struct LaravelCloudGateway;

impl LaravelCloudGateway {
    pub fn new() -> Self {
        Self
    }
}

/// PHP's `HandlesLaravelCloudErrors`, shared by both routes.
#[derive(Debug, Clone, Default)]
pub(crate) struct LaravelCloudErrors;

impl FailoverErrors for LaravelCloudErrors {
    fn overloaded_status_codes(&self) -> &[u16] {
        &[500, 502, 503, 504, 520, 522, 524, 529]
    }

    /// A 401, a 403, or a 429 "rate_limited" lockout without a `Retry-After` header.
    fn is_invalid_api_key(&self, response: &Response) -> bool {
        match response.status().as_u16() {
            401 | 403 => true,
            429 => {
                let body: Value = response.json().unwrap_or_default();
                body.pointer("/error/code").and_then(Value::as_str) == Some("rate_limited")
                    && response.header("Retry-After").is_none_or(|value| value.trim().is_empty())
            }
            _ => false,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Route {
    Anthropic,
    OpenResponses,
}

impl Route {
    fn for_model(model: &str) -> Self {
        if model.starts_with("anthropic/") || model.starts_with("claude-") { Route::Anthropic } else { Route::OpenResponses }
    }

    /// The lab whose provider options apply beneath the `laravel-cloud` ones.
    fn lab(self) -> &'static str {
        match self {
            Route::Anthropic => "anthropic",
            Route::OpenResponses => "open-responses",
        }
    }
}

#[async_trait::async_trait]
impl TextGateway for LaravelCloudGateway {
    async fn generate_text_step(&self, request: StepRequest) -> Result<StepResponse, Error> {
        let requested = request.model.clone();
        match Route::for_model(&requested) {
            Route::Anthropic => {
                let mut response = AnthropicGateway::generate_step_with(&LaravelCloudErrors, prepare(Route::Anthropic, request).await?).await?;
                // The gateway answers with the upstream model ID, such as a Bedrock ARN, rather than the catalog ID that was requested.
                response.meta.model = Some(requested);
                Ok(response)
            }
            Route::OpenResponses => OpenResponsesGateway::generate_step_with(&LaravelCloudErrors, prepare(Route::OpenResponses, request).await?).await,
        }
    }

    fn generate_stream_step(self: Arc<Self>, invocation_id: String, request: StepRequest) -> BoxStream<'static, Result<StepItem, Error>> {
        try_stream! {
            let requested = request.model.clone();
            let route = Route::for_model(&requested);
            let request = prepare(route, request).await?;
            let hooks = Arc::new(LaravelCloudErrors);
            let mut inner = match route {
                Route::Anthropic => AnthropicGateway::stream_step_with(hooks, invocation_id, request),
                Route::OpenResponses => OpenResponsesGateway::stream_step_with(hooks, invocation_id, request),
            };
            while let Some(item) = inner.next().await {
                let item = item?;
                yield if route == Route::Anthropic { with_requested_model(item, &requested) } else { item };
            }
        }
        .boxed()
    }
}

/// Report the requested catalog model on a streamed Claude step.
fn with_requested_model(item: StepItem, model: &str) -> StepItem {
    match item {
        StepItem::Event(StreamEvent::StreamStart(mut start)) => {
            start.model = model.to_string();
            StepItem::Event(StreamEvent::StreamStart(start))
        }
        StepItem::Finished(Some(mut step)) => {
            step.meta.model = Some(model.to_string());
            StepItem::Finished(Some(step))
        }
        StepItem::Unstreamed(mut step) => {
            step.meta.model = Some(model.to_string());
            StepItem::Unstreamed(step)
        }
        other => other,
    }
}

/// Rewrite the step for its route: the derived provider, the merged options, the attachments
/// and the replayed history.
async fn prepare(route: Route, mut request: StepRequest) -> Result<StepRequest, Error> {
    reject_provider_files(&request.messages)?;

    request.provider = Arc::new(route_provider(route, &request.provider));
    request.options = request.options.map(|options| {
        let mut merged = options.provider_options(route.lab()).unwrap_or_default();
        merged.extend(options.provider_options("laravel-cloud").unwrap_or_default());
        options.with_provider_options(Some(merged))
    });

    for message in &mut request.messages {
        let Message::Assistant(assistant) = message else { continue };
        let replayable = match route {
            Route::Anthropic => !has_open_responses_items(&assistant.replay_blocks),
            Route::OpenResponses => assistant.replay_blocks.is_empty() || has_only_open_responses_items(&assistant.replay_blocks),
        };
        if !replayable {
            assistant.replay_blocks.clear();
            assistant.replay_blocks_provider = None;
        }
    }

    match route {
        Route::Anthropic => {
            if let Some(model) = request.model.strip_prefix("anthropic/") {
                request.model = model.to_string();
            }
        }
        Route::OpenResponses => inline_remote_documents(&mut request.messages).await?,
    }

    Ok(request)
}

/// The gateway cannot read files stored with another provider.
fn reject_provider_files(messages: &[Message]) -> Result<(), Error> {
    let provider_file = messages.iter().any(|message| match message {
        Message::User(user) => user.attachments.iter().any(|file| matches!(file.source, FileSource::Provider(_))),
        _ => false,
    });
    if provider_file {
        return Err(Error::invalid("The Laravel Cloud AI gateway does not support provider file IDs. Attach the file contents instead."));
    }
    Ok(())
}

/// The gateway only accepts inline file data for non-Claude models, so remote documents are
/// fetched and sent as base64 file data.
async fn inline_remote_documents(messages: &mut [Message]) -> Result<(), Error> {
    for message in messages {
        let Message::User(user) = message else { continue };
        for file in &mut user.attachments {
            if file.kind != FileKind::Document || !matches!(file.source, FileSource::Remote(_)) {
                continue;
            }
            let mime = file.resolve_mime_type().await.unwrap_or_else(|| "application/octet-stream".into());
            let name = file.name().filter(|name| !name.is_empty()).unwrap_or_else(|| fallback_filename(Some(&mime)));
            let data = file.base64().await?;
            let mut inlined = file.clone().named(name).with_mime_type(mime);
            inlined.source = FileSource::Base64(data);
            *file = inlined;
        }
    }
    Ok(())
}

/// The provider settings each route's gateway expects.
fn route_provider(route: Route, provider: &Provider) -> Provider {
    let mut config = provider.config().clone();
    let gateway = gateway_url(&config);
    match route {
        Route::Anthropic => {
            // Bearer auth replaces Anthropic's x-api-key header, and no beta header is sent unless configured.
            let key = config.remove("key").and_then(|key| key.as_str().map(str::to_string)).filter(|key| !key.trim().is_empty());
            let mut headers = Map::new();
            if let Some(key) = key {
                headers.insert("Authorization".into(), format!("Bearer {key}").into());
            }
            headers.extend(config.get("headers").and_then(Value::as_object).cloned().unwrap_or_default());
            config.insert("headers".into(), Value::Object(headers));
            if config.get("anthropic_beta").is_none_or(Value::is_null) {
                config.insert("anthropic_beta".into(), "".into());
            }
            config.insert("url".into(), format!("{gateway}/v1/anthropic/v1").into());
        }
        Route::OpenResponses => {
            // The gateway does not store responses, so every request carries the full history.
            config.insert("store".into(), false.into());
            config.insert("url".into(), format!("{gateway}/v1/openai/v1").into());
        }
    }
    Provider::new(config, provider.gateway())
}

/// PHP's `ResolvesLaravelCloudUrl::gatewayUrl()`: the gateway root, without any API path the
/// configured URL may include.
fn gateway_url(config: &Map<String, Value>) -> String {
    let url = config.get("url").and_then(Value::as_str).unwrap_or_default().trim().trim_end_matches('/');
    if url.is_empty() {
        return DEFAULT_URL.to_string();
    }
    for suffix in ["/v1/anthropic/v1", "/v1/anthropic", "/v1/openai/v1", "/v1/openai"] {
        if let Some(root) = url.strip_suffix(suffix) {
            return root.to_string();
        }
    }
    url.to_string()
}

/// PHP's `LaravelCloudGateway::hasOpenResponsesItems()`.
fn has_open_responses_items(blocks: &[Value]) -> bool {
    blocks.iter().any(is_open_responses_item)
}

/// PHP's `LaravelCloudGateway::hasOnlyOpenResponsesItems()`.
fn has_only_open_responses_items(blocks: &[Value]) -> bool {
    blocks.iter().all(is_open_responses_item)
}

/// A Responses output item rather than an Anthropic content block.
fn is_open_responses_item(block: &Value) -> bool {
    let Some(block) = block.as_object() else { return false };
    let kind = block.get("type").and_then(Value::as_str).unwrap_or_default();
    block.contains_key("role")
        || matches!(kind, "message" | "reasoning" | "function_call" | "function_call_output")
        || kind.ends_with("_call")
        || kind.contains(':')
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn classifies_replay_blocks_by_route() {
        assert!(is_open_responses_item(&json!({"type": "reasoning", "id": "rs_1"})));
        assert!(is_open_responses_item(&json!({"type": "web_search_call"})));
        assert!(is_open_responses_item(&json!({"role": "assistant", "content": []})));
        assert!(!is_open_responses_item(&json!({"type": "thinking", "thinking": "Hmm"})));
        assert!(!is_open_responses_item(&json!({"type": "tool_use", "id": "toolu_1"})));
    }
}

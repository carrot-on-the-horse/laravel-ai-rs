//! Builds the gateway for each provider driver. Drivers are added as their tests are ported.

use std::sync::Arc;

use serde_json::{Map, Value};

use crate::gateway::TextGateway;

pub(crate) fn text_gateway(driver: &str, _settings: &Map<String, Value>) -> Option<Arc<dyn TextGateway>> {
    match driver {
        "openai" => Some(Arc::new(crate::gateway::openai::OpenAiGateway::new())),
        "anthropic" => Some(Arc::new(crate::gateway::anthropic::AnthropicGateway::new())),
        "gemini" => Some(Arc::new(crate::gateway::gemini::GeminiGateway::new())),
        _ => None,
    }
}

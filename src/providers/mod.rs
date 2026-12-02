//! Configured AI providers (PHP's `Laravel\Ai\Providers`).

use std::sync::Arc;

use serde_json::{Map, Value};

use crate::gateway::TextGateway;

/// A configured provider: its settings and the gateway that talks to its API.
pub struct Provider {
    config: Map<String, Value>,
    gateway: Arc<dyn TextGateway>,
}

impl std::fmt::Debug for Provider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Provider").field("name", &self.name()).field("driver", &self.driver()).finish()
    }
}

impl Provider {
    pub fn new(config: Map<String, Value>, gateway: Arc<dyn TextGateway>) -> Self {
        Self { config, gateway }
    }

    pub fn name(&self) -> &str {
        self.config.get("name").and_then(Value::as_str).unwrap_or_default()
    }

    pub fn driver(&self) -> &str {
        self.config.get("driver").and_then(Value::as_str).unwrap_or_default()
    }

    pub fn config(&self) -> &Map<String, Value> {
        &self.config
    }

    pub fn gateway(&self) -> Arc<dyn TextGateway> {
        self.gateway.clone()
    }

    pub fn with_gateway(&self, gateway: Arc<dyn TextGateway>) -> Self {
        Self { config: self.config.clone(), gateway }
    }

    pub fn key(&self) -> Option<&str> {
        self.config.get("key").and_then(Value::as_str)
    }

    fn text_model(&self, kind: &str) -> String {
        if let Some(model) = self.config.get("models").and_then(|m| m.pointer(&format!("/text/{kind}"))).and_then(Value::as_str) {
            return model.to_string();
        }
        default_text_model(self.driver(), kind).to_string()
    }

    pub fn default_text_model(&self) -> String {
        self.text_model("default")
    }

    pub fn cheapest_text_model(&self) -> String {
        self.text_model("cheapest")
    }

    pub fn smartest_text_model(&self) -> String {
        self.text_model("smartest")
    }
}

fn default_text_model(driver: &str, kind: &str) -> &'static str {
    match (driver, kind) {
        ("openai", "cheapest") => "gpt-6-luna",
        ("openai", "smartest") => "gpt-6.2-astra",
        ("openai", _) => "gpt-6.2-sol",
        ("anthropic", "cheapest") => "claude-haiku-5-5",
        ("anthropic", "smartest") => "claude-fable-5-2",
        ("anthropic", _) => "claude-sonnet-5-5",
        ("gemini", "cheapest") => "gemini-3.1-flash-lite",
        ("gemini", "smartest") => "gemini-4-carbon",
        ("gemini", _) => "gemini-4-hydrogen",
        _ => "",
    }
}

/// A gateway for drivers not ported yet; it fails when used.
pub(crate) struct UnsupportedGateway(pub String);

#[async_trait::async_trait]
impl TextGateway for UnsupportedGateway {
    async fn generate_text_step(&self, _request: crate::gateway::StepRequest) -> Result<crate::gateway::StepResponse, crate::Error> {
        Err(crate::Error::invalid(format!("The [{}] driver is not supported yet.", self.0)))
    }
}

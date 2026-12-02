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

    /// The provider with extra request headers, which win over its configured ones.
    pub fn with_headers(&self, headers: &Map<String, Value>) -> Self {
        let mut config = self.config.clone();
        if !headers.is_empty() {
            let mut merged = config.get("headers").and_then(Value::as_object).cloned().unwrap_or_default();
            merged.extend(headers.clone());
            config.insert("headers".into(), Value::Object(merged));
        }
        Self { config, gateway: self.gateway.clone() }
    }

    fn embeddings_setting(&self, key: &str) -> Option<&Value> {
        self.config.get("models").and_then(|m| m.get("embeddings")).and_then(|e| e.get(key))
    }

    pub fn default_embeddings_model(&self) -> String {
        if let Some(model) = self.embeddings_setting("default").and_then(Value::as_str) {
            return model.to_string();
        }
        match self.driver() {
            "openai" | "azure" => "text-embedding-3-small",
            "gemini" => "gemini-embedding-2",
            "cohere" => "embed-v4.0",
            _ => "",
        }
        .to_string()
    }

    pub fn default_embeddings_dimensions(&self) -> u32 {
        if let Some(dimensions) = self.embeddings_setting("dimensions").and_then(Value::as_u64) {
            return dimensions as u32;
        }
        match self.driver() {
            "gemini" => 3072,
            _ => 1536,
        }
    }

    /// PHP's `validateEmbeddingInputs()`: most providers only embed text, and Gemini embeds
    /// media only with its multimodal models.
    pub fn validate_embedding_inputs(&self, inputs: &[crate::embeddings::EmbeddingInput], model: &str) -> Result<(), crate::Error> {
        let has_media = inputs.iter().any(|input| input.as_text().is_none());
        if !has_media {
            return Ok(());
        }
        if self.driver() == "gemini" {
            let model = model.strip_prefix("models/").unwrap_or(model);
            if matches!(model, "gemini-embedding-2" | "gemini-embedding-2-preview") {
                return Ok(());
            }
            return Err(crate::Error::invalid(format!(
                "Model [{model}] does not support Gemini multimodal embeddings. Use [gemini-embedding-2] or [gemini-embedding-2-preview]."
            )));
        }
        Err(crate::Error::invalid(format!("Provider [{}] only supports text embeddings inputs.", self.driver())))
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

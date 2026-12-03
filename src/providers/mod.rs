//! Configured AI providers (PHP's `Laravel\Ai\Providers`).

use std::sync::Arc;

use serde_json::{Map, Value};

use crate::gateway::TextGateway;
use crate::Error;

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

/// PHP's `(string) $provider`: the driver name.
impl std::fmt::Display for Provider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.driver())
    }
}

/// PHP's `Provider::__serialize()`: an on-demand provider travels as its encrypted configuration,
/// so its key stays out of the payload; a configured provider travels by name.
impl serde::Serialize for Provider {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::{Error as _, SerializeMap};
        let mut map = serializer.serialize_map(Some(1))?;
        if self.is_on_demand() {
            map.serialize_entry("config", &self.encrypted_config().map_err(S::Error::custom)?)?;
        } else {
            map.serialize_entry("name", self.name())?;
        }
        map.end()
    }
}

/// PHP's `Provider::__unserialize()`: an on-demand provider is rebuilt from its configuration, a
/// configured one resolved by name.
impl<'de> serde::Deserialize<'de> for Provider {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;
        #[derive(serde::Deserialize)]
        struct Serialized {
            config: Option<String>,
            name: Option<String>,
        }
        let data = Serialized::deserialize(deserializer)?;
        let manager = crate::manager::AiManager::current();
        let provider = match (data.config, data.name) {
            (Some(config), _) => Self::rebuild(&config),
            (None, Some(name)) => manager.text_provider(&name),
            (None, None) => Err(Error::invalid("A serialized provider names neither a configuration nor a provider.")),
        }
        .map_err(D::Error::custom)?;
        Ok(provider.with_gateway(provider.gateway()))
    }
}

impl Provider {
    /// Whether the provider was built at runtime (PHP's `Ai::build()`).
    pub fn is_on_demand(&self) -> bool {
        self.config.get("ondemand").and_then(Value::as_bool).unwrap_or(false)
    }

    /// The provider's configuration, encrypted with the application's key.
    pub(crate) fn encrypted_config(&self) -> Result<String, Error> {
        laravel::crypt::encrypt(&self.config).map_err(Error::Laravel)
    }

    /// Build again the on-demand provider an [`encrypted_config`](Self::encrypted_config) describes.
    pub(crate) fn rebuild(encrypted: &str) -> Result<Arc<Provider>, Error> {
        let config: Map<String, Value> = laravel::crypt::decrypt(encrypted).map_err(Error::Laravel)?;
        crate::manager::AiManager::current().build(config)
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

    /// PHP's `providerCredentials()`.
    pub fn provider_credentials(&self) -> Map<String, Value> {
        let mut credentials = Map::new();
        credentials.insert("key".into(), self.config.get("key").cloned().unwrap_or(Value::Null));
        credentials
    }

    /// PHP's `additionalConfiguration()`: the settings other than the driver, key and name.
    pub fn additional_configuration(&self) -> Map<String, Value> {
        self.config.iter().filter(|(key, _)| !matches!(key.as_str(), "driver" | "key" | "name" | "ondemand")).map(|(k, v)| (k.clone(), v.clone())).collect()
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
        if let Some(model) = self.config.get("embedding_deployment").and_then(Value::as_str).filter(|_| self.driver() == "azure") {
            return model.to_string();
        }
        match self.driver() {
            "openai" | "azure" => "text-embedding-3-small",
            "gemini" => "gemini-embedding-2",
            "cohere" => "embed-v4.0",
            "voyageai" => "voyage-4",
            "jina" => "jina-embeddings-v4",
            "mistral" => "mistral-embed-2312",
            "ollama" => "nomic-embed-text",
            "openrouter" => "google/gemini-embedding-001",
            "bedrock" => "amazon.titan-embed-text-v2:0",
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
            "voyageai" => 1024,
            "jina" => 2048,
            "mistral" => 1024,
            "bedrock" => 1024,
            "ollama" => 0,
            "openai-compatible" => 0,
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
        if self.driver() == "voyageai" {
            return validate_voyage_ai_embedding_inputs(inputs, model);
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

    pub fn default_audio_model(&self) -> String {
        if let Some(model) = self.config.get("models").and_then(|m| m.pointer("/audio/default")).and_then(Value::as_str) {
            return model.to_string();
        }
        match self.driver() {
            "eleven" => "eleven_multilingual_v2",
            "gemini" => "gemini-3.8-flash-lite-tts",
            "mistral" => "voxtral-mini-tts-3-0",
            "openai" => "gpt-4o-mini-tts",
            "openrouter" => "google/gemini-3.8-flash-lite-tts",
            _ => "",
        }
        .to_string()
    }

    pub fn default_transcription_model(&self) -> String {
        if let Some(model) = self.config.get("models").and_then(|m| m.pointer("/transcription/default")).and_then(Value::as_str) {
            return model.to_string();
        }
        match self.driver() {
            "eleven" => "scribe_v2",
            "gemini" => "gemini-3.5-transcribe",
            "groq" => "whisper-large-v3-turbo",
            "mistral" => "voxtral-mini-transcribe-3-0",
            "openai" => "gpt-transcribe",
            "openrouter" => "openai/gpt-transcribe",
            _ => "",
        }
        .to_string()
    }

    /// Whether the driver manages uploaded files (PHP's `FileProvider`).
    /// PHP's `SupportsCodeExecution`, `SupportsFileSearch`, `SupportsToolSearch`,
    /// `SupportsWebFetch` and `SupportsWebSearch`: whether this provider runs `tool` itself.
    pub fn supports_provider_tool(&self, tool: crate::provider_tools::ProviderTool<'_>) -> bool {
        let supported: &[&str] = match self.driver() {
            "anthropic" => &["CodeExecution", "ToolSearch", "WebFetch", "WebSearch"],
            "azure" | "openai" => &["CodeExecution", "FileSearch", "ToolSearch", "WebSearch"],
            "gemini" => &["CodeExecution", "FileSearch", "WebFetch", "WebSearch"],
            "groq" => &["CodeExecution", "WebSearch"],
            "openrouter" => &["WebFetch", "WebSearch"],
            "xai" => &["CodeExecution", "FileSearch", "WebSearch"],
            _ => &[],
        };
        supported.contains(&tool.name()) || self.gateway().supports_provider_tool(tool)
    }

    pub fn supports_files(&self) -> bool {
        matches!(self.driver(), "anthropic" | "azure" | "gemini" | "openai" | "openrouter")
    }

    /// Whether the driver manages vector stores (PHP's `StoreProvider`).
    pub fn supports_stores(&self) -> bool {
        matches!(self.driver(), "azure" | "gemini" | "openai")
    }

    /// Whether the driver answers classification questions (PHP's `ClassificationProvider`).
    /// PHP's `storeGateway()`: the vector store gateway, or the fake when stores are faked.
    pub fn store_gateway(&self) -> Result<Arc<dyn crate::stores::StoreGateway>, Error> {
        crate::stores::gateway(&crate::manager::AiManager::current(), self)
    }

    pub fn supports_classification(&self) -> bool {
        matches!(self.driver(), "typesafe" | "openai" | "openai-compatible" | "openrouter" | "gemini")
    }

    pub fn supports_classification_attachments(&self) -> bool {
        self.supports_classification()
    }

    /// PHP's `defaultRerankingModel()`.
    pub fn default_reranking_model(&self) -> String {
        if let Some(model) = self.config().get("models").and_then(|m| m.pointer("/reranking/default")).and_then(Value::as_str) {
            return model.to_string();
        }
        match self.driver() {
            "bedrock" => "cohere.rerank-v3-5:0",
            "jina" => "jina-reranker-v3.5",
            "openrouter" => "cohere/rerank-4-pro",
            "voyageai" => "rerank-3",
            _ => "rerank-v4.0-pro",
        }
        .into()
    }

    pub fn default_classification_model(&self) -> Result<String, Error> {
        if let Some(model) = self.config.get("models").and_then(|m| m.pointer("/classification/default")).and_then(Value::as_str) {
            return Ok(model.to_string());
        }
        Ok(match self.driver() {
            "gemini" => "gemini-decision-1",
            "openai" => "gpt-6-luna",
            "openrouter" => "~typesafe/jev-latest",
            "typesafe" => "jev-latest",
            "openai-compatible" => {
                return Err(Error::invalid(format!(
                    "The [{}] openai-compatible provider requires a default classification model. Set [models.classification.default] in its configuration or pass a model explicitly.",
                    self.name()
                )));
            }
            _ => "",
        }
        .to_string())
    }

    pub fn default_image_model(&self) -> String {
        if let Some(model) = self.config.get("models").and_then(|m| m.pointer("/image/default")).and_then(Value::as_str) {
            return model.to_string();
        }
        if let Some(model) = self.config.get("image_deployment").and_then(Value::as_str).filter(|_| self.driver() == "azure") {
            return model.to_string();
        }
        match self.driver() {
            "openai" | "azure" => "gpt-image-2.5-flare",
            "gemini" => "gemini-3.1-flash-image",
            "xai" => "grok-imagine-image-2.0",
            "openrouter" => "google/gemini-3.1-flash-image",
            "bedrock" => "amazon.nova-canvas-v1:0",
            _ => "",
        }
        .to_string()
    }

    /// PHP's `defaultImageOptions()`: the size and quality in the provider's own terms.
    pub fn default_image_options(&self, size: Option<&str>, quality: Option<&str>) -> Map<String, Value> {
        let mut options = Map::new();
        match self.driver() {
            "gemini" => {
                let image_size = match quality {
                    Some("medium" | "2K") => "2K",
                    Some("high" | "4K") => "4K",
                    _ => "1K",
                };
                options.insert("image_size".into(), image_size.into());
                if let Some(size) = size.filter(|s| !s.is_empty()) {
                    options.insert("aspect_ratio".into(), size.into());
                }
            }
            "xai" => {
                if let Some(size) = size.filter(|s| !s.is_empty()) {
                    options.insert("aspect_ratio".into(), size.into());
                }
                let resolution = match quality {
                    Some("low" | "1K") => Some("1k"),
                    Some("medium" | "2K" | "high" | "4K") => Some("2k"),
                    _ => None,
                };
                if let Some(resolution) = resolution {
                    options.insert("resolution".into(), resolution.into());
                }
            }
            "openrouter" => {
                if let Some(size) = size.filter(|s| !s.is_empty()) {
                    options.insert("aspect_ratio".into(), size.into());
                }
                let resolution = match quality {
                    Some("low") => Some("1K"),
                    Some("medium") => Some("2K"),
                    Some("high") => Some("4K"),
                    _ => None,
                };
                if let Some(resolution) = resolution {
                    options.insert("resolution".into(), resolution.into());
                }
            }
            "bedrock" => {
                let quality = match quality {
                    Some("high" | "premium") => "premium",
                    None | Some("low" | "medium" | "standard") => "standard",
                    Some(other) => other,
                };
                let size = match size {
                    Some("2:3") => "768x1152",
                    Some("3:2") => "1152x768",
                    None | Some("1:1") => "1024x1024",
                    Some(other) => other,
                };
                options.insert("quality".into(), quality.into());
                options.insert("size".into(), size.into());
            }
            _ => {
                let size = size.map(|size| match size {
                    "1:1" => "1024x1024",
                    "2:3" => "1024x1536",
                    "3:2" => "1536x1024",
                    other => other,
                });
                if let Some(size) = size.filter(|s| !s.is_empty()) {
                    options.insert("size".into(), size.into());
                }
                if let Some(quality) = quality.filter(|q| !q.is_empty()) {
                    options.insert("quality".into(), quality.into());
                }
            }
        }
        options
    }

    pub fn key(&self) -> Option<&str> {
        self.config.get("key").and_then(Value::as_str)
    }

    fn text_model(&self, kind: &str) -> String {
        if let Some(deployment) = self.config.get("deployment").and_then(Value::as_str).filter(|_| self.driver() == "azure") {
            return deployment.to_string();
        }
        if let Some(model) = self.config.get("models").and_then(|m| m.pointer(&format!("/text/{kind}"))).and_then(Value::as_str) {
            return model.to_string();
        }
        // Open Responses servers have no known models: the cheapest and smartest fall back to the
        // configured default, which is required (the gateway rejects an empty model).
        if self.driver() == "open-responses" && kind != "default" {
            return self.text_model("default");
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
        ("mistral", "cheapest") => "mistral-small-2603",
        ("mistral", _) => "mistral-large-4-0",
        ("ollama", "cheapest") => "qwen3.5:0.8b",
        ("ollama", "smartest") => "gemma4:cloud",
        ("ollama", _) => "qwen3.5:4b",
        ("cohere", "cheapest") => "command-r7b-12-2024",
        ("cohere", "smartest") => "command-a-plus-05-2026",
        ("cohere", _) => "command-a-03-2025",
        ("deepseek", "smartest") => "deepseek-v4-pro",
        ("deepseek", _) => "deepseek-flash",
        ("groq", "cheapest") => "openai/gpt-oss-20b",
        ("groq", _) => "openai/gpt-oss-120b",
        ("xai", "cheapest") => "grok-4.20-non-reasoning",
        ("xai", _) => "grok-4.7",
        ("azure", "cheapest") => "gpt-6-luna",
        ("azure", "smartest") => "gpt-6.2-astra",
        ("azure", _) => "gpt-6.2-sol",
        ("openrouter", "cheapest") => "anthropic/claude-haiku-5.5",
        ("openrouter", "smartest") => "anthropic/claude-fable-5.2",
        ("openrouter", _) => "anthropic/claude-sonnet-5.5",
        ("bedrock", "cheapest") => "global.anthropic.claude-haiku-5-5",
        ("bedrock", "smartest") => "global.anthropic.claude-opus-5-5",
        ("bedrock", _) => "global.anthropic.claude-sonnet-5-5",
        ("laravel-cloud", "cheapest") => "anthropic/claude-haiku-4-5",
        ("laravel-cloud", "smartest") => "anthropic/claude-opus-5-5",
        ("laravel-cloud", _) => "anthropic/claude-sonnet-5",
        _ => "",
    }
}

/// PHP's `VoyageAiProvider::validateEmbeddingInputs()`: images on its multimodal models, and
/// videos on the latest one.
fn validate_voyage_ai_embedding_inputs(inputs: &[crate::embeddings::EmbeddingInput], model: &str) -> Result<(), Error> {
    use crate::files::{FileKind, FileSource};
    for input in inputs {
        let crate::embeddings::EmbeddingInput::File(file) = input else { continue };
        match file.kind {
            FileKind::Image if !matches!(file.source, FileSource::Provider(_)) => {
                if !crate::gateway::voyageai::MULTIMODAL_MODELS.contains(&model) {
                    return Err(Error::invalid(format!(
                        "Model [{model}] does not support Voyage AI image embeddings. Use [voyage-multimodal-3.5] or [voyage-multimodal-3]."
                    )));
                }
            }
            FileKind::Video => {
                if model != "voyage-multimodal-3.5" {
                    return Err(Error::invalid(format!("Model [{model}] does not support Voyage AI video embeddings. Use [voyage-multimodal-3.5].")));
                }
            }
            _ => return Err(Error::invalid("Provider [voyageai] only supports text, image, and video embeddings inputs.")),
        }
    }
    Ok(())
}

/// A gateway for drivers not ported yet; it fails when used.
pub(crate) struct UnsupportedGateway(pub String);

#[async_trait::async_trait]
impl TextGateway for UnsupportedGateway {
    async fn generate_text_step(&self, _request: crate::gateway::StepRequest) -> Result<crate::gateway::StepResponse, crate::Error> {
        Err(crate::Error::invalid(format!("The [{}] driver is not supported yet.", self.0)))
    }
}

//! The `ai` configuration section: PHP's `config/ai.php`, read from the same environment variables.

use indexmap::IndexMap;
use laravel::config::Env;
use serde_json::{Map, Value, json};

#[derive(Debug, Clone, PartialEq)]
pub struct AiConfig {
    pub default: String,
    pub default_for_images: String,
    pub default_for_audio: String,
    pub default_for_transcription: String,
    pub default_for_embeddings: String,
    pub default_for_reranking: String,
    pub default_for_classification: String,
    /// Each provider's settings, keyed by name, as in `ai.providers`.
    pub providers: IndexMap<String, Map<String, Value>>,
    /// `ai.remote_files`: how remote file attachments are fetched.
    pub remote_files: RemoteFiles,
    /// `ai.caching`.
    pub caching: Caching,
    /// `ai.conversations`: where remembered conversations are stored.
    pub conversations: Conversations,
}

/// `ai.conversations`.
#[derive(Debug, Clone, PartialEq)]
pub struct Conversations {
    /// The database connection, or the default connection when `None`.
    pub connection: Option<String>,
    /// Whether a new conversation's title is written by a model, or cut from the first prompt.
    pub generate_title: bool,
    /// The table holding one row per conversation.
    pub conversations_table: String,
    /// The table holding each conversation's messages.
    pub messages_table: String,
}

impl Default for Conversations {
    fn default() -> Self {
        Self {
            connection: None,
            generate_title: true,
            conversations_table: "agent_conversations".into(),
            messages_table: "agent_conversation_messages".into(),
        }
    }
}

/// `ai.caching`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Caching {
    pub embeddings: EmbeddingsCaching,
}

/// `ai.caching.embeddings`.
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingsCaching {
    /// Whether embeddings are cached unless a request says otherwise.
    pub cache: bool,
    /// The cache store, or the default store when `None`.
    pub store: Option<String>,
    /// How long entries live, in seconds.
    pub seconds: u64,
    /// Whether each input is cached under its own key.
    pub individually: bool,
}

impl Default for EmbeddingsCaching {
    fn default() -> Self {
        Self { cache: false, store: None, seconds: 60 * 60 * 24 * 30, individually: true }
    }
}

/// `ai.remote_files`.
#[derive(Debug, Clone, PartialEq)]
pub struct RemoteFiles {
    /// The largest remote file to fetch, in kilobytes.
    pub max_size: u64,
    /// Hosts fetched without the private address check, such as an internal object store.
    pub allowed_hosts: Vec<String>,
}

impl Default for RemoteFiles {
    fn default() -> Self {
        Self { max_size: crate::files::untrusted_url::MAX_KILOBYTES, allowed_hosts: Vec::new() }
    }
}

impl Default for AiConfig {
    fn default() -> Self {
        Self::from_lookup(|_| None)
    }
}

impl AiConfig {
    pub fn from_env(env: &Env) -> Self {
        Self::from_lookup(|key| env.get::<String>(key))
    }

    pub fn from_lookup(get: impl Fn(&str) -> Option<String>) -> Self {
        let env = |key: &str, default: Value| get(key).map(Value::String).unwrap_or(default);
        let mut providers = IndexMap::new();
        let mut add = |name: &str, settings: Value| {
            let Value::Object(mut settings) = settings else { unreachable!() };
            settings.insert("name".into(), name.into());
            providers.insert(name.to_string(), settings);
        };
        add("anthropic", json!({"driver": "anthropic", "key": env("ANTHROPIC_API_KEY", Value::Null), "url": env("ANTHROPIC_URL", "https://api.anthropic.com/v1".into())}));
        add("azure", json!({
            "driver": "azure", "key": env("AZURE_OPENAI_API_KEY", Value::Null), "url": env("AZURE_OPENAI_URL", Value::Null),
            "api_version": env("AZURE_OPENAI_API_VERSION", "2025-04-01-preview".into()),
            "deployment": env("AZURE_OPENAI_DEPLOYMENT", "gpt-6.2-sol".into()),
            "embedding_deployment": env("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small".into()),
            "image_deployment": env("AZURE_OPENAI_IMAGE_DEPLOYMENT", "gpt-image-2.5-flare".into()),
            "store": env("AZURE_OPENAI_STORE", true.into()),
        }));
        add("bedrock", json!({
            "driver": "bedrock", "region": env("AWS_BEDROCK_REGION", "us-east-1".into()), "key": env("AWS_BEARER_TOKEN_BEDROCK", Value::Null),
            "access_key_id": env("AWS_ACCESS_KEY_ID", Value::Null), "secret_access_key": env("AWS_SECRET_ACCESS_KEY", Value::Null),
            "session_token": env("AWS_SESSION_TOKEN", Value::Null), "use_default_credential_provider": env("AWS_USE_DEFAULT_CREDENTIALS", true.into()),
        }));
        add("cohere", json!({"driver": "cohere", "key": env("COHERE_API_KEY", Value::Null)}));
        add("deepseek", json!({"driver": "deepseek", "key": env("DEEPSEEK_API_KEY", Value::Null)}));
        add("eleven", json!({"driver": "eleven", "key": env("ELEVENLABS_API_KEY", Value::Null)}));
        add("gemini", json!({"driver": "gemini", "key": env("GEMINI_API_KEY", Value::Null), "url": env("GEMINI_URL", "https://generativelanguage.googleapis.com/v1beta/".into())}));
        add("groq", json!({"driver": "groq", "key": env("GROQ_API_KEY", Value::Null)}));
        add("jina", json!({"driver": "jina", "key": env("JINA_API_KEY", Value::Null)}));
        add("laravel-cloud", json!({"driver": "laravel-cloud", "key": env("LARAVEL_CLOUD_MODEL_GATEWAY_API_KEY", Value::Null), "url": env("LARAVEL_CLOUD_MODEL_GATEWAY_URL", "https://gateway.laravel.cloud".into())}));
        add("mistral", json!({"driver": "mistral", "key": env("MISTRAL_API_KEY", Value::Null)}));
        add("ollama", json!({"driver": "ollama", "key": env("OLLAMA_API_KEY", "".into()), "url": env("OLLAMA_URL", "http://localhost:11434".into())}));
        add("openai", json!({"driver": "openai", "key": env("OPENAI_API_KEY", Value::Null), "url": env("OPENAI_URL", "https://api.openai.com/v1".into()), "store": env("OPENAI_STORE", true.into())}));
        add("openai-compatible", json!({"driver": "openai-compatible", "url": env("OPENAI_COMPATIBLE_URL", Value::Null), "key": env("OPENAI_COMPATIBLE_API_KEY", Value::Null)}));
        add("open-responses", json!({"driver": "open-responses", "url": env("OPEN_RESPONSES_URL", Value::Null), "key": env("OPEN_RESPONSES_API_KEY", Value::Null)}));
        add("openrouter", json!({"driver": "openrouter", "key": env("OPENROUTER_API_KEY", Value::Null)}));
        add("typesafe", json!({"driver": "typesafe", "key": env("TYPESAFE_API_KEY", Value::Null)}));
        add("voyageai", json!({"driver": "voyageai", "key": env("VOYAGEAI_API_KEY", Value::Null)}));
        add("xai", json!({"driver": "xai", "key": env("XAI_API_KEY", Value::Null)}));

        Self {
            default: "openai".into(),
            default_for_images: "gemini".into(),
            default_for_audio: "openai".into(),
            default_for_transcription: "openai".into(),
            default_for_embeddings: "openai".into(),
            default_for_reranking: "cohere".into(),
            default_for_classification: "typesafe".into(),
            providers,
            remote_files: RemoteFiles::default(),
            caching: Caching::default(),
            conversations: Conversations::default(),
        }
    }

    /// A provider's settings, for tests and overrides: `config.provider_mut("openai")["key"] = ...`.
    pub fn provider_mut(&mut self, name: &str) -> &mut Map<String, Value> {
        self.providers.entry(name.to_string()).or_insert_with(|| {
            let mut settings = Map::new();
            settings.insert("name".into(), name.into());
            settings
        })
    }
}

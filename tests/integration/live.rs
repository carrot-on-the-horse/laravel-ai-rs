//! Opt-in live runs: provider settings from the environment, and the PHP datasets.
//!
//! Every test is `#[ignore]` and also returns early unless `AI_LIVE=1`, so `cargo test` never
//! reaches the network. See docs/live-tests.md for the variables.

use laravel::foundation::ApplicationBuilder;
use laravel::testing::prelude::*;
use laravel_ai_rs::config::AiConfig;
use serde_json::{Map, Value};

/// A provider the live tests can reach: its config name, the variable holding its key, and its
/// path under a Cloudflare AI Gateway (`None` when Cloudflare doesn't proxy it, so it is
/// called directly).
struct Route {
    name: &'static str,
    key: &'static str,
    cloudflare: Option<&'static str>,
}

const ROUTES: &[Route] = &[
    Route { name: "anthropic", key: "ANTHROPIC_API_KEY", cloudflare: Some("anthropic/v1") },
    Route { name: "azure", key: "AZURE_OPENAI_API_KEY", cloudflare: None },
    Route { name: "cohere", key: "COHERE_API_KEY", cloudflare: Some("cohere/v2") },
    Route { name: "deepseek", key: "DEEPSEEK_API_KEY", cloudflare: Some("deepseek") },
    Route { name: "gemini", key: "GEMINI_API_KEY", cloudflare: Some("google-ai-studio/v1beta") },
    Route { name: "groq", key: "GROQ_API_KEY", cloudflare: Some("groq") },
    Route { name: "laravel-cloud", key: "LARAVEL_CLOUD_MODEL_GATEWAY_API_KEY", cloudflare: None },
    Route { name: "mistral", key: "MISTRAL_API_KEY", cloudflare: Some("mistral/v1") },
    Route { name: "ollama", key: "OLLAMA_API_KEY", cloudflare: None },
    Route { name: "openai", key: "OPENAI_API_KEY", cloudflare: Some("openai") },
    Route { name: "open-responses", key: "OPEN_RESPONSES_API_KEY", cloudflare: None },
    Route { name: "openrouter", key: "OPENROUTER_API_KEY", cloudflare: Some("openrouter/v1") },
    Route { name: "typesafe", key: "TYPESAFE_API_KEY", cloudflare: None },
    Route { name: "voyageai", key: "VOYAGEAI_API_KEY", cloudflare: None },
    Route { name: "xai", key: "XAI_API_KEY", cloudflare: Some("grok/v1") },
];

/// Providers that need a URL of their own: they have no default endpoint.
const URL_REQUIRED: &[&str] = &["azure", "open-responses"];

fn var(name: &str) -> Option<String> {
    std::env::var(name).ok().map(|value| value.trim().to_string()).filter(|value| !value.is_empty())
}

fn upper(name: &str) -> String {
    name.replace('-', "_").to_uppercase()
}

fn gateway() -> Option<String> {
    var("AI_LIVE_GATEWAY_URL").map(|url| url.trim_end_matches('/').to_string())
}

fn route(name: &str) -> Option<&'static Route> {
    ROUTES.iter().find(|route| route.name == name)
}

/// The provider's base URL: `AI_LIVE_<NAME>_URL`, else its path under the gateway.
fn url(route: &Route) -> Option<String> {
    var(&format!("AI_LIVE_{}_URL", upper(route.name))).or_else(|| Some(format!("{}/{}", gateway()?, route.cloudflare?)))
}

fn through_gateway(url: &str) -> bool {
    gateway().is_some_and(|gateway| url.starts_with(&gateway))
}

/// Whether live tests are switched on. It also restores the system DNS resolver for this
/// application, which the shared test setup points at a fixed public address.
pub fn enabled() -> bool {
    if var("AI_LIVE").as_deref() != Some("1") {
        eprintln!("skipped: set AI_LIVE=1 to run live tests");
        return false;
    }
    laravel_ai_rs::files::untrusted_url::resolve_using(None);
    true
}

/// Whether the costlier live tests (image generation, the max-effort approval run) may run:
/// they also need `AI_LIVE_EXPENSIVE=1`.
pub fn expensive() -> bool {
    if !enabled() {
        return false;
    }
    if var("AI_LIVE_EXPENSIVE").as_deref() != Some("1") {
        eprintln!("skipped: set AI_LIVE_EXPENSIVE=1 to run this costlier live test");
        return false;
    }
    true
}

/// Whether `name` can be called: it is allowed by `AI_LIVE_PROVIDERS`, has a URL if it needs
/// one, and has a key, or goes through the gateway with `AI_LIVE_BYOK=1` (keys stored in
/// Cloudflare).
pub fn available(name: &str) -> bool {
    let Some(route) = route(name) else { return false };
    if let Some(only) = var("AI_LIVE_PROVIDERS")
        && !only.split(',').any(|allowed| allowed.trim() == name)
    {
        return false;
    }
    let url = url(route);
    if URL_REQUIRED.contains(&name) && url.is_none() {
        return false;
    }
    var(route.key).is_some() || (var("AI_LIVE_BYOK").as_deref() == Some("1") && url.as_deref().is_some_and(through_gateway))
}

/// Whether the test may run against every one of `providers`, saying why not when it can't.
pub fn requires(providers: &[&str]) -> bool {
    if !enabled() {
        return false;
    }
    if let Some(missing) = providers.iter().find(|name| !available(name)) {
        eprintln!("skipped: provider [{missing}] is not configured");
        return false;
    }
    true
}

/// One row of a PHP dataset.
#[derive(Debug, Clone, Copy)]
pub struct Case {
    pub label: &'static str,
    pub provider: &'static str,
    pub model: &'static str,
}

/// The rows of `dataset` whose providers are configured, each announced as it starts.
/// `AI_LIVE_<NAME>_MODEL` replaces a text model the dataset names.
pub fn cases(dataset: &[(&'static str, &'static str, &'static str)]) -> Vec<Case> {
    if !enabled() {
        return Vec::new();
    }
    let rows: Vec<Case> = dataset
        .iter()
        .filter(|(_, provider, _)| available(provider))
        .map(|&(label, provider, model)| Case { label, provider, model })
        .collect();
    if rows.is_empty() {
        eprintln!("skipped: none of this dataset's providers is configured");
    }
    rows
}

impl Case {
    /// The model to call: the dataset's, unless `AI_LIVE_<NAME>_MODEL` overrides it.
    pub fn model(&self) -> String {
        var(&format!("AI_LIVE_{}_MODEL", upper(self.provider))).unwrap_or_else(|| self.model.to_string())
    }

    pub fn announce(&self) {
        eprintln!("--- {} ({} / {})", self.label, self.provider, self.model());
    }
}

/// The providers of a dataset without models.
pub fn providers(dataset: &[(&'static str, &'static str)]) -> Vec<Case> {
    cases(&dataset.iter().map(|&(label, provider)| (label, provider, "")).collect::<Vec<_>>())
}

fn configure_providers(ai: &mut AiConfig) {
    for route in ROUTES {
        let settings = ai.provider_mut(route.name);
        if let Some(key) = var(route.key) {
            settings.insert("key".into(), key.into());
        }
        let Some(url) = url(route) else { continue };
        if through_gateway(&url)
            && let Some(token) = var("CF_AIG_TOKEN")
        {
            let mut headers = settings.get("headers").and_then(Value::as_object).cloned().unwrap_or_else(Map::new);
            headers.insert("cf-aig-authorization".into(), format!("Bearer {token}").into());
            settings.insert("headers".into(), headers.into());
        }
        settings.insert("url".into(), url.into());
    }
    let azure = ai.provider_mut("azure");
    for (variable, setting) in [("AZURE_OPENAI_DEPLOYMENT", "deployment"), ("AZURE_OPENAI_API_VERSION", "api_version")] {
        if let Some(value) = var(variable) {
            azure.insert(setting.into(), value.into());
        }
    }
}

pub fn configure() -> ApplicationBuilder {
    crate::common::configure().with_config(|config, _| configure_providers(config.section_mut::<AiConfig>()))
}

pub fn app() -> Application {
    configure().create()
}

/// A live application with further changes to the AI settings, made after the providers are
/// configured from the environment.
pub fn app_with(change: impl FnOnce(&mut AiConfig) + 'static) -> Application {
    configure().with_config(move |config, _| change(config.section_mut::<AiConfig>())).create()
}

/// The rows of a dataset with extra columns whose providers are configured.
pub fn rows<T: Copy>(dataset: &[T], provider: impl Fn(&T) -> &str) -> Vec<T> {
    if !enabled() {
        return Vec::new();
    }
    let rows: Vec<T> = dataset.iter().copied().filter(|row| available(provider(row))).collect();
    if rows.is_empty() {
        eprintln!("skipped: none of this dataset's providers is configured");
    }
    rows
}

/// A tool result's value as text.
pub fn text(value: &Value) -> String {
    value.as_str().map_or_else(|| value.to_string(), str::to_string)
}

/// The conversation tables too, for tests that remember conversations.
pub fn configure_with_database() -> ApplicationBuilder {
    crate::common::configure_with_database().with_config(|config, _| configure_providers(config.section_mut::<AiConfig>()))
}

pub fn app_with_database() -> Application {
    configure_with_database().create()
}

/// A fixture file's path.
pub fn fixture(name: &str) -> String {
    format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))
}

pub const AGENT_PROVIDERS: &[(&str, &str, &str)] = &[
    ("anthropic", "anthropic", "claude-haiku-4-5-20251001"),
    ("azure", "azure", "gpt-5.4-mini"),
    ("cohere", "cohere", "command-a-03-2025"),
    ("deepseek", "deepseek", "deepseek-v4-pro"),
    ("gemini", "gemini", "gemini-3.5-flash-lite"),
    ("groq", "groq", "openai/gpt-oss-20b"),
    ("laravel-cloud-messages", "laravel-cloud", "anthropic/claude-haiku-4-5"),
    ("laravel-cloud-responses", "laravel-cloud", "moonshotai/kimi-k3"),
    ("mistral", "mistral", "mistral-small-latest"),
    ("ollama", "ollama", "gpt-oss:20b"),
    ("openai", "openai", "gpt-6-luna"),
    ("open-responses", "open-responses", "moonshotai/kimi-k3"),
    ("openrouter", "openrouter", "anthropic/claude-haiku-4.5"),
    ("xai", "xai", "grok-4.20-non-reasoning"),
];

pub const AGENT_DOCUMENT_PROVIDERS: &[(&str, &str, &str)] = &[
    ("anthropic", "anthropic", "claude-haiku-4-5-20251001"),
    ("openai", "openai", "gpt-6-luna"),
    ("laravel-cloud-messages", "laravel-cloud", "claude-haiku-4-5"),
    ("laravel-cloud-responses", "laravel-cloud", "moonshotai/kimi-k3"),
    ("open-responses", "open-responses", "moonshotai/kimi-k3"),
    ("gemini", "gemini", "gemini-3.1-flash-lite"),
    ("mistral", "mistral", "mistral-small-latest"),
];

pub const AGENT_IMAGE_PROVIDERS: &[(&str, &str, &str)] = &[
    ("openai", "openai", "gpt-6-luna"),
    ("laravel-cloud-messages", "laravel-cloud", "claude-haiku-4-5"),
    ("laravel-cloud-responses", "laravel-cloud", "qwen/qwen3-vl-235b-a22b"),
    ("open-responses", "open-responses", "qwen/qwen3-vl-235b-a22b"),
    ("gemini", "gemini", "gemini-3.1-flash-lite"),
    ("xai", "xai", "grok-4.20-non-reasoning"),
    ("cohere", "cohere", "command-a-vision-07-2025"),
];

pub const TOOL_INPUT_STREAM_PROVIDERS: &[(&str, &str, &str)] = &[
    ("anthropic", "anthropic", "claude-haiku-4-5-20251001"),
    ("cohere", "cohere", "command-a-03-2025"),
    ("deepseek", "deepseek", "deepseek-v4-pro"),
    ("gemini", "gemini", "gemini-3.8-flash"),
    ("groq", "groq", "openai/gpt-oss-20b"),
    ("mistral", "mistral", "mistral-small-latest"),
    ("openai", "openai", "gpt-6-luna"),
    ("openrouter", "openrouter", "anthropic/claude-haiku-4.5"),
    ("xai", "xai", "grok-4.20-non-reasoning"),
];

pub const TOOL_SEARCH_PROVIDERS: &[(&str, &str, &str)] = &[
    ("anthropic", "anthropic", "claude-haiku-4-5-20251001"),
    ("openai", "openai", "gpt-6-sol"),
    ("azure", "azure", "gpt-5.4-mini"),
];

pub const TOOL_REPLAY_PROVIDERS: &[(&str, &str, &str, bool)] = &[
    ("openai-gpt-6-luna", "openai", "gpt-6-luna", true),
    ("openai-gpt-4-1", "openai", "gpt-4.1", false),
];

pub const CODE_EXECUTION_PROVIDERS: &[(&str, &str, &str)] = &[
    ("anthropic", "anthropic", "claude-haiku-4-5-20251001"),
    ("openai", "openai", "gpt-6-sol"),
    ("gemini", "gemini", "gemini-3.1-flash-lite"),
    ("xai", "xai", "grok-4.6"),
    ("groq", "groq", "openai/gpt-oss-120b"),
];

pub const TTS_PROVIDERS: &[(&str, &str)] = &[("openai", "openai"), ("gemini", "gemini"), ("openrouter", "openrouter")];

pub const TRANSCRIPTION_PROVIDERS: &[(&str, &str)] = &[("openai", "openai"), ("gemini", "gemini"), ("openrouter", "openrouter")];

pub const DIARIZATION_PROVIDERS: &[(&str, &str)] = &[("gemini", "gemini")];

pub const EMBEDDING_PROVIDERS: &[(&str, &str, u32)] = &[("openai", "openai", 1536), ("voyageai", "voyageai", 1024)];

pub const IMAGE_PROVIDERS: &[(&str, &str, &str)] = &[
    ("openai-gpt-image-2", "openai", "gpt-image-2"),
    ("xai", "xai", "grok-imagine-image"),
    ("gemini-2.5-flash-image", "gemini", "gemini-2.5-flash-image"),
    ("openrouter-gemini", "openrouter", "google/gemini-3.1-flash-image"),
    ("openrouter-gpt-image", "openrouter", "openai/gpt-image-1-mini"),
    ("openrouter-flux", "openrouter", "black-forest-labs/flux-3-image"),
    ("openrouter-seedream", "openrouter", "bytedance-seed/seedream-4.5"),
    ("openrouter-grok", "openrouter", "x-ai/grok-imagine-image-2.0"),
];

pub const FILE_PROVIDERS: &[(&str, &str)] =
    &[("anthropic", "anthropic"), ("openai", "openai"), ("gemini", "gemini"), ("azure", "azure"), ("openrouter", "openrouter")];

pub const STORE_PROVIDERS: &[(&str, &str)] = &[("openai", "openai"), ("gemini", "gemini"), ("azure", "azure")];

pub const FILE_SEARCH_PROVIDERS: &[(&str, &str)] = &[("openai", "openai"), ("azure", "azure"), ("gemini", "gemini")];

pub const RERANKING_PROVIDERS: &[(&str, &str)] = &[("cohere", "cohere"), ("openrouter", "openrouter"), ("voyageai", "voyageai")];

pub const CLASSIFICATION_PROVIDERS: &[(&str, &str)] =
    &[("gemini", "gemini"), ("openai", "openai"), ("openrouter", "openrouter"), ("typesafe", "typesafe")];

//! PHP's `AiManager`: resolves configured providers and holds test fakes.
//! One instance lives in each application, so fakes never leak between tests.

use std::any::TypeId;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::config::AiConfig;
use crate::audio::{AudioPrompt, FakeAudioGateway};
use crate::classification::{ClassificationPrompt, FakeClassificationGateway};
use crate::files::uploads::{FakeFileGateway, RecordedUpload};
use crate::reranking::{FakeRerankingGateway, RerankingPrompt};
use crate::stores::{FakeStoreGateway, StoreCreation, StoreFileAddition};
use crate::image::{FakeImageGateway, ImagePrompt};
use crate::transcription::{FakeTranscriptionGateway, TranscriptionPrompt};
use crate::embeddings::{EmbeddingsPrompt, FakeEmbeddingGateway};
use crate::gateway::TextGateway;
use crate::gateway::fake::FakeTextGateway;
use crate::prompt::AgentPrompt;
use crate::providers::{Provider, UnsupportedGateway};
use crate::Error;
use serde_json::{Map, Value};

/// Fakes and recorded prompts. It is registered as a configuration section, so each
/// application (and so each test) has its own, reachable from synchronous helpers.
#[derive(Default)]
pub struct AiState {
    fake_agents: Mutex<HashMap<TypeId, Arc<FakeTextGateway>>>,
    recorded_prompts: Mutex<Vec<AgentPrompt>>,
    recorded_queued_prompts: Mutex<Vec<crate::queued::QueuedAgentPrompt>>,
    embeddings_fake: Mutex<Option<Arc<FakeEmbeddingGateway>>>,
    recorded_embeddings: Mutex<Vec<EmbeddingsPrompt>>,
    images_fake: Mutex<Option<Arc<FakeImageGateway>>>,
    recorded_images: Mutex<Vec<ImagePrompt>>,
    audio_fake: Mutex<Option<Arc<FakeAudioGateway>>>,
    recorded_audio: Mutex<Vec<AudioPrompt>>,
    transcriptions_fake: Mutex<Option<Arc<FakeTranscriptionGateway>>>,
    recorded_transcriptions: Mutex<Vec<TranscriptionPrompt>>,
    classification_fake: Mutex<Option<Arc<FakeClassificationGateway>>>,
    recorded_classifications: Mutex<Vec<ClassificationPrompt>>,
    files_fake: Mutex<Option<Arc<FakeFileGateway>>>,
    recorded_uploads: Mutex<Vec<RecordedUpload>>,
    recorded_deletions: Mutex<Vec<String>>,
    stores_fake: Mutex<Option<Arc<FakeStoreGateway>>>,
    recorded_store_creations: Mutex<Vec<StoreCreation>>,
    recorded_store_deletions: Mutex<Vec<String>>,
    recorded_store_additions: Mutex<Vec<StoreFileAddition>>,
    recorded_store_removals: Mutex<Vec<(String, String)>>,
    sleep_fake: Mutex<Option<Vec<std::time::Duration>>>,
    reranking_fake: Mutex<Option<Arc<FakeRerankingGateway>>>,
    recorded_rerankings: Mutex<Vec<RerankingPrompt>>,
    conversation_store: Mutex<Option<Arc<dyn crate::conversations::ConversationStore>>>,
    title_agent: Mutex<Option<crate::conversations::TitleAgentFactory>>,
    on_demand_providers: Mutex<indexmap::IndexMap<String, Map<String, Value>>>,
    extensions: Mutex<HashMap<String, DriverFactory>>,
    /// The application's `UntrustedUrl::resolveUsing()` override: `Some(None)` is the system
    /// resolver, `None` defers to the process-wide one.
    resolver: Mutex<Option<Option<crate::files::untrusted_url::Resolver>>>,
}

/// A custom driver registered with `AiManager::extend`: builds the gateway for a provider's
/// settings.
pub type DriverFactory = Arc<dyn Fn(&Map<String, Value>) -> Arc<dyn TextGateway> + Send + Sync>;

#[derive(Clone)]
pub struct AiManager {
    config: Arc<laravel::config::Config>,
}

impl AiManager {
    /// The manager of the running application.
    #[track_caller]
    pub fn current() -> AiManager {
        AiManager { config: laravel::config() }
    }

    fn state(&self) -> &AiState {
        self.config.section::<AiState>()
    }

    pub(crate) fn conversation_store(&self) -> Option<Arc<dyn crate::conversations::ConversationStore>> {
        self.state().conversation_store.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub(crate) fn use_conversation_store(&self, store: Option<Arc<dyn crate::conversations::ConversationStore>>) {
        *self.state().conversation_store.lock().unwrap_or_else(|e| e.into_inner()) = store;
    }

    pub(crate) fn title_agent(&self) -> Option<crate::conversations::TitleAgentFactory> {
        self.state().title_agent.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub(crate) fn use_title_agent(&self, factory: Option<crate::conversations::TitleAgentFactory>) {
        *self.state().title_agent.lock().unwrap_or_else(|e| e.into_inner()) = factory;
    }

    pub(crate) fn resolver(&self) -> Option<Option<crate::files::untrusted_url::Resolver>> {
        self.state().resolver.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub(crate) fn resolve_using(&self, resolver: Option<crate::files::untrusted_url::Resolver>) {
        *self.state().resolver.lock().unwrap_or_else(|e| e.into_inner()) = Some(resolver);
    }

    pub fn config(&self) -> &AiConfig {
        self.config.section::<AiConfig>()
    }

    /// A configured or on-demand provider by name, with its driver's gateway.
    pub fn text_provider(&self, name: &str) -> Result<Arc<Provider>, Error> {
        let settings = self.instance_config(name)?;
        let driver = settings.get("driver").and_then(|d| d.as_str()).unwrap_or(name).to_string();
        let extension = self.state().extensions.lock().unwrap_or_else(|e| e.into_inner()).get(&driver).cloned();
        let gateway: Arc<dyn TextGateway> = match extension {
            Some(factory) => factory(&settings),
            None => crate::drivers::text_gateway(&driver, &settings).unwrap_or_else(|| Arc::new(UnsupportedGateway(driver.clone()))),
        };
        Ok(Arc::new(Provider::new(settings, gateway)))
    }

    /// PHP's `getInstanceConfig()`: an on-demand provider's settings, else the configured ones.
    fn instance_config(&self, name: &str) -> Result<Map<String, Value>, Error> {
        if let Some(settings) = self.state().on_demand_providers.lock().unwrap_or_else(|e| e.into_inner()).get(name) {
            return Ok(settings.clone());
        }
        if let Some(settings) = self.config().providers.get(name) {
            return Ok(settings.clone());
        }
        if name.starts_with("ondemand_") {
            return Err(Error::invalid(format!(
                "On-demand provider [{name}] was not built in this process. Build it where the work runs, such as the agent's provider() method."
            )));
        }
        Err(Error::invalid(format!("AI provider [{name}] is not defined.")))
    }

    /// PHP's `Ai::build()`: a provider built at runtime from `config`, named by its `name` or
    /// after the configuration itself. It may not take a configured or built-in provider's name.
    pub fn build(&self, config: Map<String, Value>) -> Result<Arc<Provider>, Error> {
        let name = match config.get("name").and_then(Value::as_str) {
            Some(name) => name.to_string(),
            None => {
                use md5::{Digest, Md5};
                let digest = Md5::digest(Value::Object(config.clone()).to_string().as_bytes());
                format!("ondemand_{}", digest.iter().map(|b| format!("{b:02x}")).collect::<String>())
            }
        };
        if self.config().providers.contains_key(&name) || crate::lab::Lab::try_from_str(&name).is_some() {
            return Err(Error::invalid(format!("The provider name [{name}] is already taken.")));
        }
        let mut settings = config;
        settings.insert("ondemand".into(), true.into());
        settings.insert("name".into(), name.clone().into());
        self.state().on_demand_providers.lock().unwrap_or_else(|e| e.into_inner()).insert(name.clone(), settings);
        self.text_provider(&name)
    }

    /// PHP's `flushState()`: forget the on-demand providers built during this operation.
    pub fn flush_state(&self) {
        self.state().on_demand_providers.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }

    /// PHP's `Ai::extend()`: build the gateway of providers using `driver` with `factory`.
    pub fn extend(&self, driver: impl Into<String>, factory: impl Fn(&Map<String, Value>) -> Arc<dyn TextGateway> + Send + Sync + 'static) {
        self.state().extensions.lock().unwrap_or_else(|e| e.into_inner()).insert(driver.into(), Arc::new(factory));
    }

    /// A provider that generates audio; others fail with PHP's `LogicException`.
    pub fn audio_provider(&self, name: &str) -> Result<Arc<Provider>, Error> {
        let provider = self.text_provider(name)?;
        if crate::drivers::audio_gateway(provider.driver()).is_none() {
            return Err(Error::Logic(format!("Provider [{}] does not support audio generation.", provider.driver())));
        }
        Ok(provider)
    }

    /// The provider an agent prompt runs on: faked agents get their fake gateway.
    pub fn text_provider_for(&self, agent: TypeId, name: &str) -> Result<Arc<Provider>, Error> {
        let provider = self.text_provider(name)?;
        Ok(match self.state().fake_agents.lock().unwrap().get(&agent) {
            Some(fake) => Arc::new(provider.with_gateway(fake.clone())),
            None => provider,
        })
    }

    pub fn fake_agent(&self, agent: TypeId, gateway: FakeTextGateway) -> Arc<FakeTextGateway> {
        let gateway = Arc::new(gateway);
        self.state().fake_agents.lock().unwrap().insert(agent, gateway.clone());
        gateway
    }

    pub(crate) fn fake_gateway_for(&self, agent: TypeId) -> Option<Arc<FakeTextGateway>> {
        self.state().fake_agents.lock().unwrap().get(&agent).cloned()
    }

    pub fn has_fake_gateway_for(&self, agent: TypeId) -> bool {
        self.state().fake_agents.lock().unwrap().contains_key(&agent)
    }

    pub fn record_prompt(&self, prompt: AgentPrompt) {
        self.state().recorded_prompts.lock().unwrap().push(prompt);
    }

    pub fn recorded_prompts(&self, agent: TypeId) -> Vec<AgentPrompt> {
        self.state().recorded_prompts
            .lock()
            .unwrap()
            .iter()
            .filter(|p| p.agent.agent_type_id() == agent)
            .cloned()
            .collect()
    }

    pub fn record_queued_prompt(&self, prompt: crate::queued::QueuedAgentPrompt) {
        self.state().recorded_queued_prompts.lock().unwrap().push(prompt);
    }

    pub fn recorded_queued_prompts(&self, agent: TypeId) -> Vec<crate::queued::QueuedAgentPrompt> {
        self.state().recorded_queued_prompts
            .lock()
            .unwrap()
            .iter()
            .filter(|p| p.agent.agent_type_id() == agent)
            .cloned()
            .collect()
    }

    pub fn fake_embeddings(&self, gateway: FakeEmbeddingGateway) -> Arc<FakeEmbeddingGateway> {
        let gateway = Arc::new(gateway);
        *self.state().embeddings_fake.lock().unwrap() = Some(gateway.clone());
        gateway
    }

    pub fn embeddings_fake(&self) -> Option<Arc<FakeEmbeddingGateway>> {
        self.state().embeddings_fake.lock().unwrap().clone()
    }

    pub fn record_embeddings(&self, prompt: EmbeddingsPrompt) {
        self.state().recorded_embeddings.lock().unwrap().push(prompt);
    }

    pub fn recorded_embeddings(&self) -> Vec<EmbeddingsPrompt> {
        self.state().recorded_embeddings.lock().unwrap().clone()
    }

    pub fn fake_images(&self, gateway: FakeImageGateway) -> Arc<FakeImageGateway> {
        let gateway = Arc::new(gateway);
        *self.state().images_fake.lock().unwrap() = Some(gateway.clone());
        gateway
    }

    pub fn images_fake(&self) -> Option<Arc<FakeImageGateway>> {
        self.state().images_fake.lock().unwrap().clone()
    }

    pub fn record_image(&self, prompt: ImagePrompt) {
        self.state().recorded_images.lock().unwrap().push(prompt);
    }

    pub fn recorded_images(&self) -> Vec<ImagePrompt> {
        self.state().recorded_images.lock().unwrap().clone()
    }

    pub fn fake_audio(&self, gateway: FakeAudioGateway) -> Arc<FakeAudioGateway> {
        let gateway = Arc::new(gateway);
        *self.state().audio_fake.lock().unwrap() = Some(gateway.clone());
        gateway
    }

    pub fn audio_fake(&self) -> Option<Arc<FakeAudioGateway>> {
        self.state().audio_fake.lock().unwrap().clone()
    }

    pub fn record_audio(&self, prompt: AudioPrompt) {
        self.state().recorded_audio.lock().unwrap().push(prompt);
    }

    pub fn recorded_audio(&self) -> Vec<AudioPrompt> {
        self.state().recorded_audio.lock().unwrap().clone()
    }

    pub fn fake_transcriptions(&self, gateway: FakeTranscriptionGateway) -> Arc<FakeTranscriptionGateway> {
        let gateway = Arc::new(gateway);
        *self.state().transcriptions_fake.lock().unwrap() = Some(gateway.clone());
        gateway
    }

    pub fn transcriptions_fake(&self) -> Option<Arc<FakeTranscriptionGateway>> {
        self.state().transcriptions_fake.lock().unwrap().clone()
    }

    pub fn record_transcription(&self, prompt: TranscriptionPrompt) {
        self.state().recorded_transcriptions.lock().unwrap().push(prompt);
    }

    pub fn recorded_transcriptions(&self) -> Vec<TranscriptionPrompt> {
        self.state().recorded_transcriptions.lock().unwrap().clone()
    }

    pub fn fake_classification(&self, gateway: FakeClassificationGateway) -> Arc<FakeClassificationGateway> {
        let gateway = Arc::new(gateway);
        *self.state().classification_fake.lock().unwrap() = Some(gateway.clone());
        gateway
    }

    pub fn classification_fake(&self) -> Option<Arc<FakeClassificationGateway>> {
        self.state().classification_fake.lock().unwrap().clone()
    }

    pub fn record_classification(&self, prompt: ClassificationPrompt) {
        self.state().recorded_classifications.lock().unwrap().push(prompt);
    }

    pub fn recorded_classifications(&self) -> Vec<ClassificationPrompt> {
        self.state().recorded_classifications.lock().unwrap().clone()
    }

    pub fn fake_files(&self, gateway: FakeFileGateway) -> Arc<FakeFileGateway> {
        let gateway = Arc::new(gateway);
        *self.state().files_fake.lock().unwrap() = Some(gateway.clone());
        gateway
    }

    pub fn files_fake(&self) -> Option<Arc<FakeFileGateway>> {
        self.state().files_fake.lock().unwrap().clone()
    }

    pub fn record_upload(&self, upload: RecordedUpload) {
        self.state().recorded_uploads.lock().unwrap().push(upload);
    }

    pub fn recorded_uploads(&self) -> Vec<RecordedUpload> {
        self.state().recorded_uploads.lock().unwrap().clone()
    }

    pub fn record_deletion(&self, file_id: String) {
        self.state().recorded_deletions.lock().unwrap().push(file_id);
    }

    pub fn recorded_deletions(&self) -> Vec<String> {
        self.state().recorded_deletions.lock().unwrap().clone()
    }

    pub fn fake_stores(&self, gateway: FakeStoreGateway) -> Arc<FakeStoreGateway> {
        let gateway = Arc::new(gateway);
        *self.state().stores_fake.lock().unwrap() = Some(gateway.clone());
        gateway
    }

    pub fn stores_fake(&self) -> Option<Arc<FakeStoreGateway>> {
        self.state().stores_fake.lock().unwrap().clone()
    }

    pub fn record_store_creation(&self, creation: StoreCreation) {
        self.state().recorded_store_creations.lock().unwrap().push(creation);
    }

    pub fn recorded_store_creations(&self) -> Vec<StoreCreation> {
        self.state().recorded_store_creations.lock().unwrap().clone()
    }

    pub fn record_store_deletion(&self, store_id: String) {
        self.state().recorded_store_deletions.lock().unwrap().push(store_id);
    }

    pub fn recorded_store_deletions(&self) -> Vec<String> {
        self.state().recorded_store_deletions.lock().unwrap().clone()
    }

    pub fn record_store_addition(&self, addition: StoreFileAddition) {
        self.state().recorded_store_additions.lock().unwrap().push(addition);
    }

    pub fn recorded_store_additions(&self) -> Vec<StoreFileAddition> {
        self.state().recorded_store_additions.lock().unwrap().clone()
    }

    pub fn record_store_removal(&self, store_id: String, document_id: String) {
        self.state().recorded_store_removals.lock().unwrap().push((store_id, document_id));
    }

    pub fn recorded_store_removals(&self) -> Vec<(String, String)> {
        self.state().recorded_store_removals.lock().unwrap().clone()
    }

    /// Replaces real sleeping with recording, like PHP's `Sleep::fake()`.
    pub fn fake_sleep(&self) {
        *self.state().sleep_fake.lock().unwrap() = Some(Vec::new());
    }

    /// Records the duration and returns true when sleeping is faked.
    pub(crate) fn record_sleep(&self, duration: std::time::Duration) -> bool {
        match self.state().sleep_fake.lock().unwrap().as_mut() {
            Some(sleeps) => {
                sleeps.push(duration);
                true
            }
            None => false,
        }
    }

    pub fn recorded_sleeps(&self) -> Vec<std::time::Duration> {
        self.state().sleep_fake.lock().unwrap().clone().unwrap_or_default()
    }

    pub fn fake_reranking(&self, gateway: FakeRerankingGateway) -> Arc<FakeRerankingGateway> {
        let gateway = Arc::new(gateway);
        *self.state().reranking_fake.lock().unwrap() = Some(gateway.clone());
        gateway
    }

    pub fn reranking_fake(&self) -> Option<Arc<FakeRerankingGateway>> {
        self.state().reranking_fake.lock().unwrap().clone()
    }

    pub fn record_reranking(&self, prompt: RerankingPrompt) {
        self.state().recorded_rerankings.lock().unwrap().push(prompt);
    }

    pub fn recorded_rerankings(&self) -> Vec<RerankingPrompt> {
        self.state().recorded_rerankings.lock().unwrap().clone()
    }
}

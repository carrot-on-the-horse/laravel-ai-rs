//! PHP's `AiManager`: resolves configured providers and holds test fakes.
//! One instance lives in each application, so fakes never leak between tests.

use std::any::TypeId;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::config::AiConfig;
use crate::audio::{AudioPrompt, FakeAudioGateway};
use crate::classification::{ClassificationPrompt, FakeClassificationGateway};
use crate::image::{FakeImageGateway, ImagePrompt};
use crate::transcription::{FakeTranscriptionGateway, TranscriptionPrompt};
use crate::embeddings::{EmbeddingsPrompt, FakeEmbeddingGateway};
use crate::gateway::TextGateway;
use crate::gateway::fake::FakeTextGateway;
use crate::prompt::AgentPrompt;
use crate::providers::{Provider, UnsupportedGateway};
use crate::Error;

/// Fakes and recorded prompts. It is registered as a configuration section, so each
/// application (and so each test) has its own, reachable from synchronous helpers.
#[derive(Default)]
pub struct AiState {
    fake_agents: Mutex<HashMap<TypeId, Arc<FakeTextGateway>>>,
    recorded_prompts: Mutex<Vec<AgentPrompt>>,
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
}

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

    pub fn config(&self) -> &AiConfig {
        self.config.section::<AiConfig>()
    }

    /// A configured provider by name, with its driver's gateway.
    pub fn text_provider(&self, name: &str) -> Result<Arc<Provider>, Error> {
        let Some(settings) = self.config().providers.get(name) else {
            return Err(Error::invalid(format!("AI provider [{name}] is not defined.")));
        };
        let driver = settings.get("driver").and_then(|d| d.as_str()).unwrap_or(name).to_string();
        let gateway: Arc<dyn TextGateway> = crate::drivers::text_gateway(&driver, settings)
            .unwrap_or_else(|| Arc::new(UnsupportedGateway(driver.clone())));
        Ok(Arc::new(Provider::new(settings.clone(), gateway)))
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
}

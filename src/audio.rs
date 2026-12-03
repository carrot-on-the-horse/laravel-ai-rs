//! PHP's `Laravel\Ai\Audio`: text to speech, with fakes.
//!
//! ```ignore
//! let response = Audio::of("Hello there").male().instructions("Speak slowly").generate().await?;
//! let path = response.store("speech", Some("public")).await?;
//! ```
//!
//! Not ported: `storePublicly()`, because Laravel for Rust disks have no per-file visibility.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::agent::ProviderSelection;
use crate::manager::AiManager;
use crate::provider_options::ForProvider;
use crate::providers::Provider;
use crate::responses::RawResponse;
use crate::responses::data::{Meta, Usage};
use crate::Error;
use crate::queued_generation::{QueuedGenerationResponse, generation_job};

/// The voice used when none is chosen.
pub const DEFAULT_FEMALE: &str = "default-female";
/// The voice `male()` chooses.
pub const DEFAULT_MALE: &str = "default-male";

/// PHP's `AudioResponse`: base64 audio and its mime type.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct AudioResponse {
    pub audio: String,
    pub usage: Usage,
    pub meta: Meta,
    pub mime: Option<String>,
    #[serde(skip)]
    pub raw: Option<RawResponse>,
}

impl AudioResponse {
    pub fn new(audio: impl Into<String>, usage: Usage, meta: Meta, mime: Option<&str>) -> Self {
        Self { audio: audio.into(), usage, meta, mime: mime.map(str::to_string), raw: None }
    }

    pub fn with_raw_response(mut self, raw: impl Into<RawResponse>) -> Self {
        self.raw = Some(raw.into());
        self
    }

    pub fn mime_type(&self) -> Option<&str> {
        self.mime.as_deref()
    }

    /// The decoded audio bytes.
    pub fn content(&self) -> Vec<u8> {
        STANDARD.decode(&self.audio).unwrap_or_default()
    }

    fn random_storage_name(&self) -> String {
        crate::support::random_storage_name(match self.mime_type() {
            Some("audio/wav" | "audio/x-wav") => ".wav",
            Some("audio/opus") => ".opus",
            Some("audio/pcm") => ".pcm",
            Some("audio/ulaw") => ".ulaw",
            Some("audio/alaw") => ".alaw",
            _ => ".mp3",
        })
    }

    /// Store the audio under a random name in the directory, returning its path.
    pub async fn store(&self, path: &str, disk: Option<&str>) -> Result<String, Error> {
        self.store_as(path, Some(&self.random_storage_name()), disk).await
    }

    /// Store the audio as `path/name`, or at `path` when `name` is `None`, returning its path.
    pub async fn store_as(&self, path: &str, name: Option<&str>, disk: Option<&str>) -> Result<String, Error> {
        crate::support::store_as(path, name, disk, self.content()).await
    }
}

/// PHP's `AudioPrompt`: what a fake gateway and assertions see.
#[derive(Debug, Clone)]
pub struct AudioPrompt {
    pub text: String,
    pub voice: String,
    pub instructions: Option<String>,
    pub provider: Arc<Provider>,
    pub model: String,
    pub timeout: u64,
    pub provider_options: Map<String, Value>,
}

impl AudioPrompt {
    pub fn contains(&self, needle: &str) -> bool {
        self.text.contains(needle)
    }

    pub fn is_male(&self) -> bool {
        self.voice == DEFAULT_MALE
    }

    pub fn is_female(&self) -> bool {
        self.voice == DEFAULT_FEMALE
    }
}

/// PHP's `AudioGateway`.
#[async_trait::async_trait]
pub trait AudioGateway: Send + Sync {
    #[allow(clippy::too_many_arguments)]
    async fn generate_audio(
        &self,
        provider: &Provider,
        model: &str,
        text: &str,
        voice: &str,
        instructions: Option<&str>,
        timeout: u64,
        provider_options: &Map<String, Value>,
    ) -> Result<AudioResponse, Error>;
}

/// PHP's `Audio` facade.
pub struct Audio;

impl Audio {
    /// Start an audio generation. Blank text fails when it is generated.
    pub fn of(text: impl Into<String>) -> PendingAudioGeneration {
        PendingAudioGeneration::new(text.into())
    }

    #[track_caller]
    pub fn fake(responses: impl Into<FakeAudioResponses>) -> Arc<FakeAudioGateway> {
        AiManager::current().fake_audio(FakeAudioGateway::new(responses.into()))
    }

    #[track_caller]
    pub fn is_faked() -> bool {
        AiManager::current().audio_fake().is_some()
    }

    #[track_caller]
    pub fn recorded() -> Vec<AudioPrompt> {
        AiManager::current().recorded_audio()
    }

    #[track_caller]
    pub fn assert_generated(callback: impl Fn(&AudioPrompt) -> bool) {
        assert!(Self::recorded().iter().any(callback), "An expected audio generation was not recorded.");
    }

    #[track_caller]
    pub fn assert_not_generated(callback: impl Fn(&AudioPrompt) -> bool) {
        assert!(!Self::recorded().iter().any(callback), "An unexpected audio generation was recorded.");
    }

    #[track_caller]
    pub fn assert_nothing_generated() {
        assert!(Self::recorded().is_empty(), "Unexpected audio generations were recorded.");
    }

    /// The prompts a faked `queue()` recorded.
    #[track_caller]
    pub fn queued() -> Vec<QueuedAudioPrompt> {
        AiManager::current().audio_fake().map(|fake| fake.queued()).unwrap_or_default()
    }

    #[track_caller]
    pub fn assert_queued(callback: impl Fn(&QueuedAudioPrompt) -> bool) {
        assert!(Self::queued().iter().any(callback), "An expected queued audio generation was not recorded.");
    }

    #[track_caller]
    pub fn assert_not_queued(callback: impl Fn(&QueuedAudioPrompt) -> bool) {
        assert!(!Self::queued().iter().any(callback), "An unexpected queued audio generation was recorded.");
    }

    #[track_caller]
    pub fn assert_nothing_queued() {
        assert!(Self::queued().is_empty(), "Unexpected queued audio generations were recorded.");
    }
}

/// PHP's `PendingAudioGeneration`: configure, then `.generate().await`.
#[must_use = "audio is only generated when `generate()` is awaited"]
#[derive(Clone)]
pub struct PendingAudioGeneration {
    text: String,
    voice: String,
    instructions: Option<String>,
    timeout: u64,
    provider: Option<ProviderSelection>,
    model: Option<String>,
    provider_options: ForProvider,
    headers: ForProvider,
}

impl PendingAudioGeneration {
    fn new(text: String) -> Self {
        Self {
            text,
            voice: DEFAULT_FEMALE.into(),
            instructions: None,
            timeout: 30,
            provider: None,
            model: None,
            provider_options: ForProvider::None,
            headers: ForProvider::None,
        }
    }

    /// A provider's voice name or id.
    pub fn voice(mut self, voice: impl Into<String>) -> Self {
        self.voice = voice.into();
        self
    }

    pub fn male(self) -> Self {
        self.voice(DEFAULT_MALE)
    }

    pub fn female(self) -> Self {
        self.voice(DEFAULT_FEMALE)
    }

    /// How the text should be spoken.
    pub fn instructions(mut self, instructions: impl Into<String>) -> Self {
        self.instructions = Some(instructions.into());
        self
    }

    pub fn timeout(mut self, seconds: u64) -> Self {
        self.timeout = seconds;
        self
    }

    pub fn provider(mut self, provider: impl Into<ProviderSelection>) -> Self {
        self.provider = Some(provider.into());
        self
    }

    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    pub fn with_provider_options(mut self, options: Value) -> Self {
        self.provider_options = ForProvider::Fixed(crate::provider_options::object(options));
        self
    }

    pub fn with_provider_options_using(mut self, resolve: impl Fn(&Provider) -> Option<Value> + Send + Sync + 'static) -> Self {
        self.provider_options = ForProvider::Resolved(Arc::new(resolve));
        self
    }

    pub fn with_headers(mut self, headers: Value) -> Self {
        self.headers = ForProvider::Fixed(crate::provider_options::object(headers));
        self
    }

    pub fn with_headers_using(mut self, resolve: impl Fn(&Provider) -> Option<Value> + Send + Sync + 'static) -> Self {
        self.headers = ForProvider::Resolved(Arc::new(resolve));
        self
    }

    /// PHP's `queue()`: generate the audio on the queue. Await the result to dispatch it.
    pub fn queue(self) -> QueuedGenerationResponse<GenerateAudio> {
        QueuedGenerationResponse::new(Ok(GenerateAudio::new(QueuedAudioRequest {
            text: self.text.clone(),
            voice: self.voice.clone(),
            instructions: self.instructions.clone(),
            timeout: self.timeout,
            provider: self.provider.clone(),
            model: self.model.clone(),
            provider_options: self.provider_options.queueable(),
            headers: self.headers.queueable(),
        })))
    }

    pub async fn generate(self) -> Result<AudioResponse, Error> {
        if self.text.trim().is_empty() {
            return Err(Error::invalid("Text content is required to generate audio."));
        }
        let manager = AiManager::current();
        let providers: Vec<(String, Option<String>)> = match self.provider.clone() {
            None => vec![(manager.config().default_for_audio.clone(), self.model.clone())],
            Some(ProviderSelection::One(name)) => vec![(name, self.model.clone())],
            Some(ProviderSelection::Failover(list)) => list,
        };
        let attempts = providers.len();
        let mut last_error = None;
        for (index, (name, model)) in providers.into_iter().enumerate() {
            let provider = manager.text_provider(&name)?;
            let options = self.provider_options.resolve(&provider);
            let headers = self.headers.resolve(&provider);
            let model = model.unwrap_or_else(|| provider.default_audio_model());
            let provider = Arc::new(provider.with_headers(&headers));
            let prompt = AudioPrompt {
                text: self.text.clone(),
                voice: self.voice.clone(),
                instructions: self.instructions.clone(),
                provider: provider.clone(),
                model,
                timeout: self.timeout,
                provider_options: options,
            };
            match provider_audio(&manager, prompt).await {
                Ok(response) => return Ok(response),
                Err(error) if error.is_failoverable() && index + 1 < attempts => last_error = Some(error),
                Err(error) => return Err(error),
            }
        }
        Err(last_error.unwrap_or_else(|| Error::Runtime("No AI providers were configured.".into())))
    }
}

impl std::future::IntoFuture for PendingAudioGeneration {
    type Output = Result<AudioResponse, Error>;
    type IntoFuture = std::pin::Pin<Box<dyn std::future::Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.generate())
    }
}

/// PHP's `GeneratesAudio::audio()`.
/// Reported with its operation events.
async fn provider_audio(manager: &AiManager, prompt: AudioPrompt) -> Result<AudioResponse, Error> {
    crate::events::reporting(&prompt, attempt_audio(manager, &prompt)).await
}

async fn attempt_audio(manager: &AiManager, prompt: &AudioPrompt) -> Result<AudioResponse, Error> {
    if let Some(fake) = manager.audio_fake() {
        manager.record_audio(prompt.clone());
        return fake.generate(prompt);
    }
    let provider = prompt.provider.clone();
    let gateway = crate::drivers::audio_gateway(provider.driver())
        .ok_or_else(|| Error::invalid(format!("Provider [{}] does not support audio generation.", provider.driver())))?;
    gateway
        .generate_audio(
            &provider,
            &prompt.model,
            &prompt.text,
            &prompt.voice,
            prompt.instructions.as_deref(),
            prompt.timeout,
            &prompt.provider_options,
        )
        .await
}

/// PHP's `WrapsPcmAudio::pcmToWav()`: a 16-bit PCM WAV header in front of the samples.
pub(crate) fn pcm_to_wav(pcm: &[u8], sample_rate: u32, channels: u16) -> Vec<u8> {
    let bits_per_sample: u16 = 16;
    let data_size = pcm.len() as u32;
    let byte_rate = sample_rate * u32::from(channels) * u32::from(bits_per_sample) / 8;
    let block_align = channels * bits_per_sample / 8;
    let mut wav = Vec::with_capacity(44 + pcm.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_size).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&block_align.to_le_bytes());
    wav.extend_from_slice(&bits_per_sample.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_size.to_le_bytes());
    wav.extend_from_slice(pcm);
    wav
}

type AudioResponder = dyn Fn(&AudioPrompt) -> Result<FakeAudioResponse, Error> + Send + Sync;

/// One fake response: base64 audio, a whole response, or a closure given the prompt.
#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
pub enum FakeAudioResponse {
    Audio(String),
    Response(AudioResponse),
    Using(Arc<AudioResponder>),
}

impl FakeAudioResponse {
    pub fn using<R: Into<FakeAudioResponse>>(respond: impl Fn(&AudioPrompt) -> R + Send + Sync + 'static) -> Self {
        FakeAudioResponse::Using(Arc::new(move |prompt| Ok(respond(prompt).into())))
    }

    /// A closure that may fail, like a PHP fake closure that throws.
    pub fn try_using<R: Into<FakeAudioResponse>>(respond: impl Fn(&AudioPrompt) -> Result<R, Error> + Send + Sync + 'static) -> Self {
        FakeAudioResponse::Using(Arc::new(move |prompt| respond(prompt).map(Into::into)))
    }
}

impl From<&str> for FakeAudioResponse {
    fn from(audio: &str) -> Self {
        FakeAudioResponse::Audio(audio.to_string())
    }
}

impl From<String> for FakeAudioResponse {
    fn from(audio: String) -> Self {
        FakeAudioResponse::Audio(audio)
    }
}

impl From<AudioResponse> for FakeAudioResponse {
    fn from(response: AudioResponse) -> Self {
        FakeAudioResponse::Response(response)
    }
}

/// The responses a fake gives, in order, or one closure for every generation.
#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
pub enum FakeAudioResponses {
    List(Vec<FakeAudioResponse>),
    Each(FakeAudioResponse),
}

impl From<()> for FakeAudioResponses {
    fn from(_: ()) -> Self {
        FakeAudioResponses::List(Vec::new())
    }
}

impl<R: Into<FakeAudioResponse>> From<Vec<R>> for FakeAudioResponses {
    fn from(responses: Vec<R>) -> Self {
        FakeAudioResponses::List(responses.into_iter().map(Into::into).collect())
    }
}

impl From<FakeAudioResponse> for FakeAudioResponses {
    fn from(response: FakeAudioResponse) -> Self {
        FakeAudioResponses::Each(response)
    }
}

/// PHP's `FakeAudioGateway`.
pub struct FakeAudioGateway {
    queued: std::sync::Mutex<Vec<QueuedAudioPrompt>>,
    responses: FakeAudioResponses,
    index: AtomicUsize,
    prevent_stray: AtomicBool,
}

impl FakeAudioGateway {
    /// The prompts `queue()` recorded while this fake was active.
    pub fn queued(&self) -> Vec<QueuedAudioPrompt> {
        self.queued.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub(crate) fn record_queued(&self, prompt: QueuedAudioPrompt) {
        self.queued.lock().unwrap_or_else(|e| e.into_inner()).push(prompt);
    }

    pub fn new(responses: FakeAudioResponses) -> Self {
        Self { responses, index: AtomicUsize::new(0), prevent_stray: AtomicBool::new(false), queued: Default::default() }
    }

    pub fn prevent_stray_audio(&self) -> &Self {
        self.prevent_stray.store(true, Ordering::SeqCst);
        self
    }

    fn generate(&self, prompt: &AudioPrompt) -> Result<AudioResponse, Error> {
        let index = self.index.fetch_add(1, Ordering::SeqCst);
        let mut response = match &self.responses {
            FakeAudioResponses::List(list) => list.get(index).cloned(),
            FakeAudioResponses::Each(response) => Some(response.clone()),
        };
        if let Some(FakeAudioResponse::Using(respond)) = &response {
            response = Some(respond(prompt)?);
        }
        let audio = match response {
            Some(FakeAudioResponse::Response(response)) => return Ok(response),
            Some(FakeAudioResponse::Audio(audio)) => audio,
            Some(FakeAudioResponse::Using(_)) => return Err(Error::Runtime("A fake audio closure returned another closure.".into())),
            None if self.prevent_stray.load(Ordering::SeqCst) => {
                return Err(Error::Runtime("Attempted audio generation without a fake response.".into()));
            }
            None => STANDARD.encode("fake-audio-content"),
        };
        Ok(AudioResponse::new(audio, Usage::default(), Meta::new(prompt.provider.name(), prompt.model.clone()), None))
    }
}

/// PHP's `QueuedAudioPrompt`: what a faked `queue()` records.
#[derive(Debug, Clone)]
pub struct QueuedAudioPrompt {
    pub text: String,
    pub voice: String,
    pub instructions: Option<String>,
    pub provider: Option<ProviderSelection>,
    pub model: Option<String>,
    pub timeout: u64,
    pub provider_options: Map<String, Value>,
}

impl QueuedAudioPrompt {
    pub fn contains(&self, needle: &str) -> bool {
        self.text.contains(needle)
    }

    pub fn is_male(&self) -> bool {
        self.voice == DEFAULT_MALE
    }

    pub fn is_female(&self) -> bool {
        self.voice == DEFAULT_FEMALE
    }
}

/// What a [`GenerateAudio`] job stores.
#[doc(hidden)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueuedAudioRequest {
    text: String,
    voice: String,
    instructions: Option<String>,
    timeout: u64,
    provider: Option<ProviderSelection>,
    model: Option<String>,
    provider_options: Map<String, Value>,
    headers: Map<String, Value>,
}

impl QueuedAudioRequest {
    async fn generate(self) -> Result<AudioResponse, Error> {
        let mut pending = PendingAudioGeneration::new(self.text);
        pending.voice = self.voice;
        pending.instructions = self.instructions;
        pending.timeout = self.timeout;
        pending.provider = self.provider;
        pending.model = self.model;
        pending.provider_options = ForProvider::Fixed(self.provider_options);
        pending.headers = ForProvider::Fixed(self.headers);
        pending.generate().await
    }

    fn record_if_faked(&self) {
        if let Some(fake) = AiManager::current().audio_fake() {
            fake.record_queued(QueuedAudioPrompt {
                text: self.text.clone(),
                voice: self.voice.clone(),
                instructions: self.instructions.clone(),
                provider: self.provider.clone(),
                model: self.model.clone(),
                timeout: self.timeout,
                provider_options: self.provider_options.clone(),
            });
        }
    }
}

generation_job!(
    /// The job `queue()` dispatches: generates the audio (PHP's `GenerateAudio`).
    GenerateAudio,
    QueuedAudioRequest,
    AudioResponse,
    "laravel_ai.generate_audio"
);

//! PHP's `Laravel\Ai\Transcription`: speech to text, with fakes.
//!
//! ```ignore
//! let response = Transcription::from_path("storage/app/call.mp3").language("en").diarize().generate().await?;
//! for segment in &response.segments {
//!     println!("{}: {}", segment.speaker, segment.text);
//! }
//! ```

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use laravel::http::UploadedFile;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::agent::ProviderSelection;
use crate::files::{Audio as AudioFile, File, FileSource};
use crate::manager::AiManager;
use crate::provider_options::ForProvider;
use crate::providers::Provider;
use crate::responses::RawResponse;
use crate::responses::data::{Meta, TextUsage};
use crate::Error;
use crate::queued_generation::{QueuedGenerationResponse, generation_job};

/// PHP's `TranscriptionSegment`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TranscriptionSegment {
    pub text: String,
    pub speaker: String,
    pub start_seconds: f64,
    pub end_seconds: f64,
}

impl TranscriptionSegment {
    pub fn new(text: impl Into<String>, speaker: impl Into<String>, start_seconds: f64, end_seconds: f64) -> Self {
        Self { text: text.into(), speaker: speaker.into(), start_seconds, end_seconds }
    }
}

/// PHP's `TranscriptionUsage`: text usage plus the audio seconds billed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct TranscriptionUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_input_tokens: Option<u64>,
    pub cache_write_input_tokens: Option<u64>,
    pub reasoning_tokens: Option<u64>,
    pub audio_seconds: Option<f64>,
}

impl TranscriptionUsage {
    pub fn from_text(usage: TextUsage, audio_seconds: Option<f64>) -> Self {
        Self {
            input_tokens: usage.input_tokens,
            output_tokens: usage.output_tokens,
            cache_read_input_tokens: usage.cache_read_input_tokens,
            cache_write_input_tokens: usage.cache_write_input_tokens,
            reasoning_tokens: usage.reasoning_tokens,
            audio_seconds,
        }
    }

    pub fn total_tokens(&self) -> u64 {
        self.input_tokens + self.output_tokens
    }
}

/// PHP's `TranscriptionResponse`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TranscriptionResponse {
    pub text: String,
    pub segments: Vec<TranscriptionSegment>,
    pub usage: TranscriptionUsage,
    pub meta: Meta,
    #[serde(skip)]
    pub raw: Option<RawResponse>,
}

impl TranscriptionResponse {
    pub fn new(text: impl Into<String>, segments: Vec<TranscriptionSegment>, usage: TranscriptionUsage, meta: Meta) -> Self {
        Self { text: text.into(), segments, usage, meta, raw: None }
    }

    pub fn with_raw_response(mut self, raw: impl Into<RawResponse>) -> Self {
        self.raw = Some(raw.into());
        self
    }
}

impl std::fmt::Display for TranscriptionResponse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.text)
    }
}

/// PHP's `TranscriptionPrompt`: what a fake gateway and assertions see.
#[derive(Debug, Clone)]
pub struct TranscriptionPrompt {
    pub audio: File,
    pub language: Option<String>,
    pub diarize: bool,
    pub provider: Arc<Provider>,
    pub model: String,
    pub timeout: u64,
    pub provider_options: Map<String, Value>,
}

impl TranscriptionPrompt {
    pub fn is_diarized(&self) -> bool {
        self.diarize
    }
}

/// PHP's `TranscriptionGateway`.
#[async_trait::async_trait]
pub trait TranscriptionGateway: Send + Sync {
    #[allow(clippy::too_many_arguments)]
    async fn generate_transcription(
        &self,
        provider: &Provider,
        model: &str,
        audio: &File,
        language: Option<&str>,
        diarize: bool,
        timeout: u64,
        provider_options: &Map<String, Value>,
    ) -> Result<TranscriptionResponse, Error>;
}

/// Audio that can be transcribed: an audio [`File`], or a base64 string as PHP's `of()` takes.
pub trait IntoTranscribableAudio {
    fn into_audio(self) -> File;
}

impl IntoTranscribableAudio for File {
    fn into_audio(self) -> File {
        self
    }
}

impl IntoTranscribableAudio for &str {
    fn into_audio(self) -> File {
        AudioFile::from_base64(self, None)
    }
}

impl IntoTranscribableAudio for String {
    fn into_audio(self) -> File {
        AudioFile::from_base64(self, None)
    }
}

impl IntoTranscribableAudio for &UploadedFile {
    fn into_audio(self) -> File {
        AudioFile::from_upload(self, None)
    }
}

/// PHP's `Transcription` facade.
pub struct Transcription;

impl Transcription {
    /// Start a transcription of an audio file, or of base64 audio.
    pub fn of(audio: impl IntoTranscribableAudio) -> PendingTranscriptionGeneration {
        PendingTranscriptionGeneration::new(audio.into_audio())
    }

    pub fn from_base64(base64: impl Into<String>, mime: Option<&str>) -> PendingTranscriptionGeneration {
        Self::of(AudioFile::from_base64(base64, mime))
    }

    pub fn from_path(path: impl Into<std::path::PathBuf>) -> PendingTranscriptionGeneration {
        Self::of(AudioFile::from_path(path))
    }

    pub fn from_storage(path: impl Into<String>, disk: Option<&str>) -> PendingTranscriptionGeneration {
        Self::of(AudioFile::from_storage(path, disk))
    }

    pub fn from_upload(upload: &UploadedFile) -> PendingTranscriptionGeneration {
        Self::of(upload)
    }

    #[track_caller]
    pub fn fake(responses: impl Into<FakeTranscriptionResponses>) -> Arc<FakeTranscriptionGateway> {
        AiManager::current().fake_transcriptions(FakeTranscriptionGateway::new(responses.into()))
    }

    #[track_caller]
    pub fn is_faked() -> bool {
        AiManager::current().transcriptions_fake().is_some()
    }

    #[track_caller]
    pub fn recorded() -> Vec<TranscriptionPrompt> {
        AiManager::current().recorded_transcriptions()
    }

    #[track_caller]
    pub fn assert_generated(callback: impl Fn(&TranscriptionPrompt) -> bool) {
        assert!(Self::recorded().iter().any(callback), "An expected transcription generation was not recorded.");
    }

    #[track_caller]
    pub fn assert_not_generated(callback: impl Fn(&TranscriptionPrompt) -> bool) {
        assert!(!Self::recorded().iter().any(callback), "An unexpected transcription generation was recorded.");
    }

    #[track_caller]
    pub fn assert_nothing_generated() {
        assert!(Self::recorded().is_empty(), "Unexpected transcription generations were recorded.");
    }

    /// The prompts a faked `queue()` recorded.
    #[track_caller]
    pub fn queued() -> Vec<QueuedTranscriptionPrompt> {
        AiManager::current().transcriptions_fake().map(|fake| fake.queued()).unwrap_or_default()
    }

    #[track_caller]
    pub fn assert_queued(callback: impl Fn(&QueuedTranscriptionPrompt) -> bool) {
        assert!(Self::queued().iter().any(callback), "An expected queued transcription generation was not recorded.");
    }

    #[track_caller]
    pub fn assert_not_queued(callback: impl Fn(&QueuedTranscriptionPrompt) -> bool) {
        assert!(!Self::queued().iter().any(callback), "An unexpected queued transcription generation was recorded.");
    }

    #[track_caller]
    pub fn assert_nothing_queued() {
        assert!(Self::queued().is_empty(), "Unexpected queued transcription generations were recorded.");
    }
}

/// PHP's `PendingTranscriptionGeneration`: configure, then `.generate().await`.
#[must_use = "a transcription is only generated when `generate()` is awaited"]
#[derive(Clone)]
pub struct PendingTranscriptionGeneration {
    audio: File,
    language: Option<String>,
    diarize: bool,
    timeout: u64,
    provider: Option<ProviderSelection>,
    model: Option<String>,
    provider_options: ForProvider,
    headers: ForProvider,
}

impl PendingTranscriptionGeneration {
    fn new(audio: File) -> Self {
        Self {
            audio,
            language: None,
            diarize: false,
            timeout: 30,
            provider: None,
            model: None,
            provider_options: ForProvider::None,
            headers: ForProvider::None,
        }
    }

    pub fn language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// Ask for speaker labels and timestamps.
    pub fn diarize(self) -> Self {
        self.diarize_when(true)
    }

    pub fn diarize_when(mut self, diarize: bool) -> Self {
        self.diarize = diarize;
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

    /// PHP's `queue()`: transcribe on the queue. Await the result to dispatch it. Only local
    /// audio or audio stored on a disk may be queued.
    pub fn queue(self) -> QueuedGenerationResponse<GenerateTranscription> {
        if !matches!(self.audio.source, FileSource::Local { .. } | FileSource::Stored { .. }) {
            return QueuedGenerationResponse::new(Err(Error::Logic(
                "Only local audio or audio stored on a filesystem disk may be attachments for queued transcription generations.".into(),
            )));
        }
        QueuedGenerationResponse::new(Ok(GenerateTranscription::new(QueuedTranscriptionRequest {
            audio: self.audio.to_value(),
            language: self.language.clone(),
            diarize: self.diarize,
            timeout: self.timeout,
            provider: self.provider.clone(),
            model: self.model.clone(),
            provider_options: self.provider_options.queueable(),
            headers: self.headers.queueable(),
        })))
    }

    pub async fn generate(self) -> Result<TranscriptionResponse, Error> {
        if matches!(&self.audio.source, FileSource::Base64(data) if data.trim().is_empty()) {
            return Err(Error::invalid("Base64 audio content cannot be empty."));
        }
        let manager = AiManager::current();
        let providers: Vec<(String, Option<String>)> = match self.provider.clone() {
            None => vec![(manager.config().default_for_transcription.clone(), self.model.clone())],
            Some(ProviderSelection::One(name)) => vec![(name, self.model.clone())],
            Some(ProviderSelection::Failover(list)) => list,
        };
        let attempts = providers.len();
        let mut last_error = None;
        for (index, (name, model)) in providers.into_iter().enumerate() {
            let provider = manager.text_provider(&name)?;
            let model = model.unwrap_or_else(|| provider.default_transcription_model());
            let options = self.provider_options.resolve(&provider);
            let headers = self.headers.resolve(&provider);
            let provider = Arc::new(provider.with_headers(&headers));
            let prompt = TranscriptionPrompt {
                audio: self.audio.clone(),
                language: self.language.clone(),
                diarize: self.diarize,
                provider: provider.clone(),
                model,
                timeout: self.timeout,
                provider_options: options,
            };
            match provider_transcription(&manager, prompt).await {
                Ok(response) => return Ok(response),
                Err(error) if error.is_failoverable() && index + 1 < attempts => last_error = Some(error),
                Err(error) => return Err(error),
            }
        }
        Err(last_error.unwrap_or_else(|| Error::Runtime("No AI providers were configured.".into())))
    }
}

impl std::future::IntoFuture for PendingTranscriptionGeneration {
    type Output = Result<TranscriptionResponse, Error>;
    type IntoFuture = std::pin::Pin<Box<dyn std::future::Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.generate())
    }
}

/// PHP's `GeneratesTranscriptions::transcribe()`.
/// Reported with its operation events.
async fn provider_transcription(manager: &AiManager, prompt: TranscriptionPrompt) -> Result<TranscriptionResponse, Error> {
    crate::events::reporting(&prompt, attempt_transcription(manager, &prompt)).await
}

async fn attempt_transcription(manager: &AiManager, prompt: &TranscriptionPrompt) -> Result<TranscriptionResponse, Error> {
    if let Some(fake) = manager.transcriptions_fake() {
        manager.record_transcription(prompt.clone());
        return fake.generate(prompt);
    }
    let provider = prompt.provider.clone();
    let gateway = crate::drivers::transcription_gateway(provider.driver())
        .ok_or_else(|| Error::invalid(format!("Provider [{}] does not support transcription.", provider.driver())))?;
    gateway
        .generate_transcription(
            &provider,
            &prompt.model,
            &prompt.audio,
            prompt.language.as_deref(),
            prompt.diarize,
            prompt.timeout,
            &prompt.provider_options,
        )
        .await
}

/// PHP's `ResolvesAudioFilenames::audioFilename()`.
pub fn audio_filename(audio: &File, mime: Option<&str>) -> String {
    if let Some(name) = audio.name().filter(|n| !n.is_empty()) {
        return name;
    }
    let extension = match mime {
        Some("audio/webm") => "webm",
        Some("audio/ogg" | "audio/ogg; codecs=opus") => "ogg",
        Some("audio/wav" | "audio/x-wav") => "wav",
        Some("audio/mp4" | "audio/m4a" | "audio/x-m4a") => "m4a",
        Some("audio/flac" | "audio/x-flac") => "flac",
        Some("audio/mpga") => "mpga",
        _ => "mp3",
    };
    format!("audio.{extension}")
}

/// PHP's `timestampToSeconds()`: `12.5`, `MM:SS`, `HH:MM:SS`, with `.` or `,` fractions.
pub(crate) fn timestamp_to_seconds(timestamp: &str) -> f64 {
    let timestamp = timestamp.trim().replace(',', ".");
    let is_number = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    let is_decimal = |s: &str| match s.split_once('.') {
        Some((whole, fraction)) => is_number(whole) && is_number(fraction),
        None => is_number(s),
    };
    if is_decimal(&timestamp) {
        return timestamp.parse().unwrap_or(0.0);
    }
    let parts: Vec<&str> = timestamp.split(':').collect();
    let valid = (2..=3).contains(&parts.len())
        && parts[..parts.len() - 1].iter().all(|p| is_number(p))
        && is_decimal(parts[parts.len() - 1]);
    if !valid {
        return 0.0;
    }
    parts.iter().rev().zip([1.0, 60.0, 3600.0]).map(|(part, scale)| part.parse::<f64>().unwrap_or(0.0) * scale).sum()
}

type TranscriptionResponder = dyn Fn(&TranscriptionPrompt) -> Result<FakeTranscriptionResponse, Error> + Send + Sync;

/// One fake response: text, a whole response, or a closure given the prompt.
#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
pub enum FakeTranscriptionResponse {
    Text(String),
    Response(TranscriptionResponse),
    Using(Arc<TranscriptionResponder>),
}

impl FakeTranscriptionResponse {
    pub fn using<R: Into<FakeTranscriptionResponse>>(respond: impl Fn(&TranscriptionPrompt) -> R + Send + Sync + 'static) -> Self {
        FakeTranscriptionResponse::Using(Arc::new(move |prompt| Ok(respond(prompt).into())))
    }

    /// A closure that may fail, like a PHP fake closure that throws.
    pub fn try_using<R: Into<FakeTranscriptionResponse>>(
        respond: impl Fn(&TranscriptionPrompt) -> Result<R, Error> + Send + Sync + 'static,
    ) -> Self {
        FakeTranscriptionResponse::Using(Arc::new(move |prompt| respond(prompt).map(Into::into)))
    }
}

impl From<&str> for FakeTranscriptionResponse {
    fn from(text: &str) -> Self {
        FakeTranscriptionResponse::Text(text.to_string())
    }
}

impl From<String> for FakeTranscriptionResponse {
    fn from(text: String) -> Self {
        FakeTranscriptionResponse::Text(text)
    }
}

impl From<TranscriptionResponse> for FakeTranscriptionResponse {
    fn from(response: TranscriptionResponse) -> Self {
        FakeTranscriptionResponse::Response(response)
    }
}

/// The responses a fake gives, in order, or one closure for every generation.
#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
pub enum FakeTranscriptionResponses {
    List(Vec<FakeTranscriptionResponse>),
    Each(FakeTranscriptionResponse),
}

impl From<()> for FakeTranscriptionResponses {
    fn from(_: ()) -> Self {
        FakeTranscriptionResponses::List(Vec::new())
    }
}

impl<R: Into<FakeTranscriptionResponse>> From<Vec<R>> for FakeTranscriptionResponses {
    fn from(responses: Vec<R>) -> Self {
        FakeTranscriptionResponses::List(responses.into_iter().map(Into::into).collect())
    }
}

impl From<FakeTranscriptionResponse> for FakeTranscriptionResponses {
    fn from(response: FakeTranscriptionResponse) -> Self {
        FakeTranscriptionResponses::Each(response)
    }
}

/// PHP's `FakeTranscriptionGateway`.
pub struct FakeTranscriptionGateway {
    queued: std::sync::Mutex<Vec<QueuedTranscriptionPrompt>>,
    responses: FakeTranscriptionResponses,
    index: AtomicUsize,
    prevent_stray: AtomicBool,
}

impl FakeTranscriptionGateway {
    /// The prompts `queue()` recorded while this fake was active.
    pub fn queued(&self) -> Vec<QueuedTranscriptionPrompt> {
        self.queued.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub(crate) fn record_queued(&self, prompt: QueuedTranscriptionPrompt) {
        self.queued.lock().unwrap_or_else(|e| e.into_inner()).push(prompt);
    }

    pub fn new(responses: FakeTranscriptionResponses) -> Self {
        Self { responses, index: AtomicUsize::new(0), prevent_stray: AtomicBool::new(false), queued: Default::default() }
    }

    pub fn prevent_stray_transcriptions(&self) -> &Self {
        self.prevent_stray.store(true, Ordering::SeqCst);
        self
    }

    fn generate(&self, prompt: &TranscriptionPrompt) -> Result<TranscriptionResponse, Error> {
        let index = self.index.fetch_add(1, Ordering::SeqCst);
        let mut response = match &self.responses {
            FakeTranscriptionResponses::List(list) => list.get(index).cloned(),
            FakeTranscriptionResponses::Each(response) => Some(response.clone()),
        };
        if let Some(FakeTranscriptionResponse::Using(respond)) = &response {
            response = Some(respond(prompt)?);
        }
        let text = match response {
            Some(FakeTranscriptionResponse::Response(response)) => return Ok(response),
            Some(FakeTranscriptionResponse::Text(text)) => text,
            Some(FakeTranscriptionResponse::Using(_)) => {
                return Err(Error::Runtime("A fake transcription closure returned another closure.".into()));
            }
            None if self.prevent_stray.load(Ordering::SeqCst) => {
                return Err(Error::Runtime("Attempted transcription generation without a fake response.".into()));
            }
            None => "Fake transcription text.".to_string(),
        };
        Ok(TranscriptionResponse::new(
            text.clone(),
            vec![TranscriptionSegment::new(text, "Speaker 1", 0.0, 1.0)],
            TranscriptionUsage::default(),
            Meta::new(prompt.provider.name(), prompt.model.clone()),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::timestamp_to_seconds;

    #[test]
    fn timestamps_are_parsed_like_php() {
        assert_eq!(timestamp_to_seconds("3724.25"), 3724.25);
        assert_eq!(timestamp_to_seconds("0:02"), 2.0);
        assert_eq!(timestamp_to_seconds("00:00:01,500"), 1.5);
        assert_eq!(timestamp_to_seconds("01:02:03.750"), 3723.75);
        assert_eq!(timestamp_to_seconds("nonsense"), 0.0);
        assert_eq!(timestamp_to_seconds("1:2:3:4"), 0.0);
    }
}

/// PHP's `QueuedTranscriptionPrompt`: what a faked `queue()` records.
#[derive(Debug, Clone)]
pub struct QueuedTranscriptionPrompt {
    pub audio: File,
    pub language: Option<String>,
    pub diarize: bool,
    pub provider: Option<ProviderSelection>,
    pub model: Option<String>,
    pub timeout: u64,
    pub provider_options: Map<String, Value>,
}

impl QueuedTranscriptionPrompt {
    pub fn is_diarized(&self) -> bool {
        self.diarize
    }
}

/// What a [`GenerateTranscription`] job stores.
#[doc(hidden)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueuedTranscriptionRequest {
    audio: Value,
    language: Option<String>,
    diarize: bool,
    timeout: u64,
    provider: Option<ProviderSelection>,
    model: Option<String>,
    provider_options: Map<String, Value>,
    headers: Map<String, Value>,
}

impl QueuedTranscriptionRequest {
    fn audio(&self) -> Result<File, Error> {
        File::from_value(&self.audio)?.ok_or_else(|| Error::invalid("The queued audio could not be restored."))
    }

    async fn generate(self) -> Result<TranscriptionResponse, Error> {
        let mut pending = PendingTranscriptionGeneration::new(self.audio()?);
        pending.language = self.language;
        pending.diarize = self.diarize;
        pending.timeout = self.timeout;
        pending.provider = self.provider;
        pending.model = self.model;
        pending.provider_options = ForProvider::Fixed(self.provider_options);
        pending.headers = ForProvider::Fixed(self.headers);
        pending.generate().await
    }

    fn record_if_faked(&self) {
        if let (Some(fake), Ok(audio)) = (AiManager::current().transcriptions_fake(), self.audio()) {
            fake.record_queued(QueuedTranscriptionPrompt {
                audio,
                language: self.language.clone(),
                diarize: self.diarize,
                provider: self.provider.clone(),
                model: self.model.clone(),
                timeout: self.timeout,
                provider_options: self.provider_options.clone(),
            });
        }
    }
}

generation_job!(
    /// The job `queue()` dispatches: transcribes the audio (PHP's `GenerateTranscription`).
    GenerateTranscription,
    QueuedTranscriptionRequest,
    TranscriptionResponse,
    "laravel_ai.generate_transcription"
);

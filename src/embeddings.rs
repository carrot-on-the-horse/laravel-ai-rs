//! PHP's `Laravel\Ai\Embeddings`: embedding vectors for text and media inputs, with caching and fakes.
//!
//! ```ignore
//! let response = Embeddings::of(["Hello world"]).dimensions(768).provider("gemini").generate().await?;
//! ```

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

use crate::agent::ProviderSelection;
use crate::provider_options::ForProvider;
use crate::files::{File, FileKind, FileSource};
use crate::manager::AiManager;
use crate::providers::Provider;
use crate::responses::RawResponse;
use crate::responses::data::{Meta, Usage};
use crate::Error;
use crate::queued_generation::{QueuedGenerationResponse, generation_job};

/// One input to embed: a string, or an image, audio, document or video file.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::large_enum_variant)] // inputs are few, and a boxed file would be awkward to build
pub enum EmbeddingInput {
    Text(String),
    File(File),
}

impl EmbeddingInput {
    pub fn as_text(&self) -> Option<&str> {
        match self {
            EmbeddingInput::Text(text) => Some(text),
            EmbeddingInput::File(_) => None,
        }
    }
}

impl From<&str> for EmbeddingInput {
    fn from(text: &str) -> Self {
        EmbeddingInput::Text(text.to_string())
    }
}

impl From<String> for EmbeddingInput {
    fn from(text: String) -> Self {
        EmbeddingInput::Text(text)
    }
}

impl From<&String> for EmbeddingInput {
    fn from(text: &String) -> Self {
        EmbeddingInput::Text(text.clone())
    }
}

impl From<File> for EmbeddingInput {
    fn from(file: File) -> Self {
        EmbeddingInput::File(file)
    }
}

/// PHP's `EmbeddingsResponse`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingsResponse {
    pub embeddings: Vec<Vec<f64>>,
    pub usage: Usage,
    pub meta: Meta,
    #[serde(skip)]
    pub raw: Option<RawResponse>,
}

impl EmbeddingsResponse {
    pub fn new(embeddings: Vec<Vec<f64>>, usage: Usage, meta: Meta) -> Self {
        Self { embeddings, usage, meta, raw: None }
    }

    pub fn with_raw_response(mut self, raw: impl Into<RawResponse>) -> Self {
        self.raw = Some(raw.into());
        self
    }

    /// The first input's embedding.
    pub fn first(&self) -> &[f64] {
        &self.embeddings[0]
    }

    pub fn len(&self) -> usize {
        self.embeddings.len()
    }

    pub fn is_empty(&self) -> bool {
        self.embeddings.is_empty()
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Vec<f64>> {
        self.embeddings.iter()
    }
}

impl<'a> IntoIterator for &'a EmbeddingsResponse {
    type Item = &'a Vec<f64>;
    type IntoIter = std::slice::Iter<'a, Vec<f64>>;

    fn into_iter(self) -> Self::IntoIter {
        self.embeddings.iter()
    }
}

impl IntoIterator for EmbeddingsResponse {
    type Item = Vec<f64>;
    type IntoIter = std::vec::IntoIter<Vec<f64>>;

    fn into_iter(self) -> Self::IntoIter {
        self.embeddings.into_iter()
    }
}

/// PHP's `EmbeddingsPrompt`: what a fake gateway and assertions see.
#[derive(Debug, Clone)]
pub struct EmbeddingsPrompt {
    pub inputs: Vec<EmbeddingInput>,
    pub dimensions: u32,
    pub provider: Arc<Provider>,
    pub model: String,
    pub timeout: u64,
    pub provider_options: Map<String, Value>,
}

impl EmbeddingsPrompt {
    /// Whether any text input contains the given string.
    pub fn contains(&self, needle: &str) -> bool {
        self.inputs.iter().filter_map(EmbeddingInput::as_text).any(|text| text.contains(needle))
    }

    /// Whether any text input is exactly the given string (PHP's `in_array(..., $prompt->inputs)`).
    pub fn has_input(&self, input: &str) -> bool {
        self.inputs.iter().filter_map(EmbeddingInput::as_text).any(|text| text == input)
    }

    pub fn count(&self) -> usize {
        self.inputs.len()
    }
}

/// PHP's `EmbeddingGateway`.
#[async_trait::async_trait]
pub trait EmbeddingGateway: Send + Sync {
    async fn generate_embeddings(
        &self,
        provider: &Provider,
        model: &str,
        inputs: &[EmbeddingInput],
        dimensions: u32,
        timeout: u64,
        provider_options: &Map<String, Value>,
    ) -> Result<EmbeddingsResponse, Error>;
}

/// PHP's `Embeddings` facade.
pub struct Embeddings;

impl Embeddings {
    /// PHP's `Embeddings::for()`. Invalid inputs fail when the embeddings are generated.
    pub fn of<I: Into<EmbeddingInput>>(inputs: impl IntoIterator<Item = I>) -> PendingEmbeddingsGeneration {
        PendingEmbeddingsGeneration::new(inputs.into_iter().map(Into::into).collect())
    }

    /// Fake embeddings generation in the running application.
    #[track_caller]
    pub fn fake(responses: impl Into<FakeEmbeddingResponses>) -> Arc<FakeEmbeddingGateway> {
        AiManager::current().fake_embeddings(FakeEmbeddingGateway::new(responses.into()))
    }

    #[track_caller]
    pub fn is_faked() -> bool {
        AiManager::current().embeddings_fake().is_some()
    }

    #[track_caller]
    pub fn recorded() -> Vec<EmbeddingsPrompt> {
        AiManager::current().recorded_embeddings()
    }

    #[track_caller]
    pub fn assert_generated(callback: impl Fn(&EmbeddingsPrompt) -> bool) {
        assert!(Self::recorded().iter().any(callback), "An expected embeddings generation was not recorded.");
    }

    #[track_caller]
    pub fn assert_not_generated(callback: impl Fn(&EmbeddingsPrompt) -> bool) {
        assert!(!Self::recorded().iter().any(callback), "An unexpected embeddings generation was recorded.");
    }

    #[track_caller]
    pub fn assert_nothing_generated() {
        assert!(Self::recorded().is_empty(), "Unexpected embeddings generations were recorded.");
    }

    /// The prompts a faked `queue()` recorded.
    #[track_caller]
    pub fn queued() -> Vec<QueuedEmbeddingsPrompt> {
        AiManager::current().embeddings_fake().map(|fake| fake.queued()).unwrap_or_default()
    }

    #[track_caller]
    pub fn assert_queued(callback: impl Fn(&QueuedEmbeddingsPrompt) -> bool) {
        assert!(Self::queued().iter().any(callback), "An expected queued embeddings generation was not recorded.");
    }

    #[track_caller]
    pub fn assert_not_queued(callback: impl Fn(&QueuedEmbeddingsPrompt) -> bool) {
        assert!(!Self::queued().iter().any(callback), "An unexpected queued embeddings generation was recorded.");
    }

    #[track_caller]
    pub fn assert_nothing_queued() {
        assert!(Self::queued().is_empty(), "Unexpected queued embeddings generations were recorded.");
    }

    /// A random unit vector of the given dimensions.
    pub fn fake_embedding(dimensions: usize) -> Vec<f64> {
        let values: Vec<f64> = (0..dimensions).map(|_| random_unit() * 2.0 - 1.0).collect();
        let magnitude = values.iter().map(|v| v * v).sum::<f64>().sqrt();
        if magnitude == 0.0 {
            return values;
        }
        values.into_iter().map(|v| v / magnitude).collect()
    }
}

/// A float in `[0, 1)` from a splitmix64 sequence, which is plenty for fake vectors.
pub(crate) fn random_unit() -> f64 {
    use std::sync::atomic::AtomicU64;
    static STATE: AtomicU64 = AtomicU64::new(0);
    let seed = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
    let mut z = STATE.fetch_add(0x9E37_79B9_7F4A_7C15, Ordering::Relaxed).wrapping_add(seed);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// PHP's `PendingEmbeddingsGeneration`: configure, then `.generate().await`.
#[must_use = "embeddings are only generated when `generate()` is awaited"]
#[derive(Clone)]
pub struct PendingEmbeddingsGeneration {
    inputs: Vec<EmbeddingInput>,
    invalid: Option<String>,
    dimensions: Option<u32>,
    cache_seconds: Option<u64>,
    should_cache: Option<bool>,
    cache_individually: Option<bool>,
    timeout: u64,
    provider: Option<ProviderSelection>,
    model: Option<String>,
    provider_options: ForProvider,
    headers: ForProvider,
}

impl PendingEmbeddingsGeneration {
    fn new(inputs: Vec<EmbeddingInput>) -> Self {
        let invalid = if inputs.is_empty() {
            Some("At least one input is required to generate embeddings.".to_string())
        } else {
            inputs.iter().enumerate().find_map(|(index, input)| match input {
                EmbeddingInput::Text(text) if text.trim().is_empty() => Some(format!("The input at index {index} must be a non-blank string.")),
                _ => None,
            })
        };
        Self {
            inputs,
            invalid,
            dimensions: None,
            cache_seconds: None,
            should_cache: None,
            cache_individually: None,
            timeout: 30,
            provider: None,
            model: None,
            provider_options: ForProvider::None,
            headers: ForProvider::None,
        }
    }

    pub fn inputs(&self) -> &[EmbeddingInput] {
        &self.inputs
    }

    pub fn dimensions(mut self, dimensions: u32) -> Self {
        self.dimensions = Some(dimensions);
        self
    }

    /// Enable caching for the given seconds (the configured default when `None`); zero or
    /// fewer seconds disables it. `individually` caches each input under its own key.
    pub fn cache(mut self, seconds: Option<i64>, individually: Option<bool>) -> Self {
        if let Some(seconds) = seconds
            && seconds <= 0
        {
            self.should_cache = Some(false);
            self.cache_seconds = None;
            self.cache_individually = None;
            return self;
        }
        self.should_cache = Some(true);
        self.cache_seconds = seconds.map(|s| s as u64);
        self.cache_individually = individually.or(self.cache_individually);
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

    /// Options resolved for each provider tried; `None` means no options.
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

    /// PHP's `queue()`: generate the embeddings on the queue. Await the result to dispatch it.
    pub fn queue(self) -> QueuedGenerationResponse<GenerateEmbeddings> {
        if let Some(message) = &self.invalid {
            return QueuedGenerationResponse::new(Err(Error::invalid(message.clone())));
        }
        QueuedGenerationResponse::new(Ok(GenerateEmbeddings::new(QueuedEmbeddingsRequest {
            inputs: self.inputs.iter().map(EmbeddingInput::to_queued).collect(),
            dimensions: self.dimensions,
            cache_seconds: self.cache_seconds,
            should_cache: self.should_cache,
            cache_individually: self.cache_individually,
            timeout: self.timeout,
            provider: self.provider.clone(),
            model: self.model.clone(),
            provider_options: self.provider_options.queueable(),
            headers: self.headers.queueable(),
        })))
    }

    /// Generate the embeddings, failing over through the selected providers.
    pub async fn generate(self) -> Result<EmbeddingsResponse, Error> {
        if let Some(message) = &self.invalid {
            return Err(Error::invalid(message.clone()));
        }
        let manager = AiManager::current();
        let providers: Vec<(String, Option<String>)> = match self.provider.clone() {
            None => vec![(manager.config().default_for_embeddings.clone(), self.model.clone())],
            Some(ProviderSelection::One(name)) => vec![(name, self.model.clone())],
            Some(ProviderSelection::Failover(list)) => list,
        };
        let attempts = providers.len();
        let mut last_error = None;
        for (index, (name, model)) in providers.into_iter().enumerate() {
            let provider = manager.text_provider(&name)?;
            let model = model.unwrap_or_else(|| provider.default_embeddings_model());
            let dimensions = self.dimensions.filter(|d| *d > 0).unwrap_or_else(|| provider.default_embeddings_dimensions());
            let options = self.provider_options.resolve(&provider);
            let headers = self.headers.resolve(&provider);
            let provider = Arc::new(provider.with_headers(&headers));
            let result = if self.should_cache_individually(&manager) {
                self.generate_with_individual_caching(&manager, &provider, &model, dimensions, &options).await
            } else {
                self.generate_with_shared_caching(&manager, &provider, &model, dimensions, &options).await
            };
            match result {
                Ok(response) => return Ok(response),
                Err(error) if error.is_failoverable() && index + 1 < attempts => last_error = Some(error),
                Err(error) => return Err(error),
            }
        }
        Err(last_error.unwrap_or_else(|| Error::Runtime("No AI providers were configured.".into())))
    }

    async fn embed(
        &self,
        manager: &AiManager,
        provider: &Arc<Provider>,
        inputs: Vec<EmbeddingInput>,
        model: &str,
        dimensions: u32,
        options: &Map<String, Value>,
    ) -> Result<EmbeddingsResponse, Error> {
        provider_embeddings(manager, provider, inputs, dimensions, model, self.timeout, options.clone()).await
    }

    async fn generate_with_shared_caching(
        &self,
        manager: &AiManager,
        provider: &Arc<Provider>,
        model: &str,
        dimensions: u32,
        options: &Map<String, Value>,
    ) -> Result<EmbeddingsResponse, Error> {
        if !self.should_cache(manager) {
            return self.embed(manager, provider, self.inputs.clone(), model, dimensions, options).await;
        }
        let mut normalized = Vec::new();
        for input in &self.inputs {
            normalized.push(normalize_input_for_cache(input).await?);
        }
        let key = cache_key(json!({
            "driver": provider.driver(),
            "model": model,
            "dimensions": dimensions,
            "options": fingerprint_options(options),
            "inputs": normalized,
        }));
        let store = cache_store(manager)?;
        if let Some(cached) = store.get::<CachedResponse>(&key).await.map_err(Error::Laravel)? {
            return Ok(EmbeddingsResponse::new(cached.embeddings, Usage::default(), Meta::new(cached.meta.provider, cached.meta.model)));
        }
        let response = self.embed(manager, provider, self.inputs.clone(), model, dimensions, options).await?;
        let cached = CachedResponse {
            embeddings: response.embeddings.clone(),
            meta: CachedMeta { provider: response.meta.provider.clone().unwrap_or_default(), model: response.meta.model.clone().unwrap_or_default() },
        };
        store.put(&key, cached, self.ttl(manager)).await.map_err(Error::Laravel)?;
        Ok(response)
    }

    async fn generate_with_individual_caching(
        &self,
        manager: &AiManager,
        provider: &Arc<Provider>,
        model: &str,
        dimensions: u32,
        options: &Map<String, Value>,
    ) -> Result<EmbeddingsResponse, Error> {
        let fingerprint = fingerprint_options(options);
        let mut keys = Vec::new();
        for input in &self.inputs {
            keys.push(cache_key(json!({
                "driver": provider.driver(),
                "model": model,
                "dimensions": dimensions,
                "options": fingerprint,
                "input": normalize_input_for_cache(input).await?,
            })));
        }
        let store = cache_store(manager)?;
        let cached: Vec<Option<Vec<f64>>> = store.many(&keys).await.map_err(Error::Laravel)?;

        if cached.iter().all(Option::is_some) {
            let embeddings = cached.into_iter().flatten().collect();
            return Ok(EmbeddingsResponse::new(embeddings, Usage::default(), Meta::new(provider.name(), model)));
        }

        let uncached: Vec<usize> = (0..self.inputs.len()).filter(|i| cached[*i].is_none()).collect();
        let inputs = uncached.iter().map(|i| self.inputs[*i].clone()).collect();
        let response = self.embed(manager, provider, inputs, model, dimensions, options).await?;
        if response.embeddings.len() != uncached.len() {
            return Err(Error::EmbeddingsCountMismatch { expected: uncached.len(), actual: response.embeddings.len() });
        }

        let mut embeddings = cached;
        let mut fresh = Vec::new();
        for (index, embedding) in uncached.iter().zip(&response.embeddings) {
            embeddings[*index] = Some(embedding.clone());
            fresh.push((keys[*index].clone(), embedding.clone()));
        }
        store.put_many(fresh, self.ttl(manager)).await.map_err(Error::Laravel)?;

        Ok(EmbeddingsResponse { embeddings: embeddings.into_iter().flatten().collect(), ..response })
    }

    fn should_cache(&self, manager: &AiManager) -> bool {
        self.should_cache.unwrap_or(manager.config().caching.embeddings.cache)
    }

    fn should_cache_individually(&self, manager: &AiManager) -> bool {
        self.should_cache(manager) && self.cache_individually.unwrap_or(manager.config().caching.embeddings.individually)
    }

    fn ttl(&self, manager: &AiManager) -> Duration {
        Duration::from_secs(self.cache_seconds.unwrap_or(manager.config().caching.embeddings.seconds))
    }
}

impl std::future::IntoFuture for PendingEmbeddingsGeneration {
    type Output = Result<EmbeddingsResponse, Error>;
    type IntoFuture = std::pin::Pin<Box<dyn std::future::Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.generate())
    }
}

#[derive(Serialize, Deserialize)]
struct CachedResponse {
    embeddings: Vec<Vec<f64>>,
    meta: CachedMeta,
}

#[derive(Serialize, Deserialize)]
struct CachedMeta {
    provider: String,
    model: String,
}

fn cache_store(manager: &AiManager) -> Result<laravel::cache::Repository, Error> {
    match &manager.config().caching.embeddings.store {
        Some(name) => laravel::cache::store(name),
        None => laravel::cache::manager().default_store(),
    }
    .map_err(Error::Laravel)
}

fn sha256(bytes: impl AsRef<[u8]>) -> String {
    Sha256::digest(bytes.as_ref()).iter().map(|b| format!("{b:02x}")).collect()
}

fn cache_key(parts: Value) -> String {
    format!("laravel-embeddings:{}", sha256(parts.to_string()))
}

/// A hash of the options that ignores the order of object keys.
fn fingerprint_options(options: &Map<String, Value>) -> String {
    if options.is_empty() {
        return String::new();
    }
    sha256(normalize_for_fingerprint(&Value::Object(options.clone())).to_string())
}

fn normalize_for_fingerprint(value: &Value) -> Value {
    match value {
        Value::Array(list) => Value::Array(list.iter().map(normalize_for_fingerprint).collect()),
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            Value::Object(entries.into_iter().map(|(k, v)| (k.clone(), normalize_for_fingerprint(v))).collect())
        }
        other => other.clone(),
    }
}

/// A deterministic description of an input for its cache key. Remote files are keyed by
/// their URL, so caching never fetches them; other files by a hash of their content.
async fn normalize_input_for_cache(input: &EmbeddingInput) -> Result<Value, Error> {
    let file = match input {
        EmbeddingInput::Text(text) => return Ok(json!({"type": "text", "value": text})),
        EmbeddingInput::File(file) => file,
    };
    let kind = match file.kind {
        FileKind::Image => "image",
        FileKind::Audio => "audio",
        FileKind::Document => "document",
        FileKind::Video => "video",
    };
    Ok(match &file.source {
        FileSource::Provider(id) => json!({"type": kind, "source": "provider", "id": id, "name": file.name()}),
        FileSource::Remote(url) => json!({"type": kind, "source": "remote", "url": url, "mime": file.declared_mime_type(), "name": file.name()}),
        _ => json!({"type": kind, "source": "content", "hash": sha256(file.content().await?), "mime": file.mime_type(), "name": file.name()}),
    })
}

/// PHP's `GeneratesEmbeddings::embeddings()`: record the prompt when faked, otherwise check
/// the provider supports the inputs, then call the gateway.
pub(crate) async fn provider_embeddings(
    manager: &AiManager,
    provider: &Arc<Provider>,
    inputs: Vec<EmbeddingInput>,
    dimensions: u32,
    model: &str,
    timeout: u64,
    provider_options: Map<String, Value>,
) -> Result<EmbeddingsResponse, Error> {
    let prompt = EmbeddingsPrompt {
        inputs,
        dimensions,
        provider: provider.clone(),
        model: model.to_string(),
        timeout,
        provider_options,
    };
    let fake = manager.embeddings_fake();
    match &fake {
        Some(_) => manager.record_embeddings(prompt.clone()),
        None => provider.validate_embedding_inputs(&prompt.inputs, model)?,
    }
    crate::events::reporting(&prompt, async {
        if let Some(fake) = &fake {
            return fake.generate(&prompt);
        }
        let gateway = crate::drivers::embedding_gateway(provider.driver())
            .ok_or_else(|| Error::invalid(format!("Provider [{}] does not support embeddings.", provider.driver())))?;
        gateway.generate_embeddings(provider, model, &prompt.inputs, dimensions, timeout, &prompt.provider_options).await
    })
    .await
}

/// One fake response: vectors for each input, or a whole response.
#[derive(Debug, Clone)]
pub enum FakeEmbeddingResponse {
    Vectors(Vec<Vec<f64>>),
    Response(EmbeddingsResponse),
}

impl From<Vec<Vec<f64>>> for FakeEmbeddingResponse {
    fn from(vectors: Vec<Vec<f64>>) -> Self {
        FakeEmbeddingResponse::Vectors(vectors)
    }
}

impl From<EmbeddingsResponse> for FakeEmbeddingResponse {
    fn from(response: EmbeddingsResponse) -> Self {
        FakeEmbeddingResponse::Response(response)
    }
}

type EmbeddingResponder = dyn Fn(&EmbeddingsPrompt) -> FakeEmbeddingResponse + Send + Sync;

/// The responses a fake gives, in order, or a closure called for every generation.
#[derive(Clone)]
pub enum FakeEmbeddingResponses {
    List(Vec<FakeEmbeddingResponse>),
    Each(Arc<EmbeddingResponder>),
}

impl Default for FakeEmbeddingResponses {
    fn default() -> Self {
        FakeEmbeddingResponses::List(Vec::new())
    }
}

impl FakeEmbeddingResponses {
    pub fn using<R: Into<FakeEmbeddingResponse>>(respond: impl Fn(&EmbeddingsPrompt) -> R + Send + Sync + 'static) -> Self {
        FakeEmbeddingResponses::Each(Arc::new(move |prompt| respond(prompt).into()))
    }
}

impl From<()> for FakeEmbeddingResponses {
    fn from(_: ()) -> Self {
        Self::default()
    }
}

impl<R: Into<FakeEmbeddingResponse>> From<Vec<R>> for FakeEmbeddingResponses {
    fn from(responses: Vec<R>) -> Self {
        FakeEmbeddingResponses::List(responses.into_iter().map(Into::into).collect())
    }
}

/// PHP's `FakeEmbeddingGateway`.
pub struct FakeEmbeddingGateway {
    queued: std::sync::Mutex<Vec<QueuedEmbeddingsPrompt>>,
    responses: FakeEmbeddingResponses,
    index: AtomicUsize,
    prevent_stray: Mutex<bool>,
}

impl FakeEmbeddingGateway {
    /// The prompts `queue()` recorded while this fake was active.
    pub fn queued(&self) -> Vec<QueuedEmbeddingsPrompt> {
        self.queued.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub(crate) fn record_queued(&self, prompt: QueuedEmbeddingsPrompt) {
        self.queued.lock().unwrap_or_else(|e| e.into_inner()).push(prompt);
    }

    pub fn new(responses: FakeEmbeddingResponses) -> Self {
        Self { responses, index: AtomicUsize::new(0), prevent_stray: Mutex::new(false), queued: Mutex::default() }
    }

    /// Fail any generation without a fake response instead of making one up.
    pub fn prevent_stray_embeddings(&self) -> &Self {
        *self.prevent_stray.lock().unwrap() = true;
        self
    }

    fn generate(&self, prompt: &EmbeddingsPrompt) -> Result<EmbeddingsResponse, Error> {
        let index = self.index.fetch_add(1, Ordering::SeqCst);
        let response = match &self.responses {
            FakeEmbeddingResponses::List(list) => list.get(index).cloned(),
            FakeEmbeddingResponses::Each(respond) => Some(respond(prompt)),
        };
        let vectors = match response {
            Some(FakeEmbeddingResponse::Response(response)) => return Ok(response),
            Some(FakeEmbeddingResponse::Vectors(vectors)) => vectors,
            None if *self.prevent_stray.lock().unwrap() => {
                return Err(Error::Runtime("Attempted embedding generation without a fake response.".into()));
            }
            None => {
                if prompt.dimensions == 0 {
                    return Err(Error::Runtime(
                        "Unable to generate fake embeddings without positive dimensions. Configure embedding dimensions or provide a fake response.".into(),
                    ));
                }
                (0..prompt.inputs.len()).map(|_| Embeddings::fake_embedding(prompt.dimensions as usize)).collect()
            }
        };
        Ok(EmbeddingsResponse::new(vectors, Usage::default(), Meta::new(prompt.provider.name(), prompt.model.clone())))
    }
}

impl EmbeddingInput {
    fn to_queued(&self) -> Value {
        match self {
            EmbeddingInput::Text(text) => Value::String(text.clone()),
            EmbeddingInput::File(file) => file.to_value(),
        }
    }

    fn from_queued(value: &Value) -> Result<Self, Error> {
        match value {
            Value::String(text) => Ok(EmbeddingInput::Text(text.clone())),
            other => File::from_value(other)?
                .map(EmbeddingInput::File)
                .ok_or_else(|| Error::invalid("A queued embeddings input could not be restored.")),
        }
    }
}

/// PHP's `QueuedEmbeddingsPrompt`: what a faked `queue()` records.
#[derive(Debug, Clone)]
pub struct QueuedEmbeddingsPrompt {
    pub inputs: Vec<EmbeddingInput>,
    pub dimensions: Option<u32>,
    pub provider: Option<ProviderSelection>,
    pub model: Option<String>,
    pub timeout: u64,
    pub provider_options: Map<String, Value>,
}

impl QueuedEmbeddingsPrompt {
    /// Whether any text input contains the given string.
    pub fn contains(&self, needle: &str) -> bool {
        self.inputs.iter().filter_map(EmbeddingInput::as_text).any(|text| text.contains(needle))
    }

    /// Whether any text input is exactly the given string.
    pub fn has_input(&self, input: &str) -> bool {
        self.inputs.iter().filter_map(EmbeddingInput::as_text).any(|text| text == input)
    }

    pub fn count(&self) -> usize {
        self.inputs.len()
    }
}

/// What a [`GenerateEmbeddings`] job stores.
#[doc(hidden)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueuedEmbeddingsRequest {
    inputs: Vec<Value>,
    dimensions: Option<u32>,
    cache_seconds: Option<u64>,
    should_cache: Option<bool>,
    cache_individually: Option<bool>,
    timeout: u64,
    provider: Option<ProviderSelection>,
    model: Option<String>,
    provider_options: Map<String, Value>,
    headers: Map<String, Value>,
}

impl QueuedEmbeddingsRequest {
    fn inputs(&self) -> Result<Vec<EmbeddingInput>, Error> {
        self.inputs.iter().map(EmbeddingInput::from_queued).collect()
    }

    async fn generate(self) -> Result<EmbeddingsResponse, Error> {
        let mut pending = PendingEmbeddingsGeneration::new(self.inputs()?);
        pending.dimensions = self.dimensions;
        pending.cache_seconds = self.cache_seconds;
        pending.should_cache = self.should_cache;
        pending.cache_individually = self.cache_individually;
        pending.timeout = self.timeout;
        pending.provider = self.provider;
        pending.model = self.model;
        pending.provider_options = ForProvider::Fixed(self.provider_options);
        pending.headers = ForProvider::Fixed(self.headers);
        pending.generate().await
    }

    fn record_if_faked(&self) {
        if let Some(fake) = AiManager::current().embeddings_fake() {
            fake.record_queued(QueuedEmbeddingsPrompt {
                inputs: self.inputs().unwrap_or_default(),
                dimensions: self.dimensions,
                provider: self.provider.clone(),
                model: self.model.clone(),
                timeout: self.timeout,
                provider_options: self.provider_options.clone(),
            });
        }
    }
}

generation_job!(
    /// The job `queue()` dispatches: generates the embeddings (PHP's `GenerateEmbeddings`).
    GenerateEmbeddings,
    QueuedEmbeddingsRequest,
    EmbeddingsResponse,
    "laravel_ai.generate_embeddings"
);

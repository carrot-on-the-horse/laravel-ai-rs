//! PHP's `Laravel\Ai\Image`: generating and editing images, with fakes.
//!
//! ```ignore
//! let response = Image::of("A lighthouse at dusk").landscape().quality("high").generate().await?;
//! let path = response.store("generated", Some("public")).await?;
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
use crate::files::{File, FileSource};
use crate::queued_generation::{QueuedGenerationResponse, generation_job};
use crate::manager::AiManager;
use crate::provider_options::ForProvider;
use crate::providers::Provider;
use crate::responses::RawResponse;
use crate::responses::data::Meta;
use crate::Error;

/// PHP's `ImageUsage`: text usage plus the image tokens of each direction.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageUsage {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_input_tokens: Option<u64>,
    pub cache_write_input_tokens: Option<u64>,
    pub reasoning_tokens: Option<u64>,
    pub image_input_tokens: Option<u64>,
    pub image_output_tokens: Option<u64>,
}

/// PHP's `GeneratedImage`: base64 image data and its mime type.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeneratedImage {
    pub image: String,
    pub mime: Option<String>,
}

impl std::fmt::Display for GeneratedImage {
    /// PHP's `__toString()`: the decoded image content.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&String::from_utf8_lossy(&self.content()))
    }
}

impl GeneratedImage {
    pub fn new(image: impl Into<String>, mime: Option<&str>) -> Self {
        Self { image: image.into(), mime: mime.map(str::to_string) }
    }

    pub fn mime(&self) -> &str {
        self.mime.as_deref().filter(|m| !m.is_empty()).unwrap_or("image/png")
    }

    /// The decoded image bytes.
    pub fn content(&self) -> Vec<u8> {
        STANDARD.decode(&self.image).unwrap_or_default()
    }

    fn random_storage_name(&self) -> String {
        crate::support::random_storage_name(match self.mime() {
            "image/jpeg" => ".jpg",
            "image/webp" => ".webp",
            _ => ".png",
        })
    }

    /// Store the image under a random name in the directory, returning its path.
    pub async fn store(&self, path: &str, disk: Option<&str>) -> Result<String, Error> {
        self.store_as(path, Some(&self.random_storage_name()), disk).await
    }

    /// Store the image as `path/name`, or at `path` when `name` is `None`, returning its path.
    pub async fn store_as(&self, path: &str, name: Option<&str>, disk: Option<&str>) -> Result<String, Error> {
        crate::support::store_as(path, name, disk, self.content()).await
    }
}

/// PHP's `ImageResponse`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ImageResponse {
    pub images: Vec<GeneratedImage>,
    pub usage: ImageUsage,
    pub meta: Meta,
    #[serde(skip)]
    pub raw: Option<RawResponse>,
}

impl ImageResponse {
    pub fn new(images: Vec<GeneratedImage>, usage: ImageUsage, meta: Meta) -> Self {
        Self { images, usage, meta, raw: None }
    }

    pub fn with_raw_response(mut self, raw: impl Into<RawResponse>) -> Self {
        self.raw = Some(raw.into());
        self
    }

    pub fn first_image(&self) -> Result<&GeneratedImage, Error> {
        self.images.first().ok_or_else(|| Error::Runtime("The image response does not contain any images.".into()))
    }

    pub fn len(&self) -> usize {
        self.images.len()
    }

    pub fn is_empty(&self) -> bool {
        self.images.is_empty()
    }

    pub async fn store(&self, path: &str, disk: Option<&str>) -> Result<String, Error> {
        self.first_image()?.store(path, disk).await
    }

    pub async fn store_as(&self, path: &str, name: Option<&str>, disk: Option<&str>) -> Result<String, Error> {
        self.first_image()?.store_as(path, name, disk).await
    }

    /// An `<img>` tag with the first image inlined.
    pub fn to_html(&self, alt: &str) -> Result<String, Error> {
        let image = self.first_image()?;
        Ok(format!(r#"<img src="data:{};base64,{}" alt="{}" />"#, escape(image.mime()), escape(&image.image), escape(alt)))
    }
}

fn escape(value: &str) -> String {
    value.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;").replace('\'', "&#039;")
}

/// PHP's `ImagePrompt`: what a fake gateway and assertions see.
#[derive(Debug, Clone)]
pub struct ImagePrompt {
    pub prompt: String,
    pub attachments: Vec<File>,
    pub size: Option<String>,
    pub quality: Option<String>,
    pub provider: Arc<Provider>,
    pub model: String,
    pub timeout: Option<u64>,
    pub provider_options: Map<String, Value>,
}

impl ImagePrompt {
    pub fn contains(&self, needle: &str) -> bool {
        self.prompt.contains(needle)
    }
}

/// PHP's `ImageGateway`.
#[async_trait::async_trait]
pub trait ImageGateway: Send + Sync {
    #[allow(clippy::too_many_arguments)]
    async fn generate_image(
        &self,
        provider: &Provider,
        model: &str,
        prompt: &str,
        attachments: &[File],
        size: Option<&str>,
        quality: Option<&str>,
        timeout: Option<u64>,
        provider_options: &Map<String, Value>,
    ) -> Result<ImageResponse, Error>;
}

/// PHP's `Image` facade.
pub struct Image;

impl Image {
    /// Start an image generation. A blank prompt fails when it is generated.
    pub fn of(prompt: impl Into<String>) -> PendingImageGeneration {
        PendingImageGeneration::new(prompt.into())
    }

    #[track_caller]
    pub fn fake(responses: impl Into<FakeImageResponses>) -> Arc<FakeImageGateway> {
        AiManager::current().fake_images(FakeImageGateway::new(responses.into()))
    }

    #[track_caller]
    pub fn is_faked() -> bool {
        AiManager::current().images_fake().is_some()
    }

    #[track_caller]
    pub fn recorded() -> Vec<ImagePrompt> {
        AiManager::current().recorded_images()
    }

    #[track_caller]
    pub fn assert_generated(callback: impl Fn(&ImagePrompt) -> bool) {
        assert!(Self::recorded().iter().any(callback), "An expected image generation was not recorded.");
    }

    #[track_caller]
    pub fn assert_not_generated(callback: impl Fn(&ImagePrompt) -> bool) {
        assert!(!Self::recorded().iter().any(callback), "An unexpected image generation was recorded.");
    }

    #[track_caller]
    pub fn assert_nothing_generated() {
        assert!(Self::recorded().is_empty(), "Unexpected image generations were recorded.");
    }

    /// The prompts a faked `queue()` recorded.
    #[track_caller]
    pub fn queued() -> Vec<QueuedImagePrompt> {
        AiManager::current().images_fake().map(|fake| fake.queued()).unwrap_or_default()
    }

    #[track_caller]
    pub fn assert_queued(callback: impl Fn(&QueuedImagePrompt) -> bool) {
        assert!(Self::queued().iter().any(callback), "An expected queued image generation was not recorded.");
    }

    #[track_caller]
    pub fn assert_not_queued(callback: impl Fn(&QueuedImagePrompt) -> bool) {
        assert!(!Self::queued().iter().any(callback), "An unexpected queued image generation was recorded.");
    }

    #[track_caller]
    pub fn assert_nothing_queued() {
        assert!(Self::queued().is_empty(), "Unexpected queued image generations were recorded.");
    }
}

/// PHP's `PendingImageGeneration`: configure, then `.generate().await`.
#[must_use = "an image is only generated when `generate()` is awaited"]
#[derive(Clone)]
pub struct PendingImageGeneration {
    prompt: String,
    attachments: Vec<File>,
    size: Option<String>,
    quality: Option<String>,
    timeout: Option<u64>,
    provider: Option<ProviderSelection>,
    model: Option<String>,
    provider_options: ForProvider,
    headers: ForProvider,
}

impl PendingImageGeneration {
    fn new(prompt: String) -> Self {
        Self {
            prompt,
            attachments: Vec::new(),
            size: None,
            quality: None,
            timeout: None,
            provider: None,
            model: None,
            provider_options: ForProvider::None,
            headers: ForProvider::None,
        }
    }

    /// Images to edit or take as reference.
    pub fn attachments(mut self, attachments: impl IntoIterator<Item = impl Into<File>>) -> Self {
        self.attachments = attachments.into_iter().map(Into::into).collect();
        self
    }

    /// An aspect ratio such as `16:9`, or a provider's own size.
    pub fn size(mut self, size: impl Into<String>) -> Self {
        self.size = Some(size.into());
        self
    }

    pub fn square(self) -> Self {
        self.size("1:1")
    }

    pub fn portrait(self) -> Self {
        self.size("2:3")
    }

    pub fn landscape(self) -> Self {
        self.size("3:2")
    }

    pub fn quality(mut self, quality: impl Into<String>) -> Self {
        self.quality = Some(quality.into());
        self
    }

    pub fn timeout(mut self, seconds: impl Into<Option<u64>>) -> Self {
        self.timeout = seconds.into();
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

    /// Provider options. A file option, such as OpenAI's `mask`, is given as `file.to_value()`.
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

    /// PHP's `queue()`: generate the image on the queue. Await the result to dispatch it. Only
    /// local images or images stored on a disk may be attachments.
    pub fn queue(self) -> QueuedGenerationResponse<GenerateImage> {
        if self.attachments.iter().any(|file| !matches!(file.source, FileSource::Local { .. } | FileSource::Stored { .. })) {
            return QueuedGenerationResponse::new(Err(Error::Logic(
                "Only local images or images stored on a filesystem disk may be attachments for queued image generations.".into(),
            )));
        }
        QueuedGenerationResponse::new(Ok(GenerateImage::new(QueuedImageRequest {
            prompt: self.prompt.clone(),
            attachments: self.attachments.iter().map(File::to_value).collect(),
            size: self.size.clone(),
            quality: self.quality.clone(),
            timeout: self.timeout,
            provider: self.provider.clone(),
            model: self.model.clone(),
            provider_options: self.provider_options.queueable(),
            headers: self.headers.queueable(),
        })))
    }

    pub async fn generate(self) -> Result<ImageResponse, Error> {
        if self.prompt.trim().is_empty() {
            return Err(Error::invalid("A prompt is required to generate an image."));
        }
        let manager = AiManager::current();
        let providers: Vec<(String, Option<String>)> = match self.provider.clone() {
            None => vec![(manager.config().default_for_images.clone(), self.model.clone())],
            Some(ProviderSelection::One(name)) => vec![(name, self.model.clone())],
            Some(ProviderSelection::Failover(list)) => list,
        };
        let attempts = providers.len();
        let mut last_error = None;
        for (index, (name, model)) in providers.into_iter().enumerate() {
            let provider = manager.text_provider(&name)?;
            let options = self.provider_options.resolve(&provider);
            let headers = self.headers.resolve(&provider);
            let model = model.unwrap_or_else(|| provider.default_image_model());
            let provider = Arc::new(provider.with_headers(&headers));
            let prompt = ImagePrompt {
                prompt: self.prompt.clone(),
                attachments: self.attachments.clone(),
                size: self.size.clone(),
                quality: self.quality.clone(),
                provider: provider.clone(),
                model: model.clone(),
                timeout: self.timeout,
                provider_options: options,
            };
            match provider_image(&manager, prompt).await {
                Ok(response) => return Ok(response),
                Err(error) if error.is_failoverable() && index + 1 < attempts => last_error = Some(error),
                Err(error) => return Err(error),
            }
        }
        Err(last_error.unwrap_or_else(|| Error::Runtime("No AI providers were configured.".into())))
    }
}

impl std::future::IntoFuture for PendingImageGeneration {
    type Output = Result<ImageResponse, Error>;
    type IntoFuture = std::pin::Pin<Box<dyn std::future::Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.generate())
    }
}

/// PHP's `GeneratesImages::image()`.
/// Reported with its operation events.
async fn provider_image(manager: &AiManager, prompt: ImagePrompt) -> Result<ImageResponse, Error> {
    crate::events::reporting(&prompt, attempt_image(manager, &prompt)).await
}

async fn attempt_image(manager: &AiManager, prompt: &ImagePrompt) -> Result<ImageResponse, Error> {
    if let Some(fake) = manager.images_fake() {
        manager.record_image(prompt.clone());
        return fake.generate(prompt);
    }
    let provider = prompt.provider.clone();
    let gateway = crate::drivers::image_gateway(provider.driver())
        .ok_or_else(|| Error::invalid(format!("Provider [{}] does not support image generation.", provider.driver())))?;
    gateway
        .generate_image(
            &provider,
            &prompt.model,
            &prompt.prompt,
            &prompt.attachments,
            prompt.size.as_deref(),
            prompt.quality.as_deref(),
            prompt.timeout,
            &prompt.provider_options,
        )
        .await
}

type ImageResponder = dyn Fn(&ImagePrompt) -> Result<FakeImageResponse, Error> + Send + Sync;

/// One fake response: base64 image data, a whole response, or a closure given the prompt.
#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
pub enum FakeImageResponse {
    Image(String),
    Response(ImageResponse),
    Using(Arc<ImageResponder>),
}

impl FakeImageResponse {
    pub fn using<R: Into<FakeImageResponse>>(respond: impl Fn(&ImagePrompt) -> R + Send + Sync + 'static) -> Self {
        FakeImageResponse::Using(Arc::new(move |prompt| Ok(respond(prompt).into())))
    }

    /// A closure that may fail, like a PHP fake closure that throws.
    pub fn try_using<R: Into<FakeImageResponse>>(respond: impl Fn(&ImagePrompt) -> Result<R, Error> + Send + Sync + 'static) -> Self {
        FakeImageResponse::Using(Arc::new(move |prompt| respond(prompt).map(Into::into)))
    }
}

impl From<&str> for FakeImageResponse {
    fn from(image: &str) -> Self {
        FakeImageResponse::Image(image.to_string())
    }
}

impl From<String> for FakeImageResponse {
    fn from(image: String) -> Self {
        FakeImageResponse::Image(image)
    }
}

impl From<ImageResponse> for FakeImageResponse {
    fn from(response: ImageResponse) -> Self {
        FakeImageResponse::Response(response)
    }
}

/// The responses a fake gives, in order, or one closure for every generation.
#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
pub enum FakeImageResponses {
    List(Vec<FakeImageResponse>),
    Each(FakeImageResponse),
}

impl From<()> for FakeImageResponses {
    fn from(_: ()) -> Self {
        FakeImageResponses::List(Vec::new())
    }
}

impl<R: Into<FakeImageResponse>> From<Vec<R>> for FakeImageResponses {
    fn from(responses: Vec<R>) -> Self {
        FakeImageResponses::List(responses.into_iter().map(Into::into).collect())
    }
}

impl From<FakeImageResponse> for FakeImageResponses {
    fn from(response: FakeImageResponse) -> Self {
        FakeImageResponses::Each(response)
    }
}

/// PHP's `FakeImageGateway`.
pub struct FakeImageGateway {
    queued: std::sync::Mutex<Vec<QueuedImagePrompt>>,
    responses: FakeImageResponses,
    index: AtomicUsize,
    prevent_stray: AtomicBool,
}

impl FakeImageGateway {
    /// The prompts `queue()` recorded while this fake was active.
    pub fn queued(&self) -> Vec<QueuedImagePrompt> {
        self.queued.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub(crate) fn record_queued(&self, prompt: QueuedImagePrompt) {
        self.queued.lock().unwrap_or_else(|e| e.into_inner()).push(prompt);
    }

    pub fn new(responses: FakeImageResponses) -> Self {
        Self { responses, index: AtomicUsize::new(0), prevent_stray: AtomicBool::new(false), queued: Default::default() }
    }

    pub fn prevent_stray_images(&self) -> &Self {
        self.prevent_stray.store(true, Ordering::SeqCst);
        self
    }

    fn generate(&self, prompt: &ImagePrompt) -> Result<ImageResponse, Error> {
        let index = self.index.fetch_add(1, Ordering::SeqCst);
        let mut response = match &self.responses {
            FakeImageResponses::List(list) => list.get(index).cloned(),
            FakeImageResponses::Each(response) => Some(response.clone()),
        };
        if let Some(FakeImageResponse::Using(respond)) = &response {
            response = Some(respond(prompt)?);
        }
        let image = match response {
            Some(FakeImageResponse::Response(response)) => return Ok(response),
            Some(FakeImageResponse::Image(image)) => image,
            Some(FakeImageResponse::Using(_)) => return Err(Error::Runtime("A fake image closure returned another closure.".into())),
            None if self.prevent_stray.load(Ordering::SeqCst) => {
                return Err(Error::Runtime("Attempted image generation without a fake response.".into()));
            }
            None => STANDARD.encode("fake-image-content"),
        };
        Ok(ImageResponse::new(
            vec![GeneratedImage::new(image, Some("image/png"))],
            ImageUsage::default(),
            Meta::new(prompt.provider.name(), prompt.model.clone()),
        ))
    }
}

fn restore_files(values: &[Value]) -> Result<Vec<File>, Error> {
    values.iter().map(|value| File::from_value(value)?.ok_or_else(|| Error::invalid("A queued attachment could not be restored."))).collect()
}

/// PHP's `QueuedImagePrompt`: what a faked `queue()` records.
#[derive(Debug, Clone)]
pub struct QueuedImagePrompt {
    pub prompt: String,
    pub attachments: Vec<File>,
    pub size: Option<String>,
    pub quality: Option<String>,
    pub provider: Option<ProviderSelection>,
    pub model: Option<String>,
    pub timeout: Option<u64>,
    pub provider_options: Map<String, Value>,
}

impl QueuedImagePrompt {
    pub fn contains(&self, needle: &str) -> bool {
        self.prompt.contains(needle)
    }

    pub fn is_square(&self) -> bool {
        self.size.as_deref() == Some("1:1")
    }

    pub fn is_landscape(&self) -> bool {
        self.size.as_deref() == Some("3:2")
    }

    pub fn is_portrait(&self) -> bool {
        self.size.as_deref() == Some("2:3")
    }
}

/// What a [`GenerateImage`] job stores.
#[doc(hidden)]
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QueuedImageRequest {
    prompt: String,
    attachments: Vec<Value>,
    size: Option<String>,
    quality: Option<String>,
    timeout: Option<u64>,
    provider: Option<ProviderSelection>,
    model: Option<String>,
    provider_options: Map<String, Value>,
    headers: Map<String, Value>,
}

impl QueuedImageRequest {
    async fn generate(self) -> Result<ImageResponse, Error> {
        let mut pending = PendingImageGeneration::new(self.prompt);
        pending.attachments = restore_files(&self.attachments)?;
        pending.size = self.size;
        pending.quality = self.quality;
        pending.timeout = self.timeout;
        pending.provider = self.provider;
        pending.model = self.model;
        pending.provider_options = ForProvider::Fixed(self.provider_options);
        pending.headers = ForProvider::Fixed(self.headers);
        pending.generate().await
    }

    fn record_if_faked(&self) {
        if let Some(fake) = AiManager::current().images_fake() {
            fake.record_queued(QueuedImagePrompt {
                prompt: self.prompt.clone(),
                attachments: restore_files(&self.attachments).unwrap_or_default(),
                size: self.size.clone(),
                quality: self.quality.clone(),
                provider: self.provider.clone(),
                model: self.model.clone(),
                timeout: self.timeout,
                provider_options: self.provider_options.clone(),
            });
        }
    }
}

generation_job!(
    /// The job `queue()` dispatches: generates the image (PHP's `GenerateImage`).
    GenerateImage,
    QueuedImageRequest,
    ImageResponse,
    "laravel_ai.generate_image"
);

//! PHP's `Laravel\Ai\Files`: uploading files to a provider, reading and deleting them, with fakes.
//!
//! ```ignore
//! let stored = Document::from_path("storage/app/report.pdf").put().provider("gemini").await?;
//! let file = Files::get(&stored.id).provider("gemini").await?;
//! Files::delete(&stored.id).provider("gemini").await?;
//! ```

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use laravel::http::UploadedFile;
use md5::{Digest, Md5};
use serde_json::{Map, Value};

use super::{Document, File};
use crate::manager::AiManager;
use crate::providers::Provider;
use crate::events::{FileDeleted, FileStored, StoringFile, StoringFileFailed, dispatch, dispatching_failure};
use crate::responses::RawResponse;
use crate::Error;

/// PHP's `FileResponse`: a file the provider holds. Serializing leaves out the raw response.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct FileResponse {
    pub id: String,
    pub mime: Option<String>,
    pub content: Option<String>,
    #[serde(skip)]
    pub raw: Option<RawResponse>,
}

impl FileResponse {
    pub fn new(id: impl Into<String>, mime: Option<&str>, content: Option<&str>) -> Self {
        Self { id: id.into(), mime: mime.map(str::to_string), content: content.map(str::to_string), raw: None }
    }

    pub fn with_raw_response(mut self, raw: impl Into<RawResponse>) -> Self {
        self.raw = Some(raw.into());
        self
    }

    pub fn mime_type(&self) -> Option<&str> {
        self.mime.as_deref()
    }
}

/// PHP's `StoredFileResponse`: the provider's id for an uploaded file.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StoredFileResponse {
    pub id: String,
    pub raw: Option<RawResponse>,
}

impl StoredFileResponse {
    pub fn new(id: impl Into<String>) -> Self {
        Self { id: id.into(), raw: None }
    }

    pub fn with_raw_response(mut self, raw: impl Into<RawResponse>) -> Self {
        self.raw = Some(raw.into());
        self
    }
}

/// PHP's `FileGateway`.
#[async_trait::async_trait]
pub trait FileGateway: Send + Sync {
    async fn get_file(&self, provider: &Provider, file_id: &str) -> Result<FileResponse, Error>;

    async fn put_file(&self, provider: &Provider, file: &File) -> Result<StoredFileResponse, Error>;

    async fn delete_file(&self, provider: &Provider, file_id: &str) -> Result<(), Error>;
}

/// A file stored while files were faked, with its content as it was then.
#[derive(Debug, Clone)]
pub struct RecordedUpload {
    pub file: File,
    pub content: Vec<u8>,
}

impl RecordedUpload {
    pub fn name(&self) -> Option<String> {
        self.file.name()
    }

    pub fn mime_type(&self) -> Option<String> {
        self.file.mime_type()
    }

    /// The content as text (PHP's `(string) $file`).
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.content).into_owned()
    }
}

/// PHP's `Files` facade.
pub struct Files;

impl Files {
    /// Read a file the provider holds.
    pub fn get(file_id: impl Into<String>) -> PendingFileOperation<FileResponse> {
        PendingFileOperation::new(FileOperation::Get(file_id.into()))
    }

    /// Upload a file: an attachment, or an uploaded file as a document.
    pub fn put(file: impl IntoStorableFile) -> PendingFileUpload {
        PendingFileUpload::new(file.into_storable())
    }

    /// Upload raw content as a document.
    pub fn put_content(content: impl AsRef<[u8]>) -> PendingFileUpload {
        Self::put(Document::from_string(content, None))
    }

    pub fn put_from_path(path: impl Into<std::path::PathBuf>) -> PendingFileUpload {
        Self::put(Document::from_path(path))
    }

    pub fn put_from_storage(path: impl Into<String>, disk: Option<&str>) -> PendingFileUpload {
        Self::put(Document::from_storage(path, disk))
    }

    /// Delete a file the provider holds.
    pub fn delete(file_id: impl Into<String>) -> PendingFileOperation<()> {
        PendingFileOperation::new(FileOperation::Delete(file_id.into()))
    }

    #[track_caller]
    pub fn fake(responses: impl Into<FakeFileResponses>) -> Arc<FakeFileGateway> {
        AiManager::current().fake_files(FakeFileGateway::new(responses.into()))
    }

    /// The id a fake gives a stored file (PHP's `Files::fakeId()`).
    pub fn fake_id(name_or_content: impl AsRef<[u8]>) -> String {
        let digest = Md5::digest(name_or_content.as_ref());
        format!("fake_file_{}", digest.iter().map(|b| format!("{b:02x}")).collect::<String>())
    }

    #[track_caller]
    pub fn is_faked() -> bool {
        AiManager::current().files_fake().is_some()
    }

    #[track_caller]
    pub fn stored() -> Vec<RecordedUpload> {
        AiManager::current().recorded_uploads()
    }

    #[track_caller]
    pub fn deleted() -> Vec<String> {
        AiManager::current().recorded_deletions()
    }

    #[track_caller]
    pub fn assert_stored(callback: impl Fn(&RecordedUpload) -> bool) {
        assert!(Self::stored().iter().any(callback), "An expected file was not stored.");
    }

    #[track_caller]
    pub fn assert_not_stored(callback: impl Fn(&RecordedUpload) -> bool) {
        assert!(!Self::stored().iter().any(callback), "An unexpected file was stored.");
    }

    #[track_caller]
    pub fn assert_nothing_stored() {
        assert!(Self::stored().is_empty(), "Unexpected files were stored.");
    }

    #[track_caller]
    pub fn assert_deleted(file_id: &str) {
        Self::assert_deleted_where(|id| id == file_id);
    }

    #[track_caller]
    pub fn assert_deleted_where(callback: impl Fn(&str) -> bool) {
        assert!(Self::deleted().iter().any(|id| callback(id)), "An expected file was not deleted.");
    }

    #[track_caller]
    pub fn assert_not_deleted(file_id: &str) {
        Self::assert_not_deleted_where(|id| id == file_id);
    }

    #[track_caller]
    pub fn assert_not_deleted_where(callback: impl Fn(&str) -> bool) {
        assert!(!Self::deleted().iter().any(|id| callback(id)), "An unexpected file was deleted.");
    }

    #[track_caller]
    pub fn assert_nothing_deleted() {
        assert!(Self::deleted().is_empty(), "Unexpected files were deleted.");
    }
}

/// A file that can be uploaded: an attachment, or an uploaded file as a document.
pub trait IntoStorableFile {
    fn into_storable(self) -> File;
}

impl IntoStorableFile for File {
    fn into_storable(self) -> File {
        self
    }
}

impl IntoStorableFile for &File {
    fn into_storable(self) -> File {
        self.clone()
    }
}

impl IntoStorableFile for &UploadedFile {
    fn into_storable(self) -> File {
        Document::from_upload(self, None)
    }
}

impl IntoStorableFile for UploadedFile {
    fn into_storable(self) -> File {
        Document::from_upload(&self, None)
    }
}

impl File {
    /// PHP's `CanBeUploadedToProvider::put()`: upload this file to a provider.
    pub fn put(&self) -> PendingFileUpload {
        Files::put(self)
    }
}

/// The provider a file operation runs on, and its file gateway or fake.
fn file_provider(manager: &AiManager, name: Option<&str>) -> Result<Arc<Provider>, Error> {
    let name = name.map_or_else(|| manager.config().default.clone(), str::to_string);
    let provider = manager.text_provider(&name)?;
    if !provider.supports_files() {
        return Err(Error::Logic(format!("Provider [{}] does not support file management.", provider.name())));
    }
    Ok(provider)
}

fn file_gateway(provider: &Provider) -> Result<Arc<dyn FileGateway>, Error> {
    crate::drivers::file_gateway(provider.driver())
        .ok_or_else(|| Error::Logic(format!("Provider [{}] does not support file management.", provider.name())))
}

/// `Files::put()`: set a name, mime type or provider, then await.
#[must_use = "a file is only stored when the upload is awaited"]
pub struct PendingFileUpload {
    file: File,
    provider: Option<String>,
}

impl PendingFileUpload {
    fn new(file: File) -> Self {
        Self { file, provider: None }
    }

    /// Store the file under this name.
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.file = self.file.named(name);
        self
    }

    pub fn mime_type(mut self, mime: impl Into<String>) -> Self {
        self.file = self.file.with_mime_type(mime);
        self
    }

    pub fn provider(mut self, provider: impl Into<String>) -> Self {
        self.provider = Some(provider.into());
        self
    }

    pub async fn store(self) -> Result<StoredFileResponse, Error> {
        if let super::FileSource::Local { path, upload: Some(_) } = &self.file.source
            && !path.is_file()
        {
            return Err(Error::invalid("The uploaded file could not be read."));
        }
        let manager = AiManager::current();
        let provider = file_provider(&manager, self.provider.as_deref())?;
        let fake = manager.files_fake();
        let content = match fake {
            Some(_) => Some(self.file.content().await?),
            None => None,
        };
        if let Some(content) = &content {
            manager.record_upload(RecordedUpload { file: self.file.clone(), content: content.clone() });
        }

        let invocation_id = crate::support::uuid();
        let attempt = async {
            match (fake, content) {
                (Some(fake), Some(content)) => Ok(fake.put(&self.file, &content)),
                _ => file_gateway(&provider)?.put_file(&provider, &self.file).await,
            }
        };
        dispatching_failure(
            StoringFile { invocation_id: invocation_id.clone(), provider: provider.clone(), file: self.file.clone() },
            attempt,
            |response| FileStored {
                invocation_id: invocation_id.clone(),
                provider: provider.clone(),
                file: self.file.clone(),
                response: response.clone(),
            },
            |failure| StoringFileFailed { invocation_id: invocation_id.clone(), provider: provider.clone(), file: self.file.clone(), failure },
        )
        .await
    }
}

impl std::future::IntoFuture for PendingFileUpload {
    type Output = Result<StoredFileResponse, Error>;
    type IntoFuture = std::pin::Pin<Box<dyn std::future::Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.store())
    }
}

enum FileOperation {
    Get(String),
    Delete(String),
}

/// `Files::get()` and `Files::delete()`: choose a provider, then await.
#[must_use = "nothing happens until the operation is awaited"]
pub struct PendingFileOperation<T> {
    operation: FileOperation,
    provider: Option<String>,
    _output: std::marker::PhantomData<fn() -> T>,
}

impl<T> PendingFileOperation<T> {
    fn new(operation: FileOperation) -> Self {
        Self { operation, provider: None, _output: std::marker::PhantomData }
    }

    pub fn provider(mut self, provider: impl Into<String>) -> Self {
        self.provider = Some(provider.into());
        self
    }
}

impl PendingFileOperation<FileResponse> {
    pub async fn send(self) -> Result<FileResponse, Error> {
        let FileOperation::Get(id) = self.operation else { unreachable!("a get operation") };
        let manager = AiManager::current();
        let provider = file_provider(&manager, self.provider.as_deref())?;
        if let Some(fake) = manager.files_fake() {
            return fake.get(&id);
        }
        file_gateway(&provider)?.get_file(&provider, &id).await
    }
}

impl PendingFileOperation<()> {
    pub async fn send(self) -> Result<(), Error> {
        let FileOperation::Delete(id) = self.operation else { unreachable!("a delete operation") };
        let manager = AiManager::current();
        let provider = file_provider(&manager, self.provider.as_deref())?;
        if manager.files_fake().is_some() {
            manager.record_deletion(id.clone());
        } else {
            file_gateway(&provider)?.delete_file(&provider, &id).await?;
        }
        dispatch(FileDeleted { invocation_id: crate::support::uuid(), provider, file_id: id }).await
    }
}

impl std::future::IntoFuture for PendingFileOperation<FileResponse> {
    type Output = Result<FileResponse, Error>;
    type IntoFuture = std::pin::Pin<Box<dyn std::future::Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.send())
    }
}

impl std::future::IntoFuture for PendingFileOperation<()> {
    type Output = Result<(), Error>;
    type IntoFuture = std::pin::Pin<Box<dyn std::future::Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.send())
    }
}

/// PHP's `PreparesStorableFiles::prepareStorableFile()`: content, mime type and name.
pub(crate) async fn prepare_storable_file(file: &File) -> Result<(Vec<u8>, String, String), Error> {
    let content = file.content().await?;
    let mime = file.resolve_mime_type().await.unwrap_or_else(|| "application/octet-stream".into());
    Ok((content, mime, file.name().unwrap_or_else(|| "file".into())))
}

/// PHP's `EncodesResourceIds::resourceId()`: an id as one URL path segment.
pub(crate) fn resource_id(id: &str) -> Result<String, Error> {
    if matches!(id, "" | "." | "..") {
        return Err(Error::invalid(format!("[{id}] is not a valid provider resource ID.")));
    }
    Ok(id
        .bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect())
}

/// Multipart form fields from nested values, as PHP flattens them (`file[display_name]`).
pub(crate) fn form_fields(prefix: Option<&str>, value: &Value, fields: &mut Vec<(String, String)>) {
    match value {
        Value::Object(map) => {
            for (key, value) in map {
                let name = prefix.map_or_else(|| key.clone(), |p| format!("{p}[{key}]"));
                form_fields(Some(&name), value, fields);
            }
        }
        Value::Array(list) => {
            for (index, value) in list.iter().enumerate() {
                let name = prefix.map_or_else(|| index.to_string(), |p| format!("{p}[{index}]"));
                form_fields(Some(&name), value, fields);
            }
        }
        Value::Null => {}
        Value::String(text) => fields.push((prefix.unwrap_or_default().to_string(), text.clone())),
        Value::Bool(flag) => fields.push((prefix.unwrap_or_default().to_string(), if *flag { "1" } else { "0" }.into())),
        Value::Number(number) => fields.push((prefix.unwrap_or_default().to_string(), number.to_string())),
    }
}

/// A provider with a file's own headers for that provider merged in.
pub(crate) fn with_file_headers(provider: &Provider, file: &File, lab: &str) -> Provider {
    let headers: Map<String, Value> = file.headers(lab);
    provider.with_headers(&headers)
}

type FileResponder = dyn Fn(&str) -> Result<FakeFileResponse, Error> + Send + Sync;

/// One fake read: content, a whole response, or a closure given the file id.
#[derive(Clone)]
pub enum FakeFileResponse {
    Content(String),
    Response(FileResponse),
    Using(Arc<FileResponder>),
}

impl FakeFileResponse {
    pub fn using<R: Into<FakeFileResponse>>(respond: impl Fn(&str) -> R + Send + Sync + 'static) -> Self {
        FakeFileResponse::Using(Arc::new(move |id| Ok(respond(id).into())))
    }

    pub fn try_using<R: Into<FakeFileResponse>>(respond: impl Fn(&str) -> Result<R, Error> + Send + Sync + 'static) -> Self {
        FakeFileResponse::Using(Arc::new(move |id| respond(id).map(Into::into)))
    }
}

impl From<&str> for FakeFileResponse {
    fn from(content: &str) -> Self {
        FakeFileResponse::Content(content.to_string())
    }
}

impl From<String> for FakeFileResponse {
    fn from(content: String) -> Self {
        FakeFileResponse::Content(content)
    }
}

impl From<FileResponse> for FakeFileResponse {
    fn from(response: FileResponse) -> Self {
        FakeFileResponse::Response(response)
    }
}

/// The reads a fake answers, in order, or one closure for every read.
#[derive(Clone)]
pub enum FakeFileResponses {
    List(Vec<FakeFileResponse>),
    Each(FakeFileResponse),
}

impl From<()> for FakeFileResponses {
    fn from(_: ()) -> Self {
        FakeFileResponses::List(Vec::new())
    }
}

impl<R: Into<FakeFileResponse>> From<Vec<R>> for FakeFileResponses {
    fn from(responses: Vec<R>) -> Self {
        FakeFileResponses::List(responses.into_iter().map(Into::into).collect())
    }
}

impl From<FakeFileResponse> for FakeFileResponses {
    fn from(response: FakeFileResponse) -> Self {
        FakeFileResponses::Each(response)
    }
}

/// PHP's `FakeFileGateway`.
pub struct FakeFileGateway {
    responses: FakeFileResponses,
    index: AtomicUsize,
    prevent_stray: AtomicBool,
}

impl FakeFileGateway {
    pub fn new(responses: FakeFileResponses) -> Self {
        Self { responses, index: AtomicUsize::new(0), prevent_stray: AtomicBool::new(false) }
    }

    pub fn prevent_stray_operations(&self) -> &Self {
        self.prevent_stray.store(true, Ordering::SeqCst);
        self
    }

    fn get(&self, file_id: &str) -> Result<FileResponse, Error> {
        let index = self.index.fetch_add(1, Ordering::SeqCst);
        let mut response = match &self.responses {
            FakeFileResponses::List(list) => list.get(index).cloned(),
            FakeFileResponses::Each(response) => Some(response.clone()),
        };
        if let Some(FakeFileResponse::Using(respond)) = &response {
            response = Some(respond(file_id)?);
        }
        match response {
            Some(FakeFileResponse::Response(response)) => Ok(response),
            Some(FakeFileResponse::Content(content)) => Ok(FileResponse::new(file_id, Some("text/plain"), Some(&content))),
            Some(FakeFileResponse::Using(_)) => Err(Error::Runtime("A fake file closure returned another closure.".into())),
            None if self.prevent_stray.load(Ordering::SeqCst) => Err(Error::Runtime("Attempted file retrieval without a fake response.".into())),
            None => Ok(FileResponse::new(file_id, Some("text/plain"), Some("fake-content"))),
        }
    }

    fn put(&self, file: &File, content: &[u8]) -> StoredFileResponse {
        StoredFileResponse::new(match file.name() {
            Some(name) => Files::fake_id(name),
            None => Files::fake_id(content),
        })
    }
}

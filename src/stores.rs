//! PHP's `Laravel\Ai\Stores` and `Store`: vector stores for file search, with fakes.
//!
//! ```ignore
//! let store = Stores::create("Knowledge Base").provider("gemini").await?;
//! let document = store.add(Document::from_path("storage/app/handbook.pdf")).await?;
//! for document in store.documents().await? { ... }
//! store.remove(&document).delete_file().await?;
//! ```

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use indexmap::IndexMap;
use laravel::http::UploadedFile;
use md5::{Digest, Md5};
use serde_json::{Map, Value};

use crate::files::uploads::{RecordedUpload, StoredFileResponse};
use crate::files::{Document, File, FileSource, Files};
use crate::manager::AiManager;
use crate::providers::Provider;
use crate::events::{
    AddingFileToStore, AddingFileToStoreFailed, CreatingStore, CreatingStoreFailed, FileAddedToStore, FileRemovedFromStore, RemovingFileFromStore,
    RemovingFileFromStoreFailed, StoreCreated, StoreDeleted, dispatch, dispatching_failure,
};
use crate::Error;

/// PHP's `StoreFileCounts`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct StoreFileCounts {
    pub completed: u64,
    pub pending: u64,
    pub failed: u64,
}

impl StoreFileCounts {
    pub fn new(completed: u64, pending: u64, failed: u64) -> Self {
        Self { completed, pending, failed }
    }
}

/// PHP's `StoreDocumentStatus`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreDocumentStatus {
    Completed,
    Pending,
    Failed,
}

/// PHP's `StoreDocument`: a document in a store, and the file it came from when known.
#[derive(Debug, Clone, PartialEq)]
pub struct StoreDocument {
    pub id: String,
    pub file_id: Option<String>,
    pub status: Option<StoreDocumentStatus>,
    pub metadata: Map<String, Value>,
}

impl StoreDocument {
    pub fn new(id: impl Into<String>) -> Self {
        Self { id: id.into(), file_id: None, status: None, metadata: Map::new() }
    }

    pub fn with_file_id(mut self, file_id: impl Into<String>) -> Self {
        self.file_id = Some(file_id.into());
        self
    }

    pub fn with_status(mut self, status: StoreDocumentStatus) -> Self {
        self.status = Some(status);
        self
    }

    pub fn with_metadata(mut self, metadata: Map<String, Value>) -> Self {
        self.metadata = metadata;
        self
    }

    pub fn completed(&self) -> bool {
        self.status == Some(StoreDocumentStatus::Completed)
    }
}

/// PHP's `AddedDocumentResponse`: the document a file became, and that file's id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddedDocumentResponse {
    pub id: String,
    pub file_id: Option<String>,
}

/// A store document to remove: its id, or an added or listed document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocumentRef {
    id: String,
    file_id: Option<String>,
}

impl From<&str> for DocumentRef {
    fn from(id: &str) -> Self {
        Self { id: id.to_string(), file_id: None }
    }
}

impl From<String> for DocumentRef {
    fn from(id: String) -> Self {
        Self { id, file_id: None }
    }
}

impl From<&String> for DocumentRef {
    fn from(id: &String) -> Self {
        id.as_str().into()
    }
}

impl From<&AddedDocumentResponse> for DocumentRef {
    fn from(document: &AddedDocumentResponse) -> Self {
        Self { id: document.id.clone(), file_id: document.file_id.clone() }
    }
}

impl From<AddedDocumentResponse> for DocumentRef {
    fn from(document: AddedDocumentResponse) -> Self {
        (&document).into()
    }
}

impl From<&StoreDocument> for DocumentRef {
    fn from(document: &StoreDocument) -> Self {
        Self { id: document.id.clone(), file_id: None }
    }
}

impl From<&File> for DocumentRef {
    /// A provider file reference (`ProviderDocument`), by its id.
    fn from(file: &File) -> Self {
        Self { id: file.id().unwrap_or_default().to_string(), file_id: None }
    }
}

impl From<File> for DocumentRef {
    fn from(file: File) -> Self {
        (&file).into()
    }
}

/// A file to add to a store: one to upload first, or the id of one the provider holds.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum StoreFile {
    Upload(File),
    Id(String),
}

impl From<File> for StoreFile {
    fn from(file: File) -> Self {
        match &file.source {
            FileSource::Provider(id) => StoreFile::Id(id.clone()),
            _ => StoreFile::Upload(file),
        }
    }
}

impl From<&File> for StoreFile {
    fn from(file: &File) -> Self {
        file.clone().into()
    }
}

impl From<&str> for StoreFile {
    fn from(id: &str) -> Self {
        StoreFile::Id(id.to_string())
    }
}

impl From<String> for StoreFile {
    fn from(id: String) -> Self {
        StoreFile::Id(id)
    }
}

impl From<&StoredFileResponse> for StoreFile {
    fn from(file: &StoredFileResponse) -> Self {
        StoreFile::Id(file.id.clone())
    }
}

impl From<&UploadedFile> for StoreFile {
    fn from(upload: &UploadedFile) -> Self {
        StoreFile::Upload(Document::from_upload(upload, None))
    }
}

/// A file given to `Store::add()` while stores were faked: an id, or the file uploaded for it.
#[derive(Debug, Clone)]
#[allow(clippy::large_enum_variant)]
pub enum AddedFile {
    Id(String),
    Upload(RecordedUpload),
}

impl AddedFile {
    /// The id given, or the uploaded file's name.
    pub fn id(&self) -> Option<&str> {
        match self {
            AddedFile::Id(id) => Some(id),
            AddedFile::Upload(_) => None,
        }
    }

    pub fn upload(&self) -> Option<&RecordedUpload> {
        match self {
            AddedFile::Upload(upload) => Some(upload),
            AddedFile::Id(_) => None,
        }
    }
}

/// A recorded `Store::add()`.
#[derive(Debug, Clone)]
pub struct StoreFileAddition {
    pub store_id: String,
    pub file_id: String,
    pub file: AddedFile,
}

/// A recorded `Stores::create()`.
#[derive(Debug, Clone, PartialEq)]
pub struct StoreCreation {
    pub name: String,
    pub description: Option<String>,
    pub file_ids: Vec<String>,
    pub expires_when_idle_for: Option<Duration>,
}

/// PHP's `StoreGateway`.
#[async_trait::async_trait]
pub trait StoreGateway: Send + Sync {
    async fn get_store(&self, provider: &Arc<Provider>, store_id: &str) -> Result<Store, Error>;

    async fn create_store(
        &self,
        provider: &Arc<Provider>,
        name: &str,
        description: Option<&str>,
        file_ids: &[String],
        expires_when_idle_for: Option<Duration>,
    ) -> Result<Store, Error>;

    /// Add a file the provider holds, returning the document id.
    async fn add_file(&self, provider: &Provider, store_id: &str, file_id: &str, metadata: &Map<String, Value>) -> Result<String, Error>;

    async fn list_files(&self, provider: &Provider, store_id: &str) -> Result<Vec<StoreDocument>, Error> {
        let _ = store_id;
        Err(Error::Logic(format!("Provider [{}] does not support listing store files.", provider.name())))
    }

    async fn remove_file(&self, provider: &Provider, store_id: &str, document_id: &str) -> Result<bool, Error>;

    async fn delete_store(&self, provider: &Provider, store_id: &str) -> Result<bool, Error>;
}

/// The store gateway for a provider: the fake when stores are faked.
pub(crate) fn gateway(manager: &AiManager, provider: &Provider) -> Result<Arc<dyn StoreGateway>, Error> {
    if let Some(fake) = manager.stores_fake() {
        return Ok(fake);
    }
    crate::drivers::store_gateway(provider.driver())
        .ok_or_else(|| Error::Logic(format!("Provider [{}] does not support vector stores.", provider.name())))
}

fn store_provider(manager: &AiManager, name: Option<&str>) -> Result<Arc<Provider>, Error> {
    let name = name.map_or_else(|| manager.config().default.clone(), str::to_string);
    let provider = manager.text_provider(&name)?;
    if !provider.supports_stores() {
        return Err(Error::Logic(format!("Provider [{}] does not support vector stores.", provider.name())));
    }
    Ok(provider)
}

/// PHP's `Store`: a vector store on a provider.
#[derive(Debug, Clone)]
pub struct Store {
    provider: Arc<Provider>,
    pub id: String,
    pub name: Option<String>,
    pub file_counts: StoreFileCounts,
    pub ready: bool,
}

impl Store {
    pub fn new(provider: Arc<Provider>, id: impl Into<String>, name: Option<&str>, file_counts: StoreFileCounts, ready: bool) -> Self {
        Self { provider, id: id.into(), name: name.map(str::to_string), file_counts, ready }
    }

    pub fn provider(&self) -> &Provider {
        &self.provider
    }

    /// Add a file, uploading it first when the provider does not hold it yet.
    pub async fn add(&self, file: impl Into<StoreFile>) -> Result<AddedDocumentResponse, Error> {
        self.add_with_metadata(file, Map::new()).await
    }

    pub async fn add_with_metadata(&self, file: impl Into<StoreFile>, metadata: Map<String, Value>) -> Result<AddedDocumentResponse, Error> {
        let manager = AiManager::current();
        let (file_id, added) = match file.into() {
            StoreFile::Id(id) => (id.clone(), AddedFile::Id(id)),
            StoreFile::Upload(file) => {
                let stored = Files::put(&file).provider(self.provider.name()).await?;
                let content = file.content().await.unwrap_or_default();
                (stored.id, AddedFile::Upload(RecordedUpload { file, content }))
            }
        };
        if manager.stores_fake().is_some() {
            manager.record_store_addition(StoreFileAddition { store_id: self.id.clone(), file_id: file_id.clone(), file: added });
        }
        let invocation_id = crate::support::uuid();
        let id = dispatching_failure(
            AddingFileToStore { invocation_id: invocation_id.clone(), provider: self.provider.clone(), store_id: self.id.clone(), file_id: file_id.clone() },
            async { gateway(&manager, &self.provider)?.add_file(&self.provider, &self.id, &file_id, &metadata).await },
            |document_id| FileAddedToStore {
                invocation_id: invocation_id.clone(),
                provider: self.provider.clone(),
                store_id: self.id.clone(),
                file_id: file_id.clone(),
                document_id: document_id.clone(),
            },
            |failure| AddingFileToStoreFailed {
                invocation_id: invocation_id.clone(),
                provider: self.provider.clone(),
                store_id: self.id.clone(),
                file_id: file_id.clone(),
                failure,
            },
        )
        .await?;
        Ok(AddedDocumentResponse { id, file_id: Some(file_id) })
    }

    /// The store's documents, read when awaited.
    pub fn documents(&self) -> impl std::future::Future<Output = Result<Vec<StoreDocument>, Error>> + Send + 'static {
        let provider = self.provider.clone();
        let id = self.id.clone();
        async move {
            let manager = AiManager::current();
            let gateway = gateway(&manager, &provider)
                .map_err(|_| Error::Logic(format!("Provider [{}] does not support listing store files.", provider.name())))?;
            gateway.list_files(&provider, &id).await
        }
    }

    /// Remove a document from the store, keeping the file it came from.
    pub async fn remove(&self, document: impl Into<DocumentRef>) -> Result<bool, Error> {
        self.remove_document(document.into(), false).await
    }

    /// Remove a document, then delete the file it came from.
    pub async fn remove_and_delete_file(&self, document: impl Into<DocumentRef>) -> Result<bool, Error> {
        self.remove_document(document.into(), true).await
    }

    async fn remove_document(&self, document: DocumentRef, delete_file: bool) -> Result<bool, Error> {
        let manager = AiManager::current();
        if manager.stores_fake().is_some() {
            manager.record_store_removal(self.id.clone(), document.id.clone());
        }
        let invocation_id = crate::support::uuid();
        let removing = |invocation_id: &str| RemovingFileFromStore {
            invocation_id: invocation_id.into(),
            provider: self.provider.clone(),
            store_id: self.id.clone(),
            document_id: document.id.clone(),
        };
        let removed = dispatching_failure(
            removing(&invocation_id),
            async { gateway(&manager, &self.provider)?.remove_file(&self.provider, &self.id, &document.id).await },
            |_| {
                let RemovingFileFromStore { invocation_id, provider, store_id, document_id } = removing(&invocation_id);
                FileRemovedFromStore { invocation_id, provider, store_id, document_id }
            },
            |failure| {
                let RemovingFileFromStore { invocation_id, provider, store_id, document_id } = removing(&invocation_id);
                RemovingFileFromStoreFailed { invocation_id, provider, store_id, document_id, failure }
            },
        )
        .await?;
        if delete_file && removed {
            let file_id = document.file_id.unwrap_or(document.id);
            Files::delete(file_id).provider(self.provider.name()).await?;
        }
        Ok(removed)
    }

    pub async fn refresh(&self) -> Result<Store, Error> {
        let manager = AiManager::current();
        gateway(&manager, &self.provider)?.get_store(&self.provider, &self.id).await
    }

    pub async fn delete(&self) -> Result<bool, Error> {
        delete_store(&self.provider, &self.id).await
    }

    fn expected_file_id(file_id: &str) -> String {
        if file_id.starts_with("fake_file_") { file_id.to_string() } else { Files::fake_id(file_id) }
    }

    /// Assert a file with this id, or this name before faking, was added to the store.
    #[track_caller]
    pub fn assert_added(&self, file_id: &str) -> &Self {
        let expected = Self::expected_file_id(file_id);
        self.assert_added_where(|file| file.id() == Some(expected.as_str()))
    }

    #[track_caller]
    pub fn assert_added_where(&self, callback: impl Fn(&AddedFile) -> bool) -> &Self {
        let added = AiManager::current().recorded_store_additions().iter().any(|a| a.store_id == self.id && callback(&a.file));
        assert!(added, "An expected file addition was not recorded.");
        self
    }

    #[track_caller]
    pub fn assert_not_added(&self, file_id: &str) -> &Self {
        let expected = Self::expected_file_id(file_id);
        self.assert_not_added_where(|file| file.id() == Some(expected.as_str()))
    }

    #[track_caller]
    pub fn assert_not_added_where(&self, callback: impl Fn(&AddedFile) -> bool) -> &Self {
        let added = AiManager::current().recorded_store_additions().iter().any(|a| a.store_id == self.id && callback(&a.file));
        assert!(!added, "An unexpected file addition was recorded.");
        self
    }

    #[track_caller]
    pub fn assert_removed(&self, document_id: &str) -> &Self {
        let expected = Self::expected_file_id(document_id);
        self.assert_removed_where(|id| id == expected)
    }

    #[track_caller]
    pub fn assert_removed_where(&self, callback: impl Fn(&str) -> bool) -> &Self {
        let removed = AiManager::current().recorded_store_removals().iter().any(|(store, id)| *store == self.id && callback(id));
        assert!(removed, "An expected file removal was not recorded.");
        self
    }

    #[track_caller]
    pub fn assert_not_removed(&self, document_id: &str) -> &Self {
        let expected = Self::expected_file_id(document_id);
        self.assert_not_removed_where(|id| id == expected)
    }

    #[track_caller]
    pub fn assert_not_removed_where(&self, callback: impl Fn(&str) -> bool) -> &Self {
        let removed = AiManager::current().recorded_store_removals().iter().any(|(store, id)| *store == self.id && callback(id));
        assert!(!removed, "An unexpected file removal was recorded.");
        self
    }
}

async fn delete_store(provider: &Arc<Provider>, store_id: &str) -> Result<bool, Error> {
    let manager = AiManager::current();
    if manager.stores_fake().is_some() {
        manager.record_store_deletion(store_id.to_string());
    }
    let deleted = gateway(&manager, provider)?.delete_store(provider, store_id).await?;
    dispatch(StoreDeleted { invocation_id: crate::support::uuid(), provider: provider.clone(), store_id: store_id.to_string() }).await?;
    Ok(deleted)
}

/// PHP's `Stores` facade.
pub struct Stores;

impl Stores {
    pub fn get(store_id: impl Into<String>) -> PendingStoreGet {
        PendingStoreGet { id: store_id.into(), provider: None }
    }

    pub fn create(name: impl Into<String>) -> PendingStoreCreation {
        PendingStoreCreation {
            creation: StoreCreation { name: name.into(), description: None, file_ids: Vec::new(), expires_when_idle_for: None },
            provider: None,
        }
    }

    pub fn delete(store_id: impl Into<String>) -> PendingStoreDeletion {
        PendingStoreDeletion { id: store_id.into(), provider: None }
    }

    /// Fake stores, and files too, as PHP's `Stores::fake()` does by default.
    #[track_caller]
    pub fn fake(responses: impl Into<FakeStoreResponses>) -> Arc<FakeStoreGateway> {
        Files::fake(());
        Self::fake_without_files(responses)
    }

    /// PHP's `Stores::fake(files: false)`.
    #[track_caller]
    pub fn fake_without_files(responses: impl Into<FakeStoreResponses>) -> Arc<FakeStoreGateway> {
        AiManager::current().fake_stores(FakeStoreGateway::new(responses.into()))
    }

    /// The id a fake gives a created store.
    pub fn fake_id(name: impl AsRef<[u8]>) -> String {
        let digest = Md5::digest(name.as_ref());
        format!("fake_store_{}", digest.iter().map(|b| format!("{b:02x}")).collect::<String>())
    }

    #[track_caller]
    pub fn is_faked() -> bool {
        AiManager::current().stores_fake().is_some()
    }

    #[track_caller]
    pub fn assert_created(name: &str) {
        Self::assert_created_where(|creation| creation.name == name);
    }

    #[track_caller]
    pub fn assert_created_where(callback: impl Fn(&StoreCreation) -> bool) {
        assert!(AiManager::current().recorded_store_creations().iter().any(callback), "An expected store creation was not recorded.");
    }

    #[track_caller]
    pub fn assert_not_created(name: &str) {
        Self::assert_not_created_where(|creation| creation.name == name);
    }

    #[track_caller]
    pub fn assert_not_created_where(callback: impl Fn(&StoreCreation) -> bool) {
        assert!(!AiManager::current().recorded_store_creations().iter().any(callback), "An unexpected store creation was recorded.");
    }

    #[track_caller]
    pub fn assert_nothing_created() {
        assert!(AiManager::current().recorded_store_creations().is_empty(), "Unexpected store creations were recorded.");
    }

    #[track_caller]
    pub fn assert_deleted(store_id: &str) {
        Self::assert_deleted_where(|id| id == store_id);
    }

    #[track_caller]
    pub fn assert_deleted_where(callback: impl Fn(&str) -> bool) {
        assert!(AiManager::current().recorded_store_deletions().iter().any(|id| callback(id)), "An expected store deletion was not recorded.");
    }

    #[track_caller]
    pub fn assert_not_deleted(store_id: &str) {
        Self::assert_not_deleted_where(|id| id == store_id);
    }

    #[track_caller]
    pub fn assert_not_deleted_where(callback: impl Fn(&str) -> bool) {
        assert!(!AiManager::current().recorded_store_deletions().iter().any(|id| callback(id)), "An unexpected store deletion was recorded.");
    }

    #[track_caller]
    pub fn assert_nothing_deleted() {
        assert!(AiManager::current().recorded_store_deletions().is_empty(), "Unexpected store deletions were recorded.");
    }
}

macro_rules! into_future {
    ($ty:ty, $output:ty, $method:ident) => {
        impl std::future::IntoFuture for $ty {
            type Output = Result<$output, Error>;
            type IntoFuture = std::pin::Pin<Box<dyn std::future::Future<Output = Self::Output> + Send>>;

            fn into_future(self) -> Self::IntoFuture {
                Box::pin(self.$method())
            }
        }
    };
}

/// `Stores::get()`.
#[must_use = "nothing happens until the request is awaited"]
pub struct PendingStoreGet {
    id: String,
    provider: Option<String>,
}

impl PendingStoreGet {
    pub fn provider(mut self, provider: impl Into<String>) -> Self {
        self.provider = Some(provider.into());
        self
    }

    pub async fn send(self) -> Result<Store, Error> {
        let manager = AiManager::current();
        let provider = store_provider(&manager, self.provider.as_deref())?;
        gateway(&manager, &provider)?.get_store(&provider, &self.id).await
    }
}

into_future!(PendingStoreGet, Store, send);

/// `Stores::create()`.
#[must_use = "a store is only created when the request is awaited"]
pub struct PendingStoreCreation {
    creation: StoreCreation,
    provider: Option<String>,
}

impl PendingStoreCreation {
    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.creation.description = Some(description.into());
        self
    }

    /// Files the provider holds, added once the store exists.
    pub fn file_ids(mut self, file_ids: impl IntoIterator<Item = impl Into<String>>) -> Self {
        self.creation.file_ids = file_ids.into_iter().map(Into::into).collect();
        self
    }

    pub fn expires_when_idle_for(mut self, duration: Duration) -> Self {
        self.creation.expires_when_idle_for = Some(duration);
        self
    }

    pub fn provider(mut self, provider: impl Into<String>) -> Self {
        self.provider = Some(provider.into());
        self
    }

    pub async fn send(self) -> Result<Store, Error> {
        let manager = AiManager::current();
        let provider = store_provider(&manager, self.provider.as_deref())?;
        if manager.stores_fake().is_some() {
            manager.record_store_creation(self.creation.clone());
        }
        let StoreCreation { name, description, file_ids, expires_when_idle_for } = self.creation;
        let invocation_id = crate::support::uuid();
        dispatching_failure(
            CreatingStore {
                invocation_id: invocation_id.clone(),
                provider: provider.clone(),
                name: name.clone(),
                description: description.clone(),
                file_ids: file_ids.clone(),
                expires_when_idle_for,
            },
            async { gateway(&manager, &provider)?.create_store(&provider, &name, description.as_deref(), &file_ids, expires_when_idle_for).await },
            |store| StoreCreated {
                invocation_id: invocation_id.clone(),
                provider: provider.clone(),
                name: name.clone(),
                description: description.clone(),
                file_ids: file_ids.clone(),
                expires_when_idle_for,
                store: store.clone(),
            },
            |failure| CreatingStoreFailed {
                invocation_id: invocation_id.clone(),
                provider: provider.clone(),
                name: name.clone(),
                description: description.clone(),
                file_ids: file_ids.clone(),
                expires_when_idle_for,
                failure,
            },
        )
        .await
    }
}

into_future!(PendingStoreCreation, Store, send);

/// `Stores::delete()`.
#[must_use = "a store is only deleted when the request is awaited"]
pub struct PendingStoreDeletion {
    id: String,
    provider: Option<String>,
}

impl PendingStoreDeletion {
    pub fn provider(mut self, provider: impl Into<String>) -> Self {
        self.provider = Some(provider.into());
        self
    }

    pub async fn send(self) -> Result<bool, Error> {
        let manager = AiManager::current();
        let provider = store_provider(&manager, self.provider.as_deref())?;
        delete_store(&provider, &self.id).await
    }
}

into_future!(PendingStoreDeletion, bool, send);

type StoreResponder = dyn Fn(&str) -> Result<FakeStoreResponse, Error> + Send + Sync;

/// One fake read: a store name, a whole store, or a closure given the store id.
#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
pub enum FakeStoreResponse {
    Name(String),
    Store(Store),
    Using(Arc<StoreResponder>),
}

impl FakeStoreResponse {
    pub fn using<R: Into<FakeStoreResponse>>(respond: impl Fn(&str) -> R + Send + Sync + 'static) -> Self {
        FakeStoreResponse::Using(Arc::new(move |id| Ok(respond(id).into())))
    }
}

impl From<&str> for FakeStoreResponse {
    fn from(name: &str) -> Self {
        FakeStoreResponse::Name(name.to_string())
    }
}

impl From<String> for FakeStoreResponse {
    fn from(name: String) -> Self {
        FakeStoreResponse::Name(name)
    }
}

impl From<Store> for FakeStoreResponse {
    fn from(store: Store) -> Self {
        FakeStoreResponse::Store(store)
    }
}

/// The reads a fake answers, in order, or one closure for every read.
#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
pub enum FakeStoreResponses {
    List(Vec<FakeStoreResponse>),
    Each(FakeStoreResponse),
}

impl From<()> for FakeStoreResponses {
    fn from(_: ()) -> Self {
        FakeStoreResponses::List(Vec::new())
    }
}

impl<R: Into<FakeStoreResponse>> From<Vec<R>> for FakeStoreResponses {
    fn from(responses: Vec<R>) -> Self {
        FakeStoreResponses::List(responses.into_iter().map(Into::into).collect())
    }
}

impl From<FakeStoreResponse> for FakeStoreResponses {
    fn from(response: FakeStoreResponse) -> Self {
        FakeStoreResponses::Each(response)
    }
}

/// A document to seed a fake store with: an id, or a whole document.
pub enum SeedDocument {
    Id(String),
    Document(StoreDocument),
}

impl From<&str> for SeedDocument {
    fn from(id: &str) -> Self {
        SeedDocument::Id(id.to_string())
    }
}

impl From<StoreDocument> for SeedDocument {
    fn from(document: StoreDocument) -> Self {
        SeedDocument::Document(document)
    }
}

/// PHP's `FakeStoreGateway`, which keeps the documents added to each store.
pub struct FakeStoreGateway {
    responses: FakeStoreResponses,
    index: AtomicUsize,
    prevent_stray: AtomicBool,
    documents: Mutex<HashMap<String, IndexMap<String, StoreDocument>>>,
}

impl FakeStoreGateway {
    pub fn new(responses: FakeStoreResponses) -> Self {
        Self { responses, index: AtomicUsize::new(0), prevent_stray: AtomicBool::new(false), documents: Mutex::default() }
    }

    pub fn prevent_stray_operations(&self) -> &Self {
        self.prevent_stray.store(true, Ordering::SeqCst);
        self
    }

    /// Seed a store with documents.
    pub fn with_documents(&self, store_id: &str, documents: impl IntoIterator<Item = impl Into<SeedDocument>>) -> &Self {
        let mut stores = self.documents.lock().unwrap();
        let store = stores.entry(store_id.to_string()).or_default();
        for document in documents {
            let document = match document.into() {
                SeedDocument::Id(id) => StoreDocument::new(&id).with_file_id(&id).with_status(StoreDocumentStatus::Completed),
                SeedDocument::Document(document) => document,
            };
            store.insert(document.id.clone(), document);
        }
        self
    }

    fn fake_store(provider: &Arc<Provider>, id: &str, name: &str) -> Store {
        Store::new(provider.clone(), id, Some(name), StoreFileCounts::default(), true)
    }
}

#[async_trait::async_trait]
impl StoreGateway for FakeStoreGateway {
    async fn get_store(&self, provider: &Arc<Provider>, store_id: &str) -> Result<Store, Error> {
        let index = self.index.fetch_add(1, Ordering::SeqCst);
        let mut response = match &self.responses {
            FakeStoreResponses::List(list) => list.get(index).cloned(),
            FakeStoreResponses::Each(response) => Some(response.clone()),
        };
        if let Some(FakeStoreResponse::Using(respond)) = &response {
            response = Some(respond(store_id)?);
        }
        match response {
            Some(FakeStoreResponse::Store(store)) => Ok(store),
            Some(FakeStoreResponse::Name(name)) => Ok(Self::fake_store(provider, store_id, &name)),
            Some(FakeStoreResponse::Using(_)) => Err(Error::Runtime("A fake store closure returned another closure.".into())),
            None if self.prevent_stray.load(Ordering::SeqCst) => Err(Error::Runtime("Attempted store retrieval without a fake response.".into())),
            None => Ok(Self::fake_store(provider, store_id, "fake-store")),
        }
    }

    async fn create_store(
        &self,
        provider: &Arc<Provider>,
        name: &str,
        _description: Option<&str>,
        _file_ids: &[String],
        _expires_when_idle_for: Option<Duration>,
    ) -> Result<Store, Error> {
        Ok(Self::fake_store(provider, &Stores::fake_id(name), name))
    }

    async fn add_file(&self, _provider: &Provider, store_id: &str, file_id: &str, metadata: &Map<String, Value>) -> Result<String, Error> {
        let document = StoreDocument::new(file_id).with_file_id(file_id).with_status(StoreDocumentStatus::Completed).with_metadata(metadata.clone());
        self.documents.lock().unwrap().entry(store_id.to_string()).or_default().insert(file_id.to_string(), document);
        Ok(file_id.to_string())
    }

    async fn list_files(&self, _provider: &Provider, store_id: &str) -> Result<Vec<StoreDocument>, Error> {
        Ok(self.documents.lock().unwrap().get(store_id).map(|docs| docs.values().cloned().collect()).unwrap_or_default())
    }

    async fn remove_file(&self, _provider: &Provider, store_id: &str, document_id: &str) -> Result<bool, Error> {
        if let Some(documents) = self.documents.lock().unwrap().get_mut(store_id) {
            documents.shift_remove(document_id);
        }
        Ok(true)
    }

    async fn delete_store(&self, _provider: &Provider, store_id: &str) -> Result<bool, Error> {
        self.documents.lock().unwrap().remove(store_id);
        Ok(true)
    }
}

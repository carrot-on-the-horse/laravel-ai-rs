//! File attachments (PHP's `Laravel\Ai\Files`).
//!
//! PHP has a class per kind and source (`LocalImage`, `Base64Document`, ...). Here a [`File`] is
//! a [`FileKind`] plus a [`FileSource`], built with the same named constructors:
//! `Document::from_string(..)`, `Image::from_path(..)`, `Audio::from_url(..)`, and so on.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel::http::UploadedFile;
use serde_json::{Map, Value, json};

use crate::Error;

pub mod untrusted_url;
pub mod uploads;
pub use uploads::{FakeFileGateway, FakeFileResponse, FakeFileResponses, FileGateway, FileResponse, Files, RecordedUpload, StoredFileResponse};
pub use crate::provider_options::ProviderScoped;
use crate::provider_options::object;

/// PHP's name for a file passed as a prompt attachment.
pub type Attachment = File;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FileKind {
    Image,
    Document,
    Audio,
    Video,
}

impl FileKind {
    fn as_str(self) -> &'static str {
        match self {
            FileKind::Image => "image",
            FileKind::Document => "document",
            FileKind::Audio => "audio",
            FileKind::Video => "video",
        }
    }

    fn label(self) -> &'static str {
        match self {
            FileKind::Image => "Image",
            FileKind::Document => "Document",
            FileKind::Audio => "Audio",
            FileKind::Video => "Video",
        }
    }
}

/// Where a file's bytes come from.
#[derive(Clone)]
pub enum FileSource {
    /// Base64-encoded content (`Base64Image`, `Base64Document`, ...).
    Base64(String),
    /// A file on the local filesystem (`LocalImage`, ...). An upload keeps its temporary file alive.
    Local { path: PathBuf, upload: Option<UploadedFile> },
    /// A file on a storage disk (`StoredImage`, ...); `None` is the default disk.
    Stored { path: String, disk: Option<String> },
    /// A file at a URL (`RemoteImage`, ...).
    Remote(String),
    /// A file already uploaded to the provider (`ProviderImage`, `ProviderDocument`).
    Provider(String),
    /// An S3 location reference (`S3Document`).
    S3 { url: String, bucket_owner: Option<String> },
}

impl fmt::Debug for FileSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FileSource::Base64(data) => f.debug_tuple("Base64").field(&format_args!("{} bytes", data.len())).finish(),
            FileSource::Local { path, .. } => f.debug_struct("Local").field("path", path).finish(),
            FileSource::Stored { path, disk } => f.debug_struct("Stored").field("path", path).field("disk", disk).finish(),
            FileSource::Remote(url) => f.debug_tuple("Remote").field(url).finish(),
            FileSource::Provider(id) => f.debug_tuple("Provider").field(id).finish(),
            FileSource::S3 { url, bucket_owner } => f.debug_struct("S3").field("url", url).field("bucket_owner", bucket_owner).finish(),
        }
    }
}

impl PartialEq for FileSource {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (FileSource::Base64(a), FileSource::Base64(b)) => a == b,
            (FileSource::Local { path: a, .. }, FileSource::Local { path: b, .. }) => a == b,
            (FileSource::Stored { path: a, disk: x }, FileSource::Stored { path: b, disk: y }) => a == b && x == y,
            (FileSource::Remote(a), FileSource::Remote(b)) => a == b,
            (FileSource::Provider(a), FileSource::Provider(b)) => a == b,
            (FileSource::S3 { url: a, bucket_owner: x }, FileSource::S3 { url: b, bucket_owner: y }) => a == b && x == y,
            _ => false,
        }
    }
}


/// A file attachment: an image, document, audio clip or video, from one [`FileSource`].
#[derive(Debug, Clone)]
pub struct File {
    pub kind: FileKind,
    pub source: FileSource,
    name: Option<String>,
    mime: Option<String>,
    headers: ProviderScoped,
    provider_options: ProviderScoped,
    /// A remote file's response, fetched at most once (PHP's `HasRemoteContent::$response`).
    remote: Arc<Mutex<Option<untrusted_url::RemoteContent>>>,
}

impl PartialEq for File {
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind && self.source == other.source && self.name == other.name && self.mime == other.mime
    }
}

impl File {
    pub fn new(kind: FileKind, source: FileSource) -> Self {
        Self { kind, source, name: None, mime: None, headers: ProviderScoped::None, provider_options: ProviderScoped::None, remote: Arc::default() }
    }

    /// PHP's `as($name)`: the file name sent to providers.
    pub fn named(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    pub fn with_mime_type(mut self, mime: impl Into<String>) -> Self {
        self.mime = Some(mime.into());
        self
    }

    fn with_mime(mut self, mime: Option<String>) -> Self {
        self.mime = mime;
        self
    }

    /// Extra fields merged into the provider's content part for this file.
    pub fn with_provider_options(mut self, options: Value) -> Self {
        self.provider_options = ProviderScoped::Fixed(object(options));
        self
    }

    /// Provider options resolved per provider; the closure gets the provider's driver name.
    pub fn with_provider_options_using(mut self, resolve: impl Fn(&str) -> Value + Send + Sync + 'static) -> Self {
        self.provider_options = ProviderScoped::Resolved(Arc::new(move |provider| object(resolve(provider))));
        self
    }

    pub fn with_headers(mut self, headers: Value) -> Self {
        self.headers = ProviderScoped::Fixed(object(headers));
        self
    }

    pub fn with_headers_using(mut self, resolve: impl Fn(&str) -> Value + Send + Sync + 'static) -> Self {
        self.headers = ProviderScoped::Resolved(Arc::new(move |provider| object(resolve(provider))));
        self
    }

    pub fn provider_options(&self, provider: &str) -> Map<String, Value> {
        self.provider_options.resolve(provider)
    }

    pub fn headers(&self, provider: &str) -> Map<String, Value> {
        self.headers.resolve(provider)
    }

    /// The name set with [`named`](Self::named), else one derived from the path or URL.
    pub fn name(&self) -> Option<String> {
        if self.name.is_some() {
            return self.name.clone();
        }
        match &self.source {
            FileSource::Local { path, .. } => Some(basename(&path.to_string_lossy())),
            FileSource::Stored { path, .. } => Some(basename(path)),
            FileSource::Remote(url) | FileSource::S3 { url, .. } => Some(basename(url_path(url))),
            _ => None,
        }
    }

    /// PHP's constructor checks: a path, URL or base64 content must not be blank.
    pub fn validate(&self) -> Result<(), Error> {
        let kind = self.kind.as_str();
        let message = match &self.source {
            FileSource::Base64(data) if data.trim().is_empty() => format!("Base64 {kind} content cannot be empty."),
            FileSource::Local { path, .. } if path.to_string_lossy().trim().is_empty() => format!("{} file path cannot be empty.", self.kind.label()),
            FileSource::Stored { path, .. } if path.trim().is_empty() => format!("{} file path cannot be empty.", self.kind.label()),
            FileSource::Remote(url) if url.trim().is_empty() => format!("Remote {kind} URL cannot be empty."),
            _ => return Ok(()),
        };
        Err(Error::invalid(message))
    }

    /// The mime type that was set explicitly, without detecting one.
    pub fn declared_mime_type(&self) -> Option<&str> {
        self.mime.as_deref()
    }

    /// The declared mime type, else one detected from a local file (PHP's `mimeType()`).
    pub fn mime_type(&self) -> Option<String> {
        if self.mime.is_some() {
            return self.mime.clone();
        }
        match &self.source {
            FileSource::Local { path, .. } => detect_mime(path),
            _ => None,
        }
    }

    /// Like [`mime_type`](Self::mime_type), and also asks the storage disk for stored files.
    pub async fn resolve_mime_type(&self) -> Option<String> {
        if let Some(mime) = self.mime_type() {
            return Some(mime);
        }
        match &self.source {
            FileSource::Stored { path, disk } => storage_disk(disk.as_deref()).ok()?.mime_type(path).await.ok().flatten(),
            FileSource::Remote(_) => {
                let content_type = self.remote_content().await.ok()?.content_type?;
                let mime = content_type.split(';').next().unwrap_or_default().trim().to_string();
                (!mime.is_empty()).then_some(mime)
            }
            _ => None,
        }
    }

    /// The provider's id for this file, when it is a provider reference.
    pub fn id(&self) -> Option<&str> {
        match &self.source {
            FileSource::Provider(id) => Some(id),
            _ => None,
        }
    }

    /// The file's bytes (PHP's `content()`).
    pub async fn content(&self) -> Result<Vec<u8>, Error> {
        match &self.source {
            FileSource::Base64(data) => {
                STANDARD.decode(data.trim()).map_err(|e| Error::invalid(format!("Invalid base64 file content: {e}")))
            }
            FileSource::Local { path, .. } => std::fs::read(path)
                .map_err(|_| Error::Runtime(format!("File does not exist at path [{}]", path.display()))),
            FileSource::Stored { path, disk } => {
                let name = disk.clone().unwrap_or_else(default_disk_name);
                let bytes = storage_disk(disk.as_deref())?
                    .get(path)
                    .await
                    .map_err(|_| Error::Runtime(format!("File [{path}] does not exist on disk [{name}].")))?;
                Ok(bytes.to_vec())
            }
            FileSource::Remote(_) => Ok(self.remote_content().await?.body),
            FileSource::Provider(_) => Err(Error::invalid(format!(
                "Provider{} cannot be read directly. It is a reference to a file stored on an external provider.",
                self.kind.label()
            ))),
            FileSource::S3 { .. } => Err(Error::invalid(
                "S3Document cannot be read directly. It is only supported by providers that accept S3 location references. Use StoredDocument or RemoteDocument instead if you need to send the file contents inline.",
            )),
        }
    }

    /// A remote file's response, fetched through [`untrusted_url::fetch`] once and then reused.
    async fn remote_content(&self) -> Result<untrusted_url::RemoteContent, Error> {
        let FileSource::Remote(url) = &self.source else {
            return Err(Error::Logic("Only a remote file has a remote response.".into()));
        };
        if let Some(content) = self.remote.lock().unwrap_or_else(|e| e.into_inner()).clone() {
            return Ok(content);
        }
        let content = untrusted_url::fetch(url).await?;
        *self.remote.lock().unwrap_or_else(|e| e.into_inner()) = Some(content.clone());
        Ok(content)
    }

    /// The file's content, base64-encoded.
    pub async fn base64(&self) -> Result<String, Error> {
        match &self.source {
            FileSource::Base64(data) => Ok(data.clone()),
            _ => Ok(STANDARD.encode(self.content().await?)),
        }
    }

    /// PHP's `toArray()`. Never reads the file or makes a request.
    pub fn to_value(&self) -> Value {
        let kind = self.kind.as_str();
        let name = self.name();
        match &self.source {
            FileSource::Base64(data) => json!({"type": format!("base64-{kind}"), "name": name, "base64": data, "mime": self.mime}),
            FileSource::Local { path, .. } => {
                json!({"type": format!("local-{kind}"), "name": name, "path": path.to_string_lossy(), "mime": self.mime})
            }
            FileSource::Stored { path, disk } => json!({
                "type": format!("stored-{kind}"),
                "name": name,
                "path": path,
                "disk": disk.clone().unwrap_or_else(default_disk_name),
            }),
            FileSource::Remote(url) => json!({"type": format!("remote-{kind}"), "name": name, "url": url, "mime": self.mime}),
            FileSource::Provider(id) => json!({"type": format!("provider-{kind}"), "id": id, "name": name}),
            FileSource::S3 { url, bucket_owner } => {
                json!({"type": "s3-document", "name": name, "url": url, "bucket_owner": bucket_owner, "mime": self.mime})
            }
        }
    }

    /// PHP's `File::fromArray()`: `Ok(None)` for an unknown or missing type.
    pub fn from_value(data: &Value) -> Result<Option<File>, Error> {
        let Some(ty) = data.get("type").and_then(Value::as_str) else {
            return Ok(None);
        };
        let Some((source, kind)) = ty.split_once('-') else {
            return Ok(None);
        };
        let kind = match kind {
            "image" => FileKind::Image,
            "document" => FileKind::Document,
            "audio" => FileKind::Audio,
            "video" => FileKind::Video,
            _ => return Ok(None),
        };
        let string = |key: &str| -> Result<String, Error> {
            data.get(key).and_then(Value::as_str).map(str::to_string).ok_or_else(|| {
                Error::invalid(format!("Cannot reconstruct [{ty}] attachment because [{key}] is missing or invalid."))
            })
        };
        let optional = |key: &str| data.get(key).and_then(Value::as_str).map(str::to_string);
        let provider_kinds = matches!(kind, FileKind::Image | FileKind::Document);

        let file = match source {
            "base64" => File::new(kind, FileSource::Base64(string("base64")?)).with_mime(optional("mime")),
            "local" => File::new(kind, FileSource::Local { path: string("path")?.into(), upload: None }).with_mime(optional("mime")),
            "stored" => File::new(kind, FileSource::Stored { path: string("path")?, disk: optional("disk") }),
            "remote" => File::new(kind, FileSource::Remote(string("url")?)).with_mime(optional("mime")),
            "provider" if provider_kinds => File::new(kind, FileSource::Provider(string("id")?)),
            "s3" if kind == FileKind::Document => {
                File::new(kind, FileSource::S3 { url: string("url")?, bucket_owner: optional("bucket_owner") }).with_mime(optional("mime"))
            }
            _ => return Ok(None),
        };

        Ok(Some(match data.get("name") {
            Some(Value::String(name)) => file.named(name.clone()),
            _ => file,
        }))
    }

    fn from_upload(kind: FileKind, upload: &UploadedFile, mime: Option<String>) -> File {
        let mime = mime.or_else(|| upload.client_content_type().map(str::to_string));
        File::new(kind, FileSource::Local { path: upload.path().to_path_buf(), upload: Some(upload.clone()) })
            .with_mime(mime)
            .named(upload.client_name().to_string())
    }
}

impl From<UploadedFile> for File {
    /// An uploaded file as an image when its client mime type is one, else as a document.
    fn from(upload: UploadedFile) -> Self {
        let image = matches!(upload.client_content_type(), Some("image/jpeg" | "image/png" | "image/gif" | "image/webp"));
        File::from_upload(if image { FileKind::Image } else { FileKind::Document }, &upload, None)
    }
}

impl From<&UploadedFile> for File {
    fn from(upload: &UploadedFile) -> Self {
        upload.clone().into()
    }
}

fn basename(path: &str) -> String {
    path.trim_end_matches('/').rsplit('/').next().unwrap_or_default().to_string()
}

/// The path component of a URL, or "" when it has none.
fn url_path(url: &str) -> &str {
    let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
    let rest = rest.split(['?', '#']).next().unwrap_or_default();
    rest.find('/').map_or("", |i| &rest[i..])
}

/// Detect a local file's mime type from its content, then its extension.
fn detect_mime(path: &Path) -> Option<String> {
    if let Ok(Some(kind)) = infer::get_from_path(path) {
        return Some(kind.mime_type().to_string());
    }
    if !path.is_file() {
        return None;
    }
    mime_guess::from_path(path).first().map(|mime| mime.essence_str().to_string())
}

fn default_disk_name() -> String {
    laravel::config().filesystems.default.clone()
}

fn storage_disk(disk: Option<&str>) -> Result<laravel::storage::Disk, Error> {
    match disk {
        Some(name) => laravel::storage::disk(name),
        None => laravel::storage::default_disk(),
    }
    .map_err(|e| Error::Runtime(e.to_string()))
}

macro_rules! constructors {
    ($(#[$doc:meta])* $ty:ident, $kind:expr) => {
        $(#[$doc])*
        pub struct $ty;

        impl $ty {
            pub fn from_base64(base64: impl Into<String>, mime: Option<&str>) -> File {
                File::new($kind, FileSource::Base64(base64.into())).with_mime(mime.map(str::to_string))
            }

            pub fn from_path(path: impl Into<PathBuf>) -> File {
                File::new($kind, FileSource::Local { path: path.into(), upload: None })
            }

            pub fn from_storage(path: impl Into<String>, disk: Option<&str>) -> File {
                File::new($kind, FileSource::Stored { path: path.into(), disk: disk.map(str::to_string) })
            }

            pub fn from_url(url: impl Into<String>) -> File {
                File::new($kind, FileSource::Remote(url.into()))
            }

            /// PHP's `fromUpload()`: the upload's content, named after its client name.
            pub fn from_upload(upload: &UploadedFile, mime: Option<&str>) -> File {
                File::from_upload($kind, upload, mime.map(str::to_string))
            }
        }
    };
}

constructors!(
    /// Image constructors (`Image::fromPath`, ...).
    Image,
    FileKind::Image
);
constructors!(
    /// Document constructors (`Document::fromString`, ...).
    Document,
    FileKind::Document
);
constructors!(
    /// Audio constructors.
    Audio,
    FileKind::Audio
);
constructors!(
    /// Video constructors.
    Video,
    FileKind::Video
);

impl Image {
    pub fn from_id(id: impl Into<String>) -> File {
        File::new(FileKind::Image, FileSource::Provider(id.into()))
    }
}

impl Document {
    pub fn from_string(content: impl AsRef<[u8]>, mime: Option<&str>) -> File {
        Self::from_base64(STANDARD.encode(content), mime)
    }

    pub fn from_id(id: impl Into<String>) -> File {
        File::new(FileKind::Document, FileSource::Provider(id.into()))
    }

    /// `S3Document`: a reference to an object in S3.
    pub fn from_s3(url: impl Into<String>, bucket_owner: Option<&str>) -> File {
        File::new(FileKind::Document, FileSource::S3 { url: url.into(), bucket_owner: bucket_owner.map(str::to_string) })
    }
}

impl Audio {
    pub fn from_string(content: impl AsRef<[u8]>, mime: Option<&str>) -> File {
        Self::from_base64(STANDARD.encode(content), mime)
    }
}

/// PHP's `ResolvesDocumentFilenames::fallbackFilename()`.
pub fn fallback_filename(mime: Option<&str>) -> String {
    let extension = match mime {
        Some("text/plain") => ".txt",
        Some("text/markdown") => ".md",
        Some("text/csv") => ".csv",
        Some("text/html") => ".html",
        Some("application/pdf") => ".pdf",
        Some("application/json") => ".json",
        _ => "",
    };
    format!("document{extension}")
}

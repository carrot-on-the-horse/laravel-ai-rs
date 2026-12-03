//! PHP's `Laravel\Ai\Tools\Filesystem` tools and `Laravel\Ai\Tools\FileStorage`: tools that
//! let a model list, read and change the files on a storage disk.
//!
//! Every tool answers the model with a message rather than failing, so a missing file or a
//! refused write is something the model can react to. A directory is never treated as a file.
//! A Rust disk does not report a file's visibility, so `GetFileMetadata` reports it as `null`.

use std::sync::Arc;

use laravel::storage::{self, Disk};
use laravel::stream::TryStreamExt;
use serde_json::{Value, json};

use crate::json_schema::{JsonSchema, Type};
use crate::tool::{Tool, ToolError, ToolRequest};

/// The disk a filesystem tool works on: a disk by name, the default disk, or a disk itself.
#[derive(Clone, Default)]
pub enum FilesystemDisk {
    /// The application's default disk.
    #[default]
    Default,
    Named(String),
    Disk(Disk),
}

impl From<&str> for FilesystemDisk {
    fn from(name: &str) -> Self {
        Self::Named(name.into())
    }
}

impl From<String> for FilesystemDisk {
    fn from(name: String) -> Self {
        Self::Named(name)
    }
}

impl From<Option<&str>> for FilesystemDisk {
    fn from(name: Option<&str>) -> Self {
        name.map_or(Self::Default, Self::from)
    }
}

impl From<Disk> for FilesystemDisk {
    fn from(disk: Disk) -> Self {
        Self::Disk(disk)
    }
}

impl FilesystemDisk {
    fn resolve(&self) -> Result<Disk, ToolError> {
        match self {
            Self::Default => storage::default_disk(),
            Self::Named(name) => storage::disk(name),
            Self::Disk(disk) => Ok(disk.clone()),
        }
        .map_err(|error| ToolError::new(error.to_string()))
    }
}

/// PHP's `fileExists()`: whether `path` is a file, not a directory.
async fn file_exists(disk: &Disk, path: &str) -> bool {
    disk.exists(path).await.unwrap_or(false) && !disk.directory_exists(path).await.unwrap_or(false)
}

fn missing(path: &str) -> String {
    format!("File [{path}] does not exist.")
}

fn path_property(description: &str) -> (String, Type) {
    ("path".into(), JsonSchema::string().description(description).required())
}

fn from_to_properties() -> Vec<(String, Type)> {
    vec![
        ("from".into(), JsonSchema::string().description("The source file path, relative to the disk root.").required()),
        ("to".into(), JsonSchema::string().description("The destination file path, relative to the disk root.").required()),
    ]
}

fn string(request: &ToolRequest, key: &str) -> String {
    match request.get(key) {
        Some(Value::String(value)) => value.clone(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

macro_rules! filesystem_tool {
    ($(#[$meta:meta])* $name:ident, $description:expr) => {
        $(#[$meta])*
        #[derive(Clone, Default)]
        pub struct $name {
            disk: FilesystemDisk,
        }

        impl $name {
            /// The tool, working on `disk`: a disk's name, `None` for the default disk, or a disk.
            pub fn new(disk: impl Into<FilesystemDisk>) -> Self {
                Self { disk: disk.into() }
            }
        }

        #[async_trait::async_trait]
        impl Tool for $name {
            fn description(&self) -> String {
                $description.into()
            }

            fn schema(&self) -> Vec<(String, Type)> {
                self.properties()
            }

            fn strict(&self) -> bool {
                true
            }

            fn approvable(&self) -> bool {
                true
            }

            /// Calls run without approval unless the tool is wrapped with `require_approval()`.
            fn needs_approval(&self, _request: &ToolRequest) -> Option<crate::approvals::Approval> {
                None
            }

            async fn handle(&self, request: ToolRequest) -> Result<String, ToolError> {
                let disk = self.disk.resolve()?;
                self.run(&disk, &request).await
            }
        }
    };
}

filesystem_tool!(
    /// Lists the files and directories in a path.
    ListFiles,
    "List the files and directories directly within a path on the filesystem disk. Returns a JSON object with separate \"directories\" and \"files\" arrays of paths."
);

impl ListFiles {
    fn properties(&self) -> Vec<(String, Type)> {
        vec![
            path_property("The directory path to list, relative to the disk root. Use an empty string to list the disk root."),
            (
                "recursive".into(),
                JsonSchema::boolean().description("When true, also include files and directories within all nested subdirectories.").required(),
            ),
        ]
    }

    async fn run(&self, disk: &Disk, request: &ToolRequest) -> Result<String, ToolError> {
        let path = string(request, "path");
        let recursive = request.get("recursive").and_then(Value::as_bool).unwrap_or(false);
        let (directories, files) =
            if recursive { (disk.all_directories(&path), disk.all_files(&path)) } else { (disk.directories(&path), disk.files(&path)) };
        let directories: Vec<String> = directories.try_collect().await.map_err(|e| ToolError::new(e.to_string()))?;
        let files: Vec<String> = files.try_collect().await.map_err(|e| ToolError::new(e.to_string()))?;
        Ok(json!({"path": path, "directories": directories, "files": files}).to_string())
    }
}

/// The largest file [`ReadFile`] returns inline: 256 KB.
pub const MAX_READ_BYTES: u64 = 256 * 1024;

filesystem_tool!(
    /// Reads a text file.
    ReadFile,
    "Read and return the UTF-8 text contents of a file on the filesystem disk. Files larger than 256 KB or that are not valid UTF-8 text (such as images or other binary files) are rejected; use GetFileUrl to access those instead."
);

impl ReadFile {
    fn properties(&self) -> Vec<(String, Type)> {
        vec![path_property("The file path to read, relative to the disk root.")]
    }

    async fn run(&self, disk: &Disk, request: &ToolRequest) -> Result<String, ToolError> {
        let path = string(request, "path");
        if !file_exists(disk, &path).await {
            return Ok(missing(&path));
        }
        let Ok(size) = disk.size(&path).await else { return Ok(missing(&path)) };
        if size > MAX_READ_BYTES {
            return Ok(format!("File [{path}] is too large to read inline. Use GetFileMetadata or GetFileUrl instead."));
        }
        let binary = || format!("File [{path}] appears to be binary and cannot be read as text. Use GetFileUrl to access it.");
        let Ok(contents) = disk.get(&path).await else { return Ok(binary()) };
        Ok(String::from_utf8(contents.to_vec()).unwrap_or_else(|_| binary()))
    }
}

filesystem_tool!(
    /// Tells whether a file exists.
    FileExists,
    "Determine whether a file exists on the filesystem disk."
);

impl FileExists {
    fn properties(&self) -> Vec<(String, Type)> {
        vec![path_property("The file path to check, relative to the disk root.")]
    }

    async fn run(&self, disk: &Disk, request: &ToolRequest) -> Result<String, ToolError> {
        let path = string(request, "path");
        Ok(if file_exists(disk, &path).await { format!("File [{path}] exists.") } else { missing(&path) })
    }
}

filesystem_tool!(
    /// Describes a file without reading it.
    GetFileMetadata,
    "Get metadata for a file (size in bytes, last modified time, MIME type, visibility) without reading its contents. Use ReadFile to read the contents."
);

impl GetFileMetadata {
    fn properties(&self) -> Vec<(String, Type)> {
        vec![path_property("The file path to inspect, relative to the disk root.")]
    }

    async fn run(&self, disk: &Disk, request: &ToolRequest) -> Result<String, ToolError> {
        let path = string(request, "path");
        if !file_exists(disk, &path).await {
            return Ok(missing(&path));
        }
        let Ok(size) = disk.size(&path).await else { return Ok(missing(&path)) };
        let last_modified = disk
            .last_modified(&path)
            .await
            .ok()
            .flatten()
            .and_then(|time| time.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|elapsed| elapsed.as_secs());
        let mime_type = disk.mime_type(&path).await.ok().flatten();
        Ok(json!({"path": path, "size": size, "last_modified": last_modified, "mime_type": mime_type, "visibility": null}).to_string())
    }
}

filesystem_tool!(
    /// Gives a URL for a file.
    GetFileUrl,
    "Generate a URL for accessing a file on the filesystem disk. Disks that do not support URLs return an explanatory message instead of a URL."
);

impl GetFileUrl {
    fn properties(&self) -> Vec<(String, Type)> {
        vec![
            path_property("The file path, relative to the disk root."),
            (
                "expires_in_minutes".into(),
                JsonSchema::integer()
                    .description("Number of minutes a temporary signed URL stays valid, or null for the disk's standard (non-expiring) URL.")
                    .nullable()
                    .required(),
            ),
        ]
    }

    async fn run(&self, disk: &Disk, request: &ToolRequest) -> Result<String, ToolError> {
        let path = string(request, "path");
        if !file_exists(disk, &path).await {
            return Ok(missing(&path));
        }
        let minutes = request.integer("expires_in_minutes").unwrap_or(0);
        let url = if minutes > 0 {
            disk.temporary_url(&path, std::time::Duration::from_secs(minutes as u64 * 60)).await
        } else {
            disk.url(&path).await
        };
        Ok(url.unwrap_or_else(|error| format!("Unable to generate a URL for [{path}]: {error}")))
    }
}

filesystem_tool!(
    /// Writes a text file.
    WriteFile,
    "Write UTF-8 text contents to a file on the filesystem disk, creating it (and any parent directories) or overwriting it if it already exists."
);

impl WriteFile {
    fn properties(&self) -> Vec<(String, Type)> {
        vec![
            path_property("The file path to write to, relative to the disk root."),
            ("contents".into(), JsonSchema::string().description("The UTF-8 text contents to write to the file.").required()),
        ]
    }

    async fn run(&self, disk: &Disk, request: &ToolRequest) -> Result<String, ToolError> {
        let path = string(request, "path");
        let contents = string(request, "contents");
        let length = contents.len();
        if disk.put(&path, contents).await.is_err() {
            return Ok(format!("Unable to write [{path}]."));
        }
        Ok(format!("Wrote {length} bytes to [{path}]."))
    }
}

filesystem_tool!(
    /// Deletes a file.
    DeleteFile,
    "Permanently delete a file from the filesystem disk. This cannot be undone."
);

impl DeleteFile {
    fn properties(&self) -> Vec<(String, Type)> {
        vec![path_property("The file path to delete, relative to the disk root.")]
    }

    async fn run(&self, disk: &Disk, request: &ToolRequest) -> Result<String, ToolError> {
        let path = string(request, "path");
        if !file_exists(disk, &path).await {
            return Ok(missing(&path));
        }
        Ok(match disk.delete(&path).await {
            Ok(()) => format!("Deleted [{path}]."),
            Err(_) => format!("Unable to delete [{path}]."),
        })
    }
}

filesystem_tool!(
    /// Copies a file.
    CopyFile,
    "Copy a file to a new path on the filesystem disk. The source file is left unchanged."
);

impl CopyFile {
    fn properties(&self) -> Vec<(String, Type)> {
        from_to_properties()
    }

    async fn run(&self, disk: &Disk, request: &ToolRequest) -> Result<String, ToolError> {
        let (from, to) = (string(request, "from"), string(request, "to"));
        if !file_exists(disk, &from).await {
            return Ok(missing(&from));
        }
        Ok(match disk.copy(&from, &to).await {
            Ok(()) => format!("Copied [{from}] to [{to}]."),
            Err(error) => format!("Unable to copy [{from}] to [{to}]: {error}"),
        })
    }
}

filesystem_tool!(
    /// Moves or renames a file.
    MoveFile,
    "Move or rename a file on the filesystem disk. The file no longer exists at its original path."
);

impl MoveFile {
    fn properties(&self) -> Vec<(String, Type)> {
        from_to_properties()
    }

    async fn run(&self, disk: &Disk, request: &ToolRequest) -> Result<String, ToolError> {
        let (from, to) = (string(request, "from"), string(request, "to"));
        if !file_exists(disk, &from).await {
            return Ok(missing(&from));
        }
        Ok(match disk.move_to(&from, &to).await {
            Ok(()) => format!("Moved [{from}] to [{to}]."),
            Err(error) => format!("Unable to move [{from}] to [{to}]: {error}"),
        })
    }
}

/// PHP's `FileStorage`: the filesystem tools for a disk, ready to return from `Agent::tools()`.
pub struct FileStorage;

impl FileStorage {
    /// Every filesystem tool: the read-only ones, then `WriteFile`, `DeleteFile`, `CopyFile` and
    /// `MoveFile`.
    pub fn all(disk: impl Into<FilesystemDisk>) -> Vec<Arc<dyn Tool>> {
        let disk = disk.into();
        let mut tools = Self::read_only(disk.clone());
        tools.extend([
            Arc::new(WriteFile::new(disk.clone())) as Arc<dyn Tool>,
            Arc::new(DeleteFile::new(disk.clone())),
            Arc::new(CopyFile::new(disk.clone())),
            Arc::new(MoveFile::new(disk)),
        ]);
        tools
    }

    /// The tools that only read: `ListFiles`, `ReadFile`, `FileExists`, `GetFileMetadata` and
    /// `GetFileUrl`.
    pub fn read_only(disk: impl Into<FilesystemDisk>) -> Vec<Arc<dyn Tool>> {
        let disk = disk.into();
        vec![
            Arc::new(ListFiles::new(disk.clone())),
            Arc::new(ReadFile::new(disk.clone())),
            Arc::new(FileExists::new(disk.clone())),
            Arc::new(GetFileMetadata::new(disk.clone())),
            Arc::new(GetFileUrl::new(disk)),
        ]
    }
}

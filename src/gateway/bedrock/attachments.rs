//! PHP's Bedrock `MapsAttachments`: files as Converse `image` and `document` blocks. Over the
//! REST API the bytes are sent base64-encoded.

use serde_json::{Map, Value, json};

use crate::files::{File, FileKind, FileSource};
use crate::Error;

/// One attachment as a Converse `image` or `document` block.
pub async fn map_attachment(file: &File) -> Result<Value, Error> {
    match (file.kind, &file.source) {
        (_, FileSource::Remote(_)) => Err(Error::invalid(
            "Remote attachments are not supported by Bedrock; download the file and pass it as a Base64, Local, or Stored attachment.",
        )),
        (_, FileSource::Provider(_)) => Err(Error::invalid("Provider-stored attachments are not supported by Bedrock.")),
        (FileKind::Document, _) => document_block(file).await,
        (FileKind::Image, FileSource::Base64(_) | FileSource::Local { .. } | FileSource::Stored { .. }) => {
            let format = image_format(file).await?;
            Ok(json!({"image": {"format": format, "source": {"bytes": file.base64().await?}}}))
        }
        _ => Err(Error::invalid(format!("Unsupported attachment type [{:?}].", file.kind))),
    }
}

async fn document_block(file: &File) -> Result<Value, Error> {
    let source = match &file.source {
        FileSource::S3 { url, bucket_owner } => {
            let mut location = Map::new();
            location.insert("uri".into(), url.clone().into());
            if let Some(owner) = bucket_owner.as_ref().filter(|o| !o.is_empty()) {
                location.insert("bucketOwner".into(), owner.clone().into());
            }
            json!({"s3Location": location})
        }
        _ => json!({"bytes": file.base64().await?}),
    };

    let mut document = Map::new();
    if let Some(format) = document_format(file.resolve_mime_type().await.as_deref()) {
        document.insert("format".into(), format.into());
    }
    document.insert("name".into(), document_name(file.name().as_deref()).into());
    document.insert("source".into(), source);
    Ok(json!({"document": document}))
}

/// PHP's `getDocumentFormat()`.
pub fn document_format(mime: Option<&str>) -> Option<&'static str> {
    let mime = mime?.split(';').next().unwrap_or_default().trim().to_ascii_lowercase();
    Some(match mime.as_str() {
        "application/pdf" => "pdf",
        "text/csv" => "csv",
        "application/msword" => "doc",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document" => "docx",
        "application/vnd.ms-excel" => "xls",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" => "xlsx",
        "text/html" => "html",
        "text/markdown" | "text/x-markdown" => "md",
        "text/plain" => "txt",
        _ => return None,
    })
}

/// PHP's `getDocumentName()`: the file name without its extension, limited to the characters
/// Bedrock accepts.
pub fn document_name(name: Option<&str>) -> String {
    let name = name.unwrap_or("document");
    let stem = std::path::Path::new(name).file_stem().and_then(|s| s.to_str()).filter(|s| !s.is_empty()).unwrap_or(name);

    let mut cleaned = String::new();
    let mut replaced = false;
    for c in stem.chars() {
        if c.is_ascii_alphanumeric() || matches!(c, '-' | '(' | ')' | '[' | ']' | ' ') {
            cleaned.push(c);
            replaced = false;
        } else if !replaced {
            cleaned.push('-');
            replaced = true;
        }
    }
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() { "document".into() } else { collapsed }
}

/// PHP's `getImageFormat()`.
pub async fn image_format(file: &File) -> Result<&'static str, Error> {
    let Some(mime) = file.resolve_mime_type().await else {
        return Err(Error::invalid(format!("Unable to determine MIME type for image [{}].", file.name().unwrap_or_default())));
    };
    Ok(match mime.trim().to_ascii_lowercase().as_str() {
        "image/jpeg" | "image/jpg" => "jpeg",
        "image/png" => "png",
        "image/gif" => "gif",
        "image/webp" => "webp",
        _ => return Err(Error::invalid(format!("Unsupported image MIME type [{mime}]."))),
    })
}

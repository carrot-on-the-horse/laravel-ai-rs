//! PHP's Mistral `MapsAttachments`: images as `image_url` parts and documents as inline or
//! remote `document_url` parts.

use serde_json::{Value, json};

use crate::files::{File, FileKind, FileSource, fallback_filename};
use crate::Error;

/// The client mime types an uploaded file is sent as an image for (PHP's `isImage()`).
const IMAGE_MIME_TYPES: [&str; 5] = ["image/jpeg", "image/png", "image/gif", "image/webp", "image/avif"];

pub(super) async fn map_attachment(file: &File) -> Result<Value, Error> {
    // An uploaded file goes by its client mime type and name, as PHP's `UploadedFile` does.
    if let FileSource::Local { upload: Some(upload), .. } = &file.source {
        let mime = upload.client_content_type().unwrap_or_default().to_string();
        let data = file.base64().await?;
        if IMAGE_MIME_TYPES.contains(&mime.as_str()) {
            return Ok(json!({"type": "image_url", "image_url": {"url": data_url(&mime, &data)}}));
        }
        return Ok(json!({"type": "document_url", "document_url": data_url(&mime, &data), "document_name": upload.client_name()}));
    }

    match (file.kind, &file.source) {
        (FileKind::Image, FileSource::Base64(data)) => {
            Ok(json!({"type": "image_url", "image_url": {"url": data_url(file.declared_mime_type().unwrap_or_default(), data)}}))
        }
        (FileKind::Image, FileSource::Remote(url)) => Ok(json!({"type": "image_url", "image_url": {"url": url}})),
        (FileKind::Image, FileSource::Local { .. } | FileSource::Stored { .. }) => {
            let mime = file.resolve_mime_type().await.unwrap_or_else(|| "image/png".into());
            Ok(json!({"type": "image_url", "image_url": {"url": data_url(&mime, &file.base64().await?)}}))
        }
        (FileKind::Document, FileSource::Remote(url)) => {
            Ok(json!({"type": "document_url", "document_url": url, "document_name": file.name()}))
        }
        (FileKind::Document, FileSource::Base64(_) | FileSource::Local { .. } | FileSource::Stored { .. }) => {
            let mime = file.resolve_mime_type().await;
            Ok(json!({
                "type": "document_url",
                "document_url": data_url(mime.as_deref().unwrap_or("application/pdf"), &file.base64().await?),
                "document_name": file.name().unwrap_or_else(|| fallback_filename(mime.as_deref())),
            }))
        }
        _ => Err(Error::invalid(format!(
            "Mistral only supports image and document attachments. Unsupported attachment type [{}].",
            type_name(file)
        ))),
    }
}

fn data_url(mime: &str, base64: &str) -> String {
    format!("data:{mime};base64,{base64}")
}

/// The PHP class name for an attachment, for error messages.
fn type_name(file: &File) -> String {
    let source = match file.source {
        FileSource::Base64(_) => "Base64",
        FileSource::Local { .. } => "Local",
        FileSource::Stored { .. } => "Stored",
        FileSource::Remote(_) => "Remote",
        FileSource::Provider(_) => "Provider",
        FileSource::S3 { .. } => "S3",
    };
    format!("{source}{:?}", file.kind)
}

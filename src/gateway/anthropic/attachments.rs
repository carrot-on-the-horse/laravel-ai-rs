//! PHP's Anthropic `MapsAttachments`: files as `image` and `document` content blocks.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use serde_json::{Map, Value, json};

use crate::files::{File, FileKind, FileSource};
use crate::lab::Lab;
use crate::Error;

pub(super) async fn map_attachment(file: &File) -> Result<Map<String, Value>, Error> {
    let mapped = match (file.kind, &file.source) {
        (FileKind::Image, FileSource::Provider(id)) => json!({"type": "image", "source": {"type": "file", "file_id": id}}),
        (FileKind::Image, FileSource::Base64(data)) => {
            json!({"type": "image", "source": {"type": "base64", "media_type": file.declared_mime_type(), "data": data}})
        }
        (FileKind::Image, FileSource::Remote(url)) => json!({"type": "image", "source": {"type": "url", "url": url}}),
        (FileKind::Image, FileSource::Local { .. } | FileSource::Stored { .. }) => json!({
            "type": "image",
            "source": {"type": "base64", "media_type": file.resolve_mime_type().await, "data": file.base64().await?},
        }),
        (FileKind::Document, FileSource::Provider(id)) => json!({"type": "document", "source": {"type": "file", "file_id": id}}),
        (FileKind::Document, FileSource::Base64(_)) => {
            json!({"type": "document", "source": document_source(file.declared_mime_type(), file).await?})
        }
        (FileKind::Document, FileSource::Local { .. } | FileSource::Stored { .. }) => {
            let mime = file.resolve_mime_type().await;
            json!({"type": "document", "source": document_source(mime.as_deref(), file).await?})
        }
        (FileKind::Document, FileSource::Remote(url)) => json!({"type": "document", "source": remote_document_source(url, file).await?}),
        _ => return Err(Error::invalid(format!("Unsupported attachment type [{:?} {:?}]", file.kind, file.source))),
    };

    let Value::Object(mut mapped) = mapped else { unreachable!() };
    if mapped["type"] == "document"
        && let Some(name) = file.name().filter(|n| !n.trim().is_empty())
    {
        mapped.insert("title".into(), name.into());
    }

    let mut merged = file.provider_options(Lab::Anthropic.as_str());
    merged.extend(mapped);
    Ok(merged)
}

/// PDFs go as base64; anything else must be UTF-8 text.
async fn document_source(mime: Option<&str>, file: &File) -> Result<Value, Error> {
    if normalize_mime(mime).as_deref() == Some("application/pdf") {
        return Ok(json!({"type": "base64", "media_type": "application/pdf", "data": file.base64().await?}));
    }
    let raw = file.content().await?;
    if raw.starts_with(b"%PDF-") {
        return Ok(json!({"type": "base64", "media_type": "application/pdf", "data": STANDARD.encode(&raw)}));
    }
    match String::from_utf8(raw) {
        Ok(text) if !text.contains('\0') => Ok(json!({"type": "text", "media_type": "text/plain", "data": text})),
        _ => Err(Error::invalid(format!(
            "Anthropic only accepts PDF or plain text documents; [{}] must be converted first.",
            mime.unwrap_or("unknown")
        ))),
    }
}

/// A `url` source is PDF-only, so anything else has to be fetched and inlined.
async fn remote_document_source(url: &str, file: &File) -> Result<Value, Error> {
    let is_pdf = match normalize_mime(file.declared_mime_type()) {
        Some(mime) => mime == "application/pdf",
        None => {
            let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
            let rest = rest.split(['?', '#']).next().unwrap_or_default();
            let path = rest.find('/').map_or("", |i| &rest[i..]);
            let basename = path.rsplit('/').next().unwrap_or_default();
            let extension = basename.rsplit_once('.').map(|(_, ext)| ext.to_lowercase()).unwrap_or_default();
            extension.is_empty() || extension == "pdf"
        }
    };
    if is_pdf {
        return Ok(json!({"type": "url", "url": url}));
    }
    document_source(file.declared_mime_type(), file).await
}

fn normalize_mime(mime: Option<&str>) -> Option<String> {
    let mime = mime?.split(';').next().unwrap_or_default().trim().to_lowercase();
    (!mime.is_empty()).then_some(mime)
}

//! PHP's `OpenRouter\Concerns\MapsAttachments`: attachments as Chat Completions content parts.

use serde_json::{Map, Value, json};

use super::audio_format;
use crate::files::{File, FileKind, FileSource, fallback_filename};
use crate::Error;

/// The attachments as `image_url`, `file` and `input_audio` parts.
pub(crate) async fn map_attachments(attachments: &[File]) -> Result<Vec<Value>, Error> {
    let mut parts = Vec::with_capacity(attachments.len());
    for attachment in attachments {
        parts.push(map_attachment(attachment).await?);
    }
    Ok(parts)
}

async fn map_attachment(file: &File) -> Result<Value, Error> {
    let is_upload = matches!(file.source, FileSource::Local { upload: Some(_), .. });
    if let FileSource::Provider(_) = file.source {
        return Err(Error::invalid(
            "Provider-stored attachments are not supported by OpenRouter; uploaded files may only be loaded into a sandbox container by the shell tool.",
        ));
    }

    // An uploaded audio file arrives as a document; its mime type says it is audio.
    let audio_upload = is_upload && file.mime_type().is_some_and(|mime| mime.starts_with("audio/"));

    if audio_upload || file.kind == FileKind::Audio {
        let (mime, data) = match &file.source {
            FileSource::Base64(data) => (file.declared_mime_type().unwrap_or("audio/mp3").to_string(), data.clone()),
            _ => {
                let data = file.base64().await?;
                (file.resolve_mime_type().await.unwrap_or_else(|| "audio/mp3".into()), data)
            }
        };
        return Ok(json!({"type": "input_audio", "input_audio": {"format": audio_format(&mime)?, "data": data}}));
    }

    match (file.kind, &file.source) {
        (FileKind::Image, FileSource::Base64(data)) => {
            Ok(image_url(format!("data:{};base64,{data}", file.declared_mime_type().unwrap_or_default())))
        }
        (FileKind::Image, FileSource::Remote(url)) => Ok(image_url(url.clone())),
        (FileKind::Image, FileSource::Local { .. } | FileSource::Stored { .. }) => {
            let mime = file.resolve_mime_type().await.unwrap_or_else(|| "image/png".into());
            Ok(image_url(format!("data:{mime};base64,{}", file.base64().await?)))
        }
        (FileKind::Document, FileSource::Base64(data)) => {
            let mime = file.declared_mime_type().unwrap_or_default();
            let name = file.name().unwrap_or_else(|| fallback_filename(Some(mime)));
            Ok(document(Some(name), format!("data:{mime};base64,{data}")))
        }
        (FileKind::Document, FileSource::Remote(url)) => {
            let mut part = Map::new();
            if let Some(name) = file.name().filter(|n| !n.is_empty()) {
                part.insert("filename".into(), name.into());
            }
            part.insert("file_data".into(), url.clone().into());
            Ok(json!({"type": "file", "file": part}))
        }
        (FileKind::Document, FileSource::Local { .. } | FileSource::Stored { .. }) => {
            let mime = file.resolve_mime_type().await.unwrap_or_else(|| "application/octet-stream".into());
            Ok(document(file.name(), format!("data:{mime};base64,{}", file.base64().await?)))
        }
        _ => Err(Error::invalid(format!("Unsupported attachment type [{}]", class_name(file)))),
    }
}

fn image_url(url: String) -> Value {
    json!({"type": "image_url", "image_url": {"url": url}})
}

fn document(name: Option<String>, data: String) -> Value {
    json!({"type": "file", "file": {"filename": name, "file_data": data}})
}

/// The PHP class a file stands for, for error messages.
fn class_name(file: &File) -> String {
    let source = match &file.source {
        FileSource::Base64(_) => "Base64",
        FileSource::Local { .. } => "Local",
        FileSource::Stored { .. } => "Stored",
        FileSource::Remote(_) => "Remote",
        FileSource::Provider(_) => "Provider",
        FileSource::S3 { .. } => "S3",
    };
    let kind = match file.kind {
        FileKind::Image => "Image",
        FileKind::Document => "Document",
        FileKind::Audio => "Audio",
        FileKind::Video => "Video",
    };
    format!("Laravel\\Ai\\Files\\{source}{kind}")
}

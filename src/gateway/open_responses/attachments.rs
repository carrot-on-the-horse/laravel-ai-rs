//! PHP's OpenAI `MapsAttachments` with `OpenResponsesGateway::mapAttachments()`: files as
//! Responses API content parts, without provider-hosted file IDs.

use serde_json::{Map, Value, json};

use crate::files::{File, FileKind, FileSource, fallback_filename};
use crate::providers::Provider;
use crate::Error;

/// Map one attachment to an `input_image` or `input_file` part, with its provider options
/// merged underneath the mapped keys.
pub(super) async fn map_attachment(file: &File, provider: &Provider) -> Result<Map<String, Value>, Error> {
    if matches!(file.source, FileSource::Provider(_)) {
        return Err(Error::invalid(format!("Open Responses does not support provider-hosted file IDs [{}].", type_name(file))));
    }

    let part = match (file.kind, &file.source) {
        (FileKind::Image, FileSource::Remote(url)) => json!({"type": "input_image", "image_url": url}),
        (FileKind::Image, FileSource::Base64(data)) => {
            json!({"type": "input_image", "image_url": data_url(file.declared_mime_type().unwrap_or_default(), data)})
        }
        (FileKind::Image, FileSource::Local { .. } | FileSource::Stored { .. }) => {
            let mime = file.resolve_mime_type().await.unwrap_or_else(|| "image/png".into());
            json!({"type": "input_image", "image_url": data_url(&mime, &file.base64().await?)})
        }
        (FileKind::Document, FileSource::Remote(url)) => {
            let mut part = json!({"type": "input_file", "file_url": url});
            if let Some(name) = file.name().filter(|name| !name.is_empty()) {
                part["filename"] = name.into();
            }
            part
        }
        (FileKind::Document, FileSource::Base64(data)) => {
            let mime = file.declared_mime_type();
            json!({
                "type": "input_file",
                "file_data": data_url(mime.unwrap_or_default(), data),
                "filename": file.name().unwrap_or_else(|| fallback_filename(mime)),
            })
        }
        (FileKind::Document, FileSource::Local { .. } | FileSource::Stored { .. }) => {
            let mime = file.resolve_mime_type().await;
            json!({
                "type": "input_file",
                "file_data": data_url(mime.as_deref().unwrap_or("application/octet-stream"), &file.base64().await?),
                "filename": file.name().unwrap_or_else(|| fallback_filename(mime.as_deref())),
            })
        }
        _ => return Err(Error::invalid(format!("Unsupported attachment type [{}]", type_name(file)))),
    };

    let Value::Object(part) = part else { unreachable!() };
    let mut merged = file.provider_options(provider.name());
    merged.extend(part);
    Ok(merged)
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

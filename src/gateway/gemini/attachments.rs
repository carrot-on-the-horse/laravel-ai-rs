//! PHP's Gemini `MapsAttachments`: files as Interactions API content blocks.

use serde_json::{Value, json};

use crate::files::{File, FileKind, FileSource};
use crate::Error;

pub(super) async fn map_attachment(file: &File) -> Result<Value, Error> {
    if let FileSource::Local { upload: Some(upload), .. } = &file.source {
        let mime = upload.client_content_type().map(str::to_string).or_else(|| file.declared_mime_type().map(str::to_string));
        return Ok(json!({"type": content_type_for(mime.as_deref()), "mime_type": mime, "data": file.base64().await?}));
    }

    let kind = kind_name(file.kind);
    let default_mime = match file.kind {
        FileKind::Image => "image/png",
        FileKind::Document => "application/octet-stream",
        FileKind::Audio => "audio/mp3",
        FileKind::Video => "video/mp4",
    };

    Ok(match &file.source {
        FileSource::Provider(id) if matches!(file.kind, FileKind::Image | FileKind::Document) => json!({"type": kind, "uri": id}),
        FileSource::Base64(data) => {
            // A base64 image or document sends its declared mime type as is; audio and video fall back.
            let mime = match file.kind {
                FileKind::Image | FileKind::Document => file.declared_mime_type().map(Value::from).unwrap_or(Value::Null),
                _ => file.declared_mime_type().unwrap_or(default_mime).into(),
            };
            json!({"type": kind, "mime_type": mime, "data": data})
        }
        FileSource::Remote(url) if file.kind == FileKind::Video && is_youtube_url(url) => {
            let mut block = json!({"type": "video", "uri": url});
            if let Some(mime) = file.declared_mime_type().filter(|m| !m.is_empty()) {
                block["mime_type"] = mime.into();
            }
            block
        }
        FileSource::Local { .. } | FileSource::Stored { .. } | FileSource::Remote(_) => {
            let mime = file.resolve_mime_type().await.unwrap_or_else(|| default_mime.to_string());
            json!({"type": kind, "mime_type": mime, "data": file.base64().await?})
        }
        _ => return Err(Error::invalid(format!("Unsupported attachment type [{:?} {:?}]", file.kind, file.source))),
    })
}

fn kind_name(kind: FileKind) -> &'static str {
    match kind {
        FileKind::Image => "image",
        FileKind::Document => "document",
        FileKind::Audio => "audio",
        FileKind::Video => "video",
    }
}

/// The content block type for a mime type.
fn content_type_for(mime: Option<&str>) -> &'static str {
    match mime.unwrap_or_default().split('/').next().unwrap_or_default() {
        "image" => "image",
        "audio" => "audio",
        "video" => "video",
        _ => "document",
    }
}

/// YouTube URLs go as a file URI, which Gemini fetches itself.
fn is_youtube_url(url: &str) -> bool {
    let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
    let host = rest.split(['/', '?', '#']).next().unwrap_or_default();
    let host = host.rsplit_once('@').map_or(host, |(_, h)| h);
    let host = host.split(':').next().unwrap_or_default().to_lowercase();
    matches!(host.as_str(), "youtube.com" | "www.youtube.com" | "m.youtube.com" | "youtu.be" | "www.youtu.be")
}

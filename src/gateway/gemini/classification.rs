//! PHP's `GeminiClassificationGateway`: questions answered by the `decisions` endpoint.

use indexmap::IndexMap;
use serde_json::{Map, Value, json};

use crate::classification::{ClassificationAttachment, ClassificationGateway, ClassificationResponse, Question, map_answer, resolve_inline_image};
use crate::files::FileSource;
use crate::gateway::http::with_error_handling;
use crate::providers::Provider;
use crate::responses::data::{Meta, TextUsage};
use crate::Error;

use super::GeminiGateway;

const FORMATS: &[(&str, &str)] = &[
    ("image/jpeg", "JPEG"),
    ("image/png", "PNG"),
    ("image/gif", "GIF"),
    ("image/webp", "WebP"),
    ("image/heic", "HEIC"),
    ("image/heif", "HEIF"),
    ("image/bmp", "BMP"),
    ("image/tiff", "TIFF"),
];

#[async_trait::async_trait]
impl ClassificationGateway for GeminiGateway {
    async fn classify(
        &self,
        provider: &Provider,
        model: &str,
        state: &Value,
        questions: &IndexMap<String, Question>,
        timeout: u64,
        provider_options: &Map<String, Value>,
        attachments: &[ClassificationAttachment],
    ) -> Result<ClassificationResponse, Error> {
        let mut body = provider_options.clone();
        body.insert("model".into(), model.into());
        body.insert("input".into(), map_input(state, attachments).await?);
        body.insert("questions".into(), questions.iter().map(|(key, question)| (key.clone(), map_question(question))).collect::<Map<_, _>>().into());

        let request = Self::client(provider, Some(timeout)).post("decisions").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().map_err(Error::Request)?;

        let answers = data
            .get("answers")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
            .filter_map(|(key, answer)| Some((key.clone(), map_answer(answer, questions.get(key))?)))
            .collect();
        let usage = TextUsage {
            input_tokens: data.pointer("/usage/total_input_tokens").and_then(Value::as_u64).unwrap_or(0),
            output_tokens: data.pointer("/usage/total_output_tokens").and_then(Value::as_u64).unwrap_or(0),
            cache_read_input_tokens: data.pointer("/usage/total_cached_tokens").and_then(Value::as_u64),
            ..Default::default()
        };
        let model = data.get("model").and_then(Value::as_str).unwrap_or(model);
        Ok(ClassificationResponse::new(answers, usage, Meta::new(provider.name(), model)).with_raw_response(&response))
    }
}

/// Text as is; structured values as JSON.
fn to_text(value: &Value) -> String {
    crate::classification::state_text(value)
}

async fn map_input(state: &Value, attachments: &[ClassificationAttachment]) -> Result<Value, Error> {
    let text = to_text(state);
    if attachments.is_empty() {
        return Ok(text.into());
    }
    let mut content = vec![json!({"type": "text", "text": text})];
    for (name, attachment) in attachments {
        if let Some(name) = name {
            content.push(json!({"type": "text", "text": format!("{name}:")}));
        }
        let mut block = attachment.provider_options("gemini");
        if let FileSource::Provider(id) = &attachment.source {
            block.insert("type".into(), "image".into());
            block.insert("uri".into(), id.clone().into());
        } else {
            use base64::Engine;
            let (bytes, mime) = resolve_inline_image(attachment, "Gemini decisions", FORMATS).await?;
            block.insert("type".into(), "image".into());
            block.insert("data".into(), base64::engine::general_purpose::STANDARD.encode(bytes).into());
            block.insert("mime_type".into(), mime.into());
        }
        content.push(Value::Object(block));
    }
    Ok(Value::Array(content))
}

fn map_question(question: &Question) -> Value {
    match question {
        Question::Boolean { instructions, criteria } => {
            let mut value = json!({"type": "noul", "instructions": to_text(instructions)});
            if let Some(criteria) = criteria {
                let mut mapped = Map::new();
                if let Some(description) = criteria.get("true").filter(|v| !v.is_null()) {
                    mapped.insert("true_description".into(), to_text(description).into());
                }
                if let Some(description) = criteria.get("false").filter(|v| !v.is_null()) {
                    mapped.insert("false_description".into(), to_text(description).into());
                }
                value["criteria"] = Value::Object(mapped);
            }
            value
        }
        Question::Choice { instructions, options } => json!({
            "type": "choice",
            "instructions": to_text(instructions),
            "criteria": options
                .iter()
                .map(|(option, description)| (option.clone(), if description.is_null() { Value::Null } else { to_text(description).into() }))
                .collect::<Map<_, _>>(),
        }),
        Question::Score { instructions, levels } => json!({
            "type": "score",
            "instructions": to_text(instructions),
            "criteria": levels.iter().map(to_text).collect::<Vec<_>>(),
        }),
    }
}

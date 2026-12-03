//! PHP's `TypeSafeGateway`: TypeSafe's System One endpoint (`AnswersQuestions`), with image
//! attachments sent as referenced base64 assets.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use indexmap::IndexMap;
use laravel::http::client::PendingRequest;
use serde_json::{Map, Value};

use crate::classification::{ClassificationAttachment, ClassificationGateway, ClassificationResponse, Question, map_answer, map_question, resolve_inline_image};
use crate::gateway::http::{FailoverErrors, create_client, with_error_handling};
use crate::lab::Lab;
use crate::providers::Provider;
use crate::responses::data::{Meta, TextUsage};
use crate::Error;

const FORMATS: &[(&str, &str)] = &[("image/jpeg", "JPEG"), ("image/png", "PNG")];

/// Answers classification questions with TypeSafe's System One.
#[derive(Debug, Clone, Default)]
pub struct TypeSafeGateway;

impl FailoverErrors for TypeSafeGateway {
    fn overloaded_status_codes(&self) -> &[u16] {
        &[529, 502, 503, 504, 520, 522, 524]
    }
}

impl TypeSafeGateway {
    fn client(provider: &Provider, timeout: u64) -> PendingRequest {
        let config = provider.config();
        let base = config.get("url").and_then(Value::as_str).unwrap_or("https://api.typesafe.ai/v1").trim_end_matches('/');
        create_client(
            base,
            &[
                ("Authorization", format!("Bearer {}", provider.key().unwrap_or_default())),
                ("Content-Type", "application/json".to_string()),
            ],
            config.get("headers").and_then(Value::as_object),
            Some(timeout),
        )
    }
}

#[async_trait::async_trait]
impl ClassificationGateway for TypeSafeGateway {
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
        let mut state = state.clone();
        let mut headers = Map::new();

        if !attachments.is_empty() {
            let references: Vec<(Option<&str>, String)> = attachments.iter().map(|(name, _)| (name.as_deref(), crate::support::uuid())).collect();
            state = state_with_images(&state, &references)?;
            let mut assets = Map::new();
            for ((_, reference), (_, attachment)) in references.iter().zip(attachments) {
                let (bytes, mime) = resolve_inline_image(attachment, "TypeSafe decisions", FORMATS).await?;
                let mut asset = attachment.provider_options(Lab::TypeSafe.as_str());
                asset.insert("type".into(), "image".into());
                asset.insert("format".into(), (if mime == "image/png" { "png" } else { "jpg" }).into());
                asset.insert("data_base64".into(), STANDARD.encode(bytes).into());
                assets.insert(reference.clone(), Value::Object(asset));
            }
            body.insert("assets".into(), Value::Object(assets));
            headers.insert("TypeSafe-Danger-Zone-Images".into(), "true".into());
        }
        let provider = provider.with_headers(&headers);

        body.insert("model".into(), model.into());
        body.insert("state".into(), state);
        body.insert("questions".into(), Value::Object(questions.iter().map(|(name, question)| (name.clone(), map_question(question))).collect()));

        let request = Self::client(&provider, timeout).post("systemone").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().unwrap_or_default();

        let mut answers = IndexMap::new();
        for (key, answer) in data.get("answers").and_then(Value::as_object).into_iter().flatten() {
            if let Some(mapped) = map_answer(answer, questions.get(key)) {
                answers.insert(key.clone(), mapped);
            }
        }

        let usage = TextUsage {
            input_tokens: data.pointer("/usage/input_tokens").and_then(Value::as_u64).unwrap_or(0),
            output_tokens: data.pointer("/usage/output_tokens").and_then(Value::as_u64).unwrap_or(0),
            ..Default::default()
        };
        // The checkpoint a routing server such as laya-serve chose, else the model that answered.
        let model = data.pointer("/routing/model").or_else(|| data.get("model")).and_then(Value::as_str).unwrap_or(model);
        Ok(ClassificationResponse::new(answers, usage, Meta::new(provider.name(), model)).with_raw_response(&response))
    }
}

/// PHP's `stateWithImages()`: in a text or list state, each reference follows the items, labelled
/// by its attachment's name; a structured state gains each named reference under its name and
/// the unnamed ones as a list under `images`.
fn state_with_images(state: &Value, references: &[(Option<&str>, String)]) -> Result<Value, Error> {
    let Value::Object(state) = state else {
        let mut items = match state {
            Value::Array(items) => items.clone(),
            other => vec![other.clone()],
        };
        items.extend(references.iter().map(|(name, reference)| match name {
            Some(name) => format!("{name}: {reference}").into(),
            None => Value::String(reference.clone()),
        }));
        return Ok(Value::Array(items));
    };

    let mut images: Map<String, Value> =
        references.iter().filter_map(|(name, reference)| Some(((*name)?.to_string(), Value::String(reference.clone())))).collect();
    let unnamed: Vec<Value> = references.iter().filter(|(name, _)| name.is_none()).map(|(_, reference)| reference.clone().into()).collect();
    if !unnamed.is_empty() {
        images.insert("images".into(), unnamed.into());
    }

    let duplicates: Vec<&str> = state.keys().filter(|key| images.contains_key(*key)).map(String::as_str).collect();
    if !duplicates.is_empty() {
        return Err(Error::invalid(format!(
            "TypeSafe adds images to a structured state under their attachment names, or [images] when unnamed; [{}] already in the state.",
            duplicates.join(", ")
        )));
    }

    let mut merged = state.clone();
    merged.extend(images);
    Ok(Value::Object(merged))
}

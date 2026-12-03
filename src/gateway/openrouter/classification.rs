//! PHP's `OpenRouterClassificationGateway`: the decisions API (`AnswersQuestions`), with image
//! attachments appended to the state as data URL image parts.

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use indexmap::IndexMap;
use serde_json::{Map, Value, json};

use crate::classification::{ClassificationAttachment, ClassificationGateway, ClassificationResponse, Question, map_answer, resolve_inline_image};
use crate::gateway::http::{FailoverErrors, with_error_handling};
use crate::lab::Lab;
use crate::providers::Provider;
use crate::responses::data::{Meta, TextUsage};
use crate::Error;

const FORMATS: &[(&str, &str)] = &[("image/jpeg", "JPEG"), ("image/png", "PNG"), ("image/webp", "WebP")];

/// Answers classification questions with OpenRouter's decisions API.
#[derive(Debug, Clone, Default)]
pub struct OpenRouterClassificationGateway;

impl FailoverErrors for OpenRouterClassificationGateway {}

#[async_trait::async_trait]
impl ClassificationGateway for OpenRouterClassificationGateway {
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
        let state = if attachments.is_empty() { state.clone() } else { state_with_images(state, attachments).await? };

        let mut body = provider_options.clone();
        body.insert("model".into(), model.into());
        body.insert("state".into(), state);
        body.insert("questions".into(), Value::Object(questions.iter().map(|(name, question)| (name.clone(), map_question(question))).collect()));

        // The decisions API is served outside of the versioned API.
        let base = super::base_url(provider);
        let base = base.strip_suffix("/v1").unwrap_or(&base);
        let request = super::client(provider, base, Some(timeout)).post("alpha/decisions").json(&body);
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
        let model = data.get("model").and_then(Value::as_str).unwrap_or(model);
        Ok(ClassificationResponse::new(answers, usage, Meta::new(provider.name(), model)).with_raw_response(&response))
    }
}

/// PHP's `stateWithImages()`: the items of a list state, or the state itself, followed by each
/// image, a named image preceded by its name.
async fn state_with_images(state: &Value, attachments: &[ClassificationAttachment]) -> Result<Value, Error> {
    let mut items = match state {
        Value::Array(items) => items.clone(),
        other => vec![other.clone()],
    };
    for (name, attachment) in attachments {
        if let Some(name) = name {
            items.push(format!("{name}:").into());
        }
        let (bytes, mime) = resolve_inline_image(attachment, "OpenRouter decisions", FORMATS).await?;
        let mut part = attachment.provider_options(Lab::OpenRouter.as_str());
        part.insert("type".into(), "image_url".into());
        part.insert("image_url".into(), json!({"url": format!("data:{mime};base64,{}", STANDARD.encode(bytes))}));
        items.push(Value::Object(part));
    }
    Ok(Value::Array(items))
}

/// PHP's `AnswersQuestions::mapQuestion()`.
fn map_question(question: &Question) -> Value {
    match question {
        Question::Boolean { instructions, criteria } => {
            let mut mapped = json!({"type": "noul", "instructions": instructions});
            if let Some(criteria) = criteria {
                mapped["criteria"] = Value::Object(criteria.clone());
            }
            mapped
        }
        Question::Choice { instructions, options } => json!({"type": "choice", "instructions": instructions, "criteria": options}),
        Question::Score { instructions, levels } => json!({"type": "score", "instructions": instructions, "criteria": levels}),
    }
}

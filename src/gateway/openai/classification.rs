//! PHP's `OpenAiClassificationGateway`: OpenAI's `decisions` endpoint, also served on an
//! OpenAI-compatible URL by `OpenAiCompatibleClassificationGateway`, which extends it with only a
//! different client.

use std::collections::BTreeMap;

use indexmap::IndexMap;
use serde_json::{Map, Value, json};

use laravel::http::client::PendingRequest;

use crate::classification::{
    Answer, BooleanAnswer, ChoiceAnswer, ClassificationAttachment, ClassificationGateway, ClassificationResponse, Question, ScoreAnswer,
    resolve_inline_image, state_text,
};
use crate::gateway::http::{FailoverErrors, with_error_handling};
use crate::lab::Lab;
use crate::providers::Provider;
use crate::responses::data::{Meta, TextUsage};
use crate::Error;

const FORMATS: &[(&str, &str)] = &[("image/jpeg", "JPEG"), ("image/png", "PNG"), ("image/gif", "GIF"), ("image/webp", "WebP")];

/// Answers classification questions with OpenAI's `decisions` endpoint.
#[derive(Debug, Clone, Default)]
pub struct OpenAiClassificationGateway;

impl FailoverErrors for OpenAiClassificationGateway {}

/// Answers classification questions with an OpenAI-compatible `decisions` endpoint.
#[derive(Debug, Clone, Default)]
pub struct OpenAiCompatibleClassificationGateway;

impl FailoverErrors for OpenAiCompatibleClassificationGateway {}

/// A gateway that serves the `decisions` endpoint through its own client.
pub(crate) trait DecisionsClient: FailoverErrors + Clone + Send + Sync + 'static {
    fn decisions_client(provider: &Provider, timeout: u64) -> Result<PendingRequest, Error>;
}

impl DecisionsClient for OpenAiClassificationGateway {
    fn decisions_client(provider: &Provider, timeout: u64) -> Result<PendingRequest, Error> {
        Ok(super::OpenAiGateway::client(provider, Some(timeout)))
    }
}

impl DecisionsClient for OpenAiCompatibleClassificationGateway {
    fn decisions_client(provider: &Provider, timeout: u64) -> Result<PendingRequest, Error> {
        crate::gateway::openai_compatible::OpenAiCompatibleGateway::http(provider, Some(timeout))
    }
}

#[async_trait::async_trait]
impl<G: DecisionsClient> ClassificationGateway for G {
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
        let input = map_input(state, attachments).await?;

        let mut body = provider_options.clone();
        body.insert("model".into(), model.into());
        body.insert("input".into(), input);
        body.insert("questions".into(), questions.iter().map(|(name, question)| map_question(name, question)).collect::<Vec<_>>().into());

        let request = Self::decisions_client(provider, timeout)?.post("decisions").json(&body);
        let response = with_error_handling(self, provider.name(), request).await?;
        let data: Value = response.json().unwrap_or_default();

        let mut answers = IndexMap::new();
        for answer in data.get("answers").and_then(Value::as_array).into_iter().flatten() {
            let Some(key) = answer.get("name").and_then(Value::as_str) else { continue };
            if let Some(mapped) = map_answer(answer, questions.get(key)) {
                answers.insert(key.to_string(), mapped);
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

/// PHP's `mapInput()`: the text alone, or a user message with the images inline.
async fn map_input(state: &Value, attachments: &[ClassificationAttachment]) -> Result<Value, Error> {
    let text = state_text(state);
    if attachments.is_empty() {
        return Ok(text.into());
    }
    let mut content = vec![json!({"type": "input_text", "text": text})];
    for (name, attachment) in attachments {
        if let Some(name) = name {
            content.push(json!({"type": "input_text", "text": format!("{name}:")}));
        }
        use base64::Engine;
        let (bytes, mime) = resolve_inline_image(attachment, "OpenAI decisions", FORMATS).await?;
        let mut part = attachment.provider_options(Lab::OpenAI.as_str());
        part.insert("type".into(), "input_image".into());
        part.insert("image_url".into(), format!("data:{mime};base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes)).into());
        content.push(Value::Object(part));
    }
    Ok(json!([{"role": "user", "content": content}]))
}

/// PHP's `mapQuestion()`.
fn map_question(name: &str, question: &Question) -> Value {
    match question {
        Question::Boolean { instructions, criteria } => {
            let mut text = state_text(instructions);
            for (case, description) in criteria.iter().flatten() {
                let mut case = case.clone();
                if let Some(first) = case.get_mut(0..1) {
                    first.make_ascii_uppercase();
                }
                text.push_str(&format!("\n\n{case}: {}", state_text(description)));
            }
            json!({"type": "predicate", "name": name, "instructions": text})
        }
        Question::Choice { instructions, options } => json!({
            "type": "choice",
            "name": name,
            "instructions": state_text(instructions),
            "choices": options
                .iter()
                .map(|(value, description)| {
                    let mut choice = json!({"value": value});
                    if !description.is_null() {
                        choice["description"] = state_text(description).into();
                    }
                    choice
                })
                .collect::<Vec<_>>(),
        }),
        Question::Score { instructions, levels } => json!({
            "type": "score",
            "name": name,
            "instructions": state_text(instructions),
            "levels": levels.iter().map(map_level).collect::<Vec<_>>(),
        }),
    }
}

/// PHP's `mapLevel()`.
fn map_level(level: &Value) -> Value {
    match level.get("label").and_then(Value::as_str) {
        Some(label) if level.is_object() => {
            let mut mapped = json!({"label": label});
            if let Some(description) = level.get("description").filter(|d| !d.is_null()) {
                mapped["description"] = state_text(description).into();
            }
            mapped
        }
        _ => json!({"label": state_text(level)}),
    }
}

/// PHP's `mapAnswer()`: refusals and unknown answer types are skipped.
fn map_answer(answer: &Value, question: Option<&Question>) -> Option<Answer> {
    let probabilities: Vec<&Value> = answer.get("probabilities").and_then(Value::as_array).into_iter().flatten().collect();
    let level = |value: &Value| value.get("value").and_then(|v| v.as_i64().or_else(|| v.as_f64().map(|f| f as i64)).or_else(|| v.as_str()?.parse().ok()));
    let confidence = answer.get("confidence").and_then(Value::as_f64);

    match answer.get("type").and_then(Value::as_str)? {
        "predicate" => Some(Answer::Boolean(BooleanAnswer::new(answer.get("probability")?.as_f64()?))),
        "choice" => Some(Answer::Choice(ChoiceAnswer::new(
            state_text(answer.get("choice")?),
            probabilities
                .iter()
                .filter_map(|p| Some((state_text(p.get("value")?), p.get("probability").and_then(Value::as_f64).unwrap_or(0.0)))),
            confidence,
        ))),
        "score" => {
            let legend: BTreeMap<i64, Value> = match question {
                Some(Question::Score { levels, .. }) => levels.iter().cloned().enumerate().map(|(i, v)| (i as i64, v)).collect(),
                _ => probabilities.iter().filter_map(|p| Some((level(p)?, p.get("label").cloned().unwrap_or(Value::Null)))).collect(),
            };
            Some(Answer::Score(ScoreAnswer {
                score: answer.get("score")?.as_f64()?,
                probabilities: probabilities.iter().filter_map(|p| Some((level(p)?, p.get("probability").and_then(Value::as_f64).unwrap_or(0.0)))).collect(),
                legend,
                confidence,
            }))
        }
        _ => None,
    }
}

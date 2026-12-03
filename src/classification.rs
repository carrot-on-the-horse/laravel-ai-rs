//! PHP's `Laravel\Ai\Classification`: answering typed questions about some state, with fakes.
//!
//! ```ignore
//! let response = Classification::of("Stripe connect keeps failing, help ASAP")
//!     .question("is_urgent", Question::boolean("Does this message convey urgency?"))
//!     .question("department", Question::choice("Which team?", json!({"billing": null, "technical": null}))?)
//!     .classify()
//!     .await?;
//! if response.boolean("is_urgent")?.is_true(0.5) { ... }
//! ```
//!
//! Questions are typed by [`Question`], so PHP's check for questions without string keys
//! has no Rust counterpart.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::agent::ProviderSelection;
use crate::files::File;
use crate::manager::AiManager;
use crate::provider_options::ForProvider;
use crate::providers::Provider;
use crate::responses::RawResponse;
use crate::responses::data::{Meta, TextUsage};
use crate::Error;

/// PHP's `Boolean`, `Choice` and `Score` questions. Instructions and descriptions are text,
/// or structured data that providers receive as JSON.
#[derive(Debug, Clone, PartialEq)]
pub enum Question {
    Boolean { instructions: Value, criteria: Option<Map<String, Value>> },
    Choice { instructions: Value, options: Map<String, Value> },
    Score { instructions: Value, levels: Vec<Value> },
}

impl Question {
    /// A yes or no question.
    pub fn boolean(instructions: impl Into<Value>) -> Question {
        Question::Boolean { instructions: instructions.into(), criteria: None }
    }

    /// A yes or no question with descriptions of the `true` and `false` cases.
    pub fn boolean_with(instructions: impl Into<Value>, criteria: Value) -> Result<Question, Error> {
        let criteria = match criteria {
            Value::Object(criteria) => criteria,
            _ => return Err(Error::invalid(r#"Boolean criteria may only describe the "true" and "false" cases."#)),
        };
        if criteria.keys().any(|key| key != "true" && key != "false") {
            return Err(Error::invalid(r#"Boolean criteria may only describe the "true" and "false" cases."#));
        }
        Ok(Question::Boolean { instructions: instructions.into(), criteria: Some(criteria) })
    }

    /// One of at least two options, keyed by name, each with an optional description.
    pub fn choice(instructions: impl Into<Value>, options: Value) -> Result<Question, Error> {
        let options = match options {
            Value::Object(options) => options,
            Value::Array(list) if list.len() < 2 => return Err(Error::invalid("A choice question requires at least two options.")),
            _ => return Err(Error::invalid("Choice options must be keyed by option name.")),
        };
        if options.len() < 2 {
            return Err(Error::invalid("A choice question requires at least two options."));
        }
        Ok(Question::Choice { instructions: instructions.into(), options })
    }

    /// A score across a list of at least two levels, from 0.
    pub fn score(instructions: impl Into<Value>, levels: Value) -> Result<Question, Error> {
        match levels {
            Value::Array(levels) if levels.len() >= 2 => Ok(Question::Score { instructions: instructions.into(), levels }),
            _ => Err(Error::invalid("A score question requires a list of at least two levels.")),
        }
    }

    /// PHP's `Question::toArray()`.
    pub fn to_value(&self) -> Value {
        match self {
            Question::Boolean { instructions, criteria } => {
                let mut value = serde_json::json!({"type": "boolean", "instructions": instructions});
                if let Some(criteria) = criteria {
                    value["criteria"] = Value::Object(criteria.clone());
                }
                value
            }
            Question::Choice { instructions, options } => serde_json::json!({"type": "choice", "instructions": instructions, "options": options}),
            Question::Score { instructions, levels } => serde_json::json!({"type": "score", "instructions": instructions, "levels": levels}),
        }
    }
}

/// PHP's `BooleanAnswer`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BooleanAnswer {
    pub probability: f64,
}

impl BooleanAnswer {
    pub fn new(probability: f64) -> Self {
        Self { probability }
    }

    /// Whether the probability reaches the threshold (PHP's default is 0.5).
    pub fn is_true(&self, threshold: f64) -> bool {
        self.probability >= threshold
    }
}

/// PHP's `ChoiceAnswer`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChoiceAnswer {
    pub choice: String,
    pub probabilities: IndexMap<String, f64>,
    pub confidence: Option<f64>,
}

impl ChoiceAnswer {
    pub fn new(choice: impl Into<String>, probabilities: impl IntoIterator<Item = (impl Into<String>, f64)>, confidence: Option<f64>) -> Self {
        Self { choice: choice.into(), probabilities: probabilities.into_iter().map(|(k, v)| (k.into(), v)).collect(), confidence }
    }

    pub fn probability_of(&self, option: &str) -> f64 {
        self.probabilities.get(option).copied().unwrap_or(0.0)
    }
}

/// PHP's `ScoreAnswer`: the score, each level's probability, and each level's description.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoreAnswer {
    pub score: f64,
    pub probabilities: BTreeMap<i64, f64>,
    pub legend: BTreeMap<i64, Value>,
    pub confidence: Option<f64>,
}

impl ScoreAnswer {
    /// The most probable level, else the rounded score.
    pub fn level(&self) -> i64 {
        let mut best: Option<(i64, f64)> = None;
        for (&level, &p) in &self.probabilities {
            if best.is_none_or(|(_, max)| p > max) {
                best = Some((level, p));
            }
        }
        best.map_or(self.score.round() as i64, |(level, _)| level)
    }

    /// The legend entry of the level.
    pub fn label(&self) -> Option<&Value> {
        self.legend.get(&self.level())
    }

    /// The score scaled to `[0, 1]`.
    pub fn normalized(&self) -> f64 {
        if self.legend.len() > 1 { self.score / (self.legend.len() - 1) as f64 } else { 0.0 }
    }
}

/// PHP's `Answer`.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub enum Answer {
    Boolean(BooleanAnswer),
    Choice(ChoiceAnswer),
    Score(ScoreAnswer),
}

impl<'de> Deserialize<'de> for Answer {
    /// Reads back what `Serialize` writes: a boolean answer has `probability`, a choice answer
    /// has `choice`, and a score answer has neither. Written by hand because serde's untagged
    /// enums can't read floats when serde_json's `arbitrary_precision` feature is on.
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        use serde::de::Error as _;
        let value = Value::deserialize(deserializer)?;
        let answer = if value.get("probability").is_some() {
            serde_json::from_value(value).map(Answer::Boolean)
        } else if value.get("choice").is_some() {
            serde_json::from_value(value).map(Answer::Choice)
        } else {
            serde_json::from_value(value).map(Answer::Score)
        };
        answer.map_err(D::Error::custom)
    }
}

impl Answer {
    pub fn as_boolean(&self) -> Option<&BooleanAnswer> {
        if let Answer::Boolean(answer) = self { Some(answer) } else { None }
    }

    pub fn as_choice(&self) -> Option<&ChoiceAnswer> {
        if let Answer::Choice(answer) = self { Some(answer) } else { None }
    }

    pub fn as_score(&self) -> Option<&ScoreAnswer> {
        if let Answer::Score(answer) = self { Some(answer) } else { None }
    }
}

impl From<BooleanAnswer> for Answer {
    fn from(answer: BooleanAnswer) -> Self {
        Answer::Boolean(answer)
    }
}

impl From<ChoiceAnswer> for Answer {
    fn from(answer: ChoiceAnswer) -> Self {
        Answer::Choice(answer)
    }
}

impl From<ScoreAnswer> for Answer {
    fn from(answer: ScoreAnswer) -> Self {
        Answer::Score(answer)
    }
}

/// PHP's `ClassificationResponse`: an answer for each question, keyed like the questions.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ClassificationResponse {
    pub answers: IndexMap<String, Answer>,
    pub usage: TextUsage,
    pub meta: Meta,
    #[serde(skip)]
    pub raw: Option<RawResponse>,
}

impl ClassificationResponse {
    pub fn new(answers: IndexMap<String, Answer>, usage: TextUsage, meta: Meta) -> Self {
        Self { answers, usage, meta, raw: None }
    }

    pub fn with_raw_response(mut self, raw: impl Into<RawResponse>) -> Self {
        self.raw = Some(raw.into());
        self
    }

    pub fn answer(&self, key: &str) -> Result<&Answer, Error> {
        self.answers.get(key).ok_or_else(|| Error::invalid(format!("No answer was returned for question [{key}].")))
    }

    pub fn boolean(&self, key: &str) -> Result<&BooleanAnswer, Error> {
        self.answer(key)?.as_boolean().ok_or_else(|| Error::invalid(format!("The answer to question [{key}] is not a boolean answer.")))
    }

    pub fn choice(&self, key: &str) -> Result<&ChoiceAnswer, Error> {
        self.answer(key)?.as_choice().ok_or_else(|| Error::invalid(format!("The answer to question [{key}] is not a choice answer.")))
    }

    pub fn score(&self, key: &str) -> Result<&ScoreAnswer, Error> {
        self.answer(key)?.as_score().ok_or_else(|| Error::invalid(format!("The answer to question [{key}] is not a score answer.")))
    }

    pub fn len(&self) -> usize {
        self.answers.len()
    }

    pub fn is_empty(&self) -> bool {
        self.answers.is_empty()
    }

    pub fn iter(&self) -> indexmap::map::Iter<'_, String, Answer> {
        self.answers.iter()
    }
}

/// A classification attachment, optionally labelled by name.
pub type ClassificationAttachment = (Option<String>, File);

/// PHP's `ClassificationPrompt`: what a fake gateway and assertions see.
#[derive(Debug, Clone)]
pub struct ClassificationPrompt {
    pub state: Value,
    pub questions: IndexMap<String, Question>,
    pub provider: Arc<Provider>,
    pub model: String,
    pub timeout: u64,
    pub provider_options: Map<String, Value>,
    pub attachments: Vec<ClassificationAttachment>,
}

impl ClassificationPrompt {
    pub fn contains(&self, needle: &str) -> bool {
        state_text(&self.state).contains(needle)
    }

    pub fn asks(&self, key: &str) -> bool {
        self.questions.contains_key(key)
    }

    pub fn count(&self) -> usize {
        self.questions.len()
    }
}

/// State as text: a string as is, structured state as JSON.
pub(crate) fn state_text(state: &Value) -> String {
    match state {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// PHP's `ClassificationGateway`.
#[async_trait::async_trait]
pub trait ClassificationGateway: Send + Sync {
    #[allow(clippy::too_many_arguments)]
    async fn classify(
        &self,
        provider: &Provider,
        model: &str,
        state: &Value,
        questions: &IndexMap<String, Question>,
        timeout: u64,
        provider_options: &Map<String, Value>,
        attachments: &[ClassificationAttachment],
    ) -> Result<ClassificationResponse, Error>;
}

/// PHP's `Classification` facade.
pub struct Classification;

impl Classification {
    /// Start a classification of text, or of structured state sent as JSON.
    pub fn of(state: impl Into<Value>) -> PendingClassification {
        PendingClassification::new(state.into())
    }

    #[track_caller]
    pub fn fake(responses: impl Into<FakeClassificationResponses>) -> Arc<FakeClassificationGateway> {
        AiManager::current().fake_classification(FakeClassificationGateway::new(responses.into()))
    }

    #[track_caller]
    pub fn is_faked() -> bool {
        AiManager::current().classification_fake().is_some()
    }

    #[track_caller]
    pub fn recorded() -> Vec<ClassificationPrompt> {
        AiManager::current().recorded_classifications()
    }

    #[track_caller]
    pub fn assert_classified(callback: impl Fn(&ClassificationPrompt) -> bool) {
        assert!(Self::recorded().iter().any(callback), "An expected classification was not recorded.");
    }

    #[track_caller]
    pub fn assert_not_classified(callback: impl Fn(&ClassificationPrompt) -> bool) {
        assert!(!Self::recorded().iter().any(callback), "An unexpected classification was recorded.");
    }

    #[track_caller]
    pub fn assert_nothing_classified() {
        assert!(Self::recorded().is_empty(), "Unexpected classifications were recorded.");
    }
}

/// PHP's `PendingClassification`: add questions, then `.classify().await`.
#[must_use = "nothing is classified until `classify()` is awaited"]
#[derive(Clone)]
pub struct PendingClassification {
    state: Value,
    attachments: Vec<ClassificationAttachment>,
    questions: IndexMap<String, Question>,
    timeout: u64,
    provider: Option<ProviderSelection>,
    model: Option<String>,
    provider_options: ForProvider,
    headers: ForProvider,
}

impl PendingClassification {
    fn new(state: Value) -> Self {
        Self {
            state,
            attachments: Vec::new(),
            questions: IndexMap::new(),
            timeout: 30,
            provider: None,
            model: None,
            provider_options: ForProvider::None,
            headers: ForProvider::None,
        }
    }

    /// Images to classify along with the state.
    pub fn attachments(mut self, attachments: impl IntoIterator<Item = impl Into<File>>) -> Self {
        self.attachments.extend(attachments.into_iter().map(|file| (None, file.into())));
        self
    }

    /// An image labelled by name, as PHP's string-keyed attachments.
    pub fn attachment_named(mut self, name: impl Into<String>, attachment: impl Into<File>) -> Self {
        self.attachments.push((Some(name.into()), attachment.into()));
        self
    }

    pub fn question(mut self, key: impl Into<String>, question: Question) -> Self {
        self.questions.insert(key.into(), question);
        self
    }

    pub fn questions(mut self, questions: impl IntoIterator<Item = (impl Into<String>, Question)>) -> Self {
        for (key, question) in questions {
            self.questions.insert(key.into(), question);
        }
        self
    }

    pub fn timeout(mut self, seconds: u64) -> Self {
        self.timeout = seconds;
        self
    }

    pub fn provider(mut self, provider: impl Into<ProviderSelection>) -> Self {
        self.provider = Some(provider.into());
        self
    }

    pub fn model(mut self, model: impl Into<String>) -> Self {
        self.model = Some(model.into());
        self
    }

    pub fn with_provider_options(mut self, options: Value) -> Self {
        self.provider_options = ForProvider::Fixed(crate::provider_options::object(options));
        self
    }

    pub fn with_provider_options_using(mut self, resolve: impl Fn(&Provider) -> Option<Value> + Send + Sync + 'static) -> Self {
        self.provider_options = ForProvider::Resolved(Arc::new(resolve));
        self
    }

    pub fn with_headers(mut self, headers: Value) -> Self {
        self.headers = ForProvider::Fixed(crate::provider_options::object(headers));
        self
    }

    pub fn with_headers_using(mut self, resolve: impl Fn(&Provider) -> Option<Value> + Send + Sync + 'static) -> Self {
        self.headers = ForProvider::Resolved(Arc::new(resolve));
        self
    }

    pub async fn classify(self) -> Result<ClassificationResponse, Error> {
        let blank = match &self.state {
            Value::Null => true,
            Value::String(text) => text.trim().is_empty(),
            Value::Array(list) => list.is_empty(),
            Value::Object(map) => map.is_empty(),
            _ => false,
        };
        if blank {
            return Err(Error::invalid("A non-blank state is required to classify."));
        }
        if self.questions.is_empty() {
            return Err(Error::invalid("At least one question is required to classify."));
        }
        let manager = AiManager::current();
        let providers: Vec<(String, Option<String>)> = match self.provider.clone() {
            None => vec![(manager.config().default_for_classification.clone(), self.model.clone())],
            Some(ProviderSelection::One(name)) => vec![(name, self.model.clone())],
            Some(ProviderSelection::Failover(list)) => list,
        };
        let attempts = providers.len();
        let mut last_error = None;
        for (index, (name, model)) in providers.into_iter().enumerate() {
            let provider = manager.text_provider(&name)?;
            if !provider.supports_classification() {
                return Err(Error::Logic(format!("Provider [{}] does not support classification.", provider.name())));
            }
            let options = self.provider_options.resolve(&provider);
            let headers = self.headers.resolve(&provider);
            let model = match model {
                Some(model) => model,
                None => provider.default_classification_model()?,
            };
            let provider = Arc::new(provider.with_headers(&headers));
            let prompt = ClassificationPrompt {
                state: self.state.clone(),
                questions: self.questions.clone(),
                provider: provider.clone(),
                model,
                timeout: self.timeout,
                provider_options: options,
                attachments: self.attachments.clone(),
            };
            match provider_classification(&manager, prompt).await {
                Ok(response) => return Ok(response),
                Err(error) if error.is_failoverable() && index + 1 < attempts => last_error = Some(error),
                Err(error) => return Err(error),
            }
        }
        Err(last_error.unwrap_or_else(|| Error::Runtime("No AI providers were configured.".into())))
    }
}

impl std::future::IntoFuture for PendingClassification {
    type Output = Result<ClassificationResponse, Error>;
    type IntoFuture = std::pin::Pin<Box<dyn std::future::Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.classify())
    }
}

/// PHP's `Classifies::classify()`.
async fn provider_classification(manager: &AiManager, prompt: ClassificationPrompt) -> Result<ClassificationResponse, Error> {
    if !prompt.attachments.is_empty() && !prompt.provider.supports_classification_attachments() {
        return Err(Error::Logic(format!("Provider [{}] does not support classification attachments.", prompt.provider.name())));
    }
    crate::events::reporting(&prompt, attempt_classification(manager, &prompt)).await
}

async fn attempt_classification(manager: &AiManager, prompt: &ClassificationPrompt) -> Result<ClassificationResponse, Error> {
    let provider = prompt.provider.clone();
    if let Some(fake) = manager.classification_fake() {
        manager.record_classification(prompt.clone());
        return fake.classify(prompt);
    }
    let gateway = crate::drivers::classification_gateway(provider.driver())
        .ok_or_else(|| Error::Logic(format!("Provider [{}] does not support classification.", provider.name())))?;
    gateway
        .classify(
            &provider,
            &prompt.model,
            &prompt.state,
            &prompt.questions,
            prompt.timeout,
            &prompt.provider_options,
            &prompt.attachments,
        )
        .await
}

/// PHP's `AnswersQuestions::mapQuestion()`.
pub(crate) fn map_question(question: &Question) -> Value {
    match question {
        Question::Boolean { instructions, criteria } => {
            let mut mapped = serde_json::json!({"type": "noul", "instructions": instructions});
            if let Some(criteria) = criteria {
                mapped["criteria"] = Value::Object(criteria.clone());
            }
            mapped
        }
        Question::Choice { instructions, options } => serde_json::json!({"type": "choice", "instructions": instructions, "criteria": options}),
        Question::Score { instructions, levels } => serde_json::json!({"type": "score", "instructions": instructions, "criteria": levels}),
    }
}

/// PHP's `AnswersQuestions::mapAnswer()`: a provider's answer, or `None` for unknown types.
pub(crate) fn map_answer(answer: &Value, question: Option<&Question>) -> Option<Answer> {
    let number = |key: &str| answer.get(key).and_then(Value::as_f64);
    let integer_keys = |levels: &Value| -> BTreeMap<i64, Value> {
        match levels {
            Value::Array(list) => list.iter().enumerate().map(|(i, v)| (i as i64, v.clone())).collect(),
            Value::Object(map) => map.iter().map(|(k, v)| (k.parse::<f64>().map_or(0, |n| n as i64), v.clone())).collect(),
            _ => BTreeMap::new(),
        }
    };
    match answer.get("type").and_then(Value::as_str)? {
        "noul" => Some(Answer::Boolean(BooleanAnswer::new(number("noul")?))),
        "choice" => Some(Answer::Choice(ChoiceAnswer {
            choice: answer.get("choice").and_then(Value::as_str)?.to_string(),
            probabilities: answer
                .get("probabilities")
                .and_then(Value::as_object)
                .into_iter()
                .flatten()
                .map(|(k, v)| (k.clone(), v.as_f64().unwrap_or(0.0)))
                .collect(),
            confidence: number("confidence"),
        })),
        "score" => {
            let legend = match question {
                Some(Question::Score { levels, .. }) => integer_keys(&Value::Array(levels.clone())),
                _ => integer_keys(answer.get("legend").unwrap_or(&Value::Null)),
            };
            Some(Answer::Score(ScoreAnswer {
                score: number("score")?,
                probabilities: integer_keys(answer.get("probabilities").unwrap_or(&Value::Null))
                    .into_iter()
                    .map(|(k, v)| (k, v.as_f64().unwrap_or(0.0)))
                    .collect(),
                legend,
                confidence: number("confidence"),
            }))
        }
        _ => None,
    }
}

type ClassificationResponder = dyn Fn(&ClassificationPrompt) -> Result<FakeClassificationResponse, Error> + Send + Sync;

/// One fake response: answers for some questions (the rest are generated), a whole
/// response, or a closure given the prompt.
#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
pub enum FakeClassificationResponse {
    Answers(IndexMap<String, Answer>),
    Response(ClassificationResponse),
    Using(Arc<ClassificationResponder>),
}

impl FakeClassificationResponse {
    pub fn answers(answers: impl IntoIterator<Item = (impl Into<String>, impl Into<Answer>)>) -> Self {
        FakeClassificationResponse::Answers(answers.into_iter().map(|(k, v)| (k.into(), v.into())).collect())
    }

    pub fn using<R: Into<FakeClassificationResponse>>(respond: impl Fn(&ClassificationPrompt) -> R + Send + Sync + 'static) -> Self {
        FakeClassificationResponse::Using(Arc::new(move |prompt| Ok(respond(prompt).into())))
    }

    /// A closure that may fail, like a PHP fake closure that throws.
    pub fn try_using<R: Into<FakeClassificationResponse>>(
        respond: impl Fn(&ClassificationPrompt) -> Result<R, Error> + Send + Sync + 'static,
    ) -> Self {
        FakeClassificationResponse::Using(Arc::new(move |prompt| respond(prompt).map(Into::into)))
    }
}

impl From<ClassificationResponse> for FakeClassificationResponse {
    fn from(response: ClassificationResponse) -> Self {
        FakeClassificationResponse::Response(response)
    }
}

impl From<IndexMap<String, Answer>> for FakeClassificationResponse {
    fn from(answers: IndexMap<String, Answer>) -> Self {
        FakeClassificationResponse::Answers(answers)
    }
}

/// The responses a fake gives, in order, or one closure for every classification.
#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
pub enum FakeClassificationResponses {
    List(Vec<FakeClassificationResponse>),
    Each(FakeClassificationResponse),
}

impl From<()> for FakeClassificationResponses {
    fn from(_: ()) -> Self {
        FakeClassificationResponses::List(Vec::new())
    }
}

impl<R: Into<FakeClassificationResponse>> From<Vec<R>> for FakeClassificationResponses {
    fn from(responses: Vec<R>) -> Self {
        FakeClassificationResponses::List(responses.into_iter().map(Into::into).collect())
    }
}

impl From<FakeClassificationResponse> for FakeClassificationResponses {
    fn from(response: FakeClassificationResponse) -> Self {
        FakeClassificationResponses::Each(response)
    }
}

/// PHP's `FakeClassificationGateway`.
pub struct FakeClassificationGateway {
    responses: FakeClassificationResponses,
    index: AtomicUsize,
    prevent_stray: AtomicBool,
}

impl FakeClassificationGateway {
    pub fn new(responses: FakeClassificationResponses) -> Self {
        Self { responses, index: AtomicUsize::new(0), prevent_stray: AtomicBool::new(false) }
    }

    pub fn prevent_stray_classifications(&self) -> &Self {
        self.prevent_stray.store(true, Ordering::SeqCst);
        self
    }

    fn classify(&self, prompt: &ClassificationPrompt) -> Result<ClassificationResponse, Error> {
        let index = self.index.fetch_add(1, Ordering::SeqCst);
        let mut response = match &self.responses {
            FakeClassificationResponses::List(list) => list.get(index).cloned(),
            FakeClassificationResponses::Each(response) => Some(response.clone()),
        };
        if let Some(FakeClassificationResponse::Using(respond)) = &response {
            response = Some(respond(prompt)?);
        }
        let mut given = match response {
            Some(FakeClassificationResponse::Response(response)) => return Ok(response),
            Some(FakeClassificationResponse::Answers(answers)) => answers,
            Some(FakeClassificationResponse::Using(_)) => {
                return Err(Error::Runtime("A fake classification closure returned another closure.".into()));
            }
            None if self.prevent_stray.load(Ordering::SeqCst) => {
                return Err(Error::Runtime("Attempted classification without a fake response.".into()));
            }
            None => IndexMap::new(),
        };
        let answers = prompt
            .questions
            .iter()
            .map(|(key, question)| (key.clone(), given.shift_remove(key).unwrap_or_else(|| fake_answer(question))))
            .collect();
        Ok(ClassificationResponse::new(answers, TextUsage::default(), Meta::new(prompt.provider.name(), prompt.model.clone())))
    }
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

/// Random weights from 1 to 100, normalized and rounded like PHP's fake.
fn random_distribution<K: Clone>(keys: &[K]) -> Vec<(K, f64)> {
    let weights: Vec<f64> = keys.iter().map(|_| (crate::embeddings::random_unit() * 100.0).floor() + 1.0).collect();
    let total: f64 = weights.iter().sum();
    keys.iter().cloned().zip(weights.iter().map(|w| round3(w / total))).collect()
}

fn most_probable<K: Clone>(distribution: &[(K, f64)]) -> (K, f64) {
    let mut best = distribution[0].clone();
    for entry in distribution {
        if entry.1 > best.1 {
            best = entry.clone();
        }
    }
    best
}

/// PHP's `generateFakeAnswer()`: a shape-valid random answer.
fn fake_answer(question: &Question) -> Answer {
    match question {
        Question::Boolean { .. } => Answer::Boolean(BooleanAnswer::new(round3(crate::embeddings::random_unit()))),
        Question::Choice { options, .. } => {
            let keys: Vec<String> = options.keys().cloned().collect();
            let distribution = random_distribution(&keys);
            let (choice, max) = most_probable(&distribution);
            Answer::Choice(ChoiceAnswer { choice, probabilities: distribution.into_iter().collect(), confidence: Some(round3(max)) })
        }
        Question::Score { levels, .. } => {
            let keys: Vec<i64> = (0..levels.len() as i64).collect();
            let distribution = random_distribution(&keys);
            let (_, max) = most_probable(&distribution);
            let score = distribution.iter().map(|(level, p)| *level as f64 * p).sum::<f64>();
            Answer::Score(ScoreAnswer {
                score: round3(score),
                probabilities: distribution.into_iter().collect(),
                legend: levels.iter().cloned().enumerate().map(|(i, v)| (i as i64, v)).collect(),
                confidence: Some(round3(max)),
            })
        }
    }
}

/// PHP's class name for a file, as error messages show it (`Base64Image`, `ProviderDocument`, ...).
fn file_type_name(file: &File) -> String {
    use crate::files::{FileKind, FileSource};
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
    format!("{source}{kind}")
}

/// PHP's `ResolvesInlineImages::resolveInlineImage()`: an image's bytes and mime type, checked
/// against the formats an endpoint accepts (mime type to display name).
pub(crate) async fn resolve_inline_image(file: &File, endpoint: &str, formats: &[(&str, &str)]) -> Result<(Vec<u8>, String), Error> {
    use crate::files::{FileKind, FileSource};
    let inline = file.kind == FileKind::Image && !matches!(file.source, FileSource::Provider(_) | FileSource::S3 { .. });
    if !inline {
        return Err(Error::invalid(format!("{endpoint} only accept images with inline content; [{}] given.", file_type_name(file))));
    }
    let content = file.content().await?;
    let mime = match file.resolve_mime_type().await {
        Some(mime) => mime,
        None => infer::get(&content).map_or_else(|| "application/octet-stream".to_string(), |kind| kind.mime_type().to_string()),
    };
    if !formats.iter().any(|(accepted, _)| *accepted == mime) {
        let names: Vec<&str> = formats.iter().map(|(_, name)| *name).collect();
        let list = match names.as_slice() {
            [] => String::new(),
            [one] => one.to_string(),
            [first, last] => format!("{first} or {last}"),
            [init @ .., last] => format!("{}, or {last}", init.join(", ")),
        };
        return Err(Error::invalid(format!("{endpoint} only accept {list} images; [{mime}] given.")));
    }
    Ok((content, mime))
}

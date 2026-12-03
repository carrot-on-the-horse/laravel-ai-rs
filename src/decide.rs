//! PHP's `decide` macros: a yes-or-no decision about a text (`Str::decide()` and
//! `Stringable::decide()`), and a choice between the items of a collection
//! (`Collection::decide()`, PHP's `CollectionChoice`). Both are classifications with a single
//! `decision` question.

use std::future::{Future, IntoFuture};
use std::pin::Pin;
use std::sync::Arc;

use indexmap::IndexMap;
use serde::Serialize;
use serde_json::{Map, Value};

use crate::agent::ProviderSelection;
use crate::classification::{Classification, PendingClassification, Question};
use crate::Error;

/// The question key both macros ask.
const DECISION: &str = "decision";

/// Decide a yes-or-no `question` about `text` (PHP's `Str::decide($text, $question)` and
/// `str($text)->decide($question)`). Await the result for the decision.
pub fn decide(text: impl Into<String>, question: impl Into<String>) -> PendingDecision {
    PendingDecision {
        text: text.into(),
        question: question.into(),
        criteria: Map::new(),
        threshold: 0.5,
        options: Options::default(),
    }
}

/// The provider, model and timeout of a decision.
#[derive(Clone, Default)]
struct Options {
    provider: Option<ProviderSelection>,
    model: Option<String>,
    timeout: Option<u64>,
}

impl Options {
    fn apply(self, mut request: PendingClassification) -> PendingClassification {
        if let Some(timeout) = self.timeout {
            request = request.timeout(timeout);
        }
        if let Some(provider) = self.provider {
            request = request.provider(provider);
        }
        if let Some(model) = self.model {
            request = request.model(model);
        }
        request
    }
}

macro_rules! provider_options {
    () => {
        pub fn provider(mut self, provider: impl Into<ProviderSelection>) -> Self {
            self.options.provider = Some(provider.into());
            self
        }

        pub fn model(mut self, model: impl Into<String>) -> Self {
            self.options.model = Some(model.into());
            self
        }

        pub fn timeout(mut self, seconds: u64) -> Self {
            self.options.timeout = Some(seconds);
            self
        }
    };
}

#[must_use = "nothing is decided until the decision is awaited"]
pub struct PendingDecision {
    text: String,
    question: String,
    criteria: Map<String, Value>,
    threshold: f64,
    options: Options,
}

impl PendingDecision {
    /// Describe what makes the answer `true` or `false`, keyed by `"true"` and `"false"`.
    pub fn criteria<K: Into<String>, V: Into<Value>>(mut self, criteria: impl IntoIterator<Item = (K, V)>) -> Self {
        self.criteria = criteria.into_iter().map(|(k, v)| (k.into(), v.into())).collect();
        self
    }

    /// The probability the answer must reach to be `true`; `0.5` by default.
    pub fn threshold(mut self, threshold: f64) -> Self {
        self.threshold = threshold;
        self
    }

    provider_options!();

    pub async fn send(self) -> Result<bool, Error> {
        let question = if self.criteria.is_empty() {
            Question::boolean(self.question)
        } else {
            Question::boolean_with(self.question, Value::Object(self.criteria))?
        };

        let request = self.options.apply(Classification::of(self.text).question(DECISION, question));

        Ok(request.classify().await?.boolean(DECISION)?.is_true(self.threshold))
    }
}

impl IntoFuture for PendingDecision {
    type Output = Result<bool, Error>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.send())
    }
}

type Resolver<T> = Arc<dyn Fn(&T) -> Value + Send + Sync>;

/// The options offered, by name with their descriptions, and the item behind each name.
type Offered<T> = (Map<String, Value>, IndexMap<String, T>);

/// How the items are named or described: by a closure, or by fields of the item as JSON.
enum Resolve<T> {
    None,
    Using(Resolver<T>),
    Field(String),
    Fields(Vec<String>),
}

/// A choice between items (PHP's `collect($items)->decide()`), from [`choose`] or
/// [`choose_described`].
///
/// An item is named by [`CollectionChoice::by`] or [`CollectionChoice::by_field`], else by
/// itself when it serializes to a string: a string, or an enum's unit variant (by its serde
/// name, so `#[serde(rename_all = "lowercase")]` names variants like a PHP backed enum).
pub struct CollectionChoice<T> {
    items: Vec<T>,
    /// Option names mapped to descriptions, given by [`choose_described`].
    described: Option<Vec<Value>>,
    by: Resolve<T>,
    describe: Resolve<T>,
}

/// Choose between `items`.
pub fn choose<T: Serialize>(items: impl IntoIterator<Item = T>) -> CollectionChoice<T> {
    CollectionChoice { items: items.into_iter().collect(), described: None, by: Resolve::None, describe: Resolve::None }
}

/// Choose between option names, each with a description (PHP's string-keyed collection of
/// strings). The chosen name is returned.
pub fn choose_described<K: Into<String>, V: Into<String>>(options: impl IntoIterator<Item = (K, V)>) -> CollectionChoice<String> {
    let (names, descriptions) = options.into_iter().map(|(k, v)| (k.into(), Value::String(v.into()))).unzip();
    CollectionChoice { items: names, described: Some(descriptions), by: Resolve::None, describe: Resolve::None }
}

/// PHP's `data_get()` for one dotted key.
fn data_get(value: &Value, key: &str) -> Value {
    key.split('.')
        .try_fold(value, |value, segment| match value {
            Value::Object(map) => map.get(segment),
            Value::Array(list) => segment.parse::<usize>().ok().and_then(|n| list.get(n)),
            _ => None,
        })
        .cloned()
        .unwrap_or(Value::Null)
}

impl<T: Serialize> CollectionChoice<T> {
    /// Name each item with a closure.
    pub fn by(mut self, by: impl Fn(&T) -> String + Send + Sync + 'static) -> Self {
        self.by = Resolve::Using(Arc::new(move |item| Value::String(by(item))));
        self
    }

    /// Name each item by one of its fields.
    pub fn by_field(mut self, field: impl Into<String>) -> Self {
        self.by = Resolve::Field(field.into());
        self
    }

    /// Describe each item with a closure; the description may be text or structured data.
    pub fn describe<V: Into<Value>>(mut self, describe: impl Fn(&T) -> V + Send + Sync + 'static) -> Self {
        self.describe = Resolve::Using(Arc::new(move |item| describe(item).into()));
        self
    }

    /// Describe each item by one of its fields.
    pub fn describe_field(mut self, field: impl Into<String>) -> Self {
        self.describe = Resolve::Field(field.into());
        self
    }

    /// Describe each item by several of its fields, as an object keyed by field.
    pub fn describe_fields<S: Into<String>>(mut self, fields: impl IntoIterator<Item = S>) -> Self {
        self.describe = Resolve::Fields(fields.into_iter().map(Into::into).collect());
        self
    }

    /// Choose the item that best answers `question` about `text`, which may be structured.
    pub fn decide(self, question: impl Into<String>, text: impl Into<Value>) -> PendingChoice<T> {
        PendingChoice { choice: self, question: question.into(), text: text.into(), threshold: None, options: Options::default() }
    }

    fn label(&self, item: &T) -> Result<String, Error> {
        let label = match &self.by {
            Resolve::Using(by) => by(item),
            Resolve::Field(field) => data_get(&json(item)?, field),
            _ => json(item)?,
        };

        match label {
            Value::String(label) => Ok(label),
            _ => Err(Error::invalid(r#"Unable to determine an option name for the item; pass a "by" field or closure."#)),
        }
    }

    fn description(&self, item: &T) -> Result<Value, Error> {
        Ok(match &self.describe {
            Resolve::None => Value::Null,
            Resolve::Using(describe) => describe(item),
            Resolve::Field(field) => data_get(&json(item)?, field),
            Resolve::Fields(fields) => {
                let item = json(item)?;
                Value::Object(fields.iter().map(|field| (field.clone(), data_get(&item, field))).collect())
            }
        })
    }

    /// The options offered, by name, and the item behind each.
    fn options(self) -> Result<Offered<T>, Error> {
        let mut options = Map::new();
        let mut items = IndexMap::new();
        let mut descriptions = self.described.clone().map(Vec::into_iter);

        for item in &self.items {
            let name = self.label(item)?;
            if items.contains_key(&name) {
                return Err(Error::invalid(format!("Multiple items resolve to the option name [{name}].")));
            }
            let description = match descriptions.as_mut() {
                Some(descriptions) => descriptions.next().unwrap_or(Value::Null),
                None => self.description(item)?,
            };
            options.insert(name.clone(), description);
            items.insert(name, ());
        }

        let items = items.into_keys().zip(self.items).collect();
        Ok((options, items))
    }
}

fn json(item: &impl Serialize) -> Result<Value, Error> {
    serde_json::to_value(item).map_err(|e| Error::invalid(e.to_string()))
}

#[must_use = "nothing is decided until the choice is awaited"]
pub struct PendingChoice<T> {
    choice: CollectionChoice<T>,
    question: String,
    text: Value,
    threshold: Option<f64>,
    options: Options,
}

impl<T: Serialize + Send + 'static> PendingChoice<T> {
    /// The probability the chosen option must reach; below it, no item is chosen.
    pub fn threshold(mut self, threshold: f64) -> Self {
        self.threshold = Some(threshold);
        self
    }

    provider_options!();

    /// The chosen item, or `None` when the choice falls below the threshold or names no item.
    pub async fn send(self) -> Result<Option<T>, Error> {
        let (options, mut items) = self.choice.options()?;
        let question = Question::choice(self.question, Value::Object(options))?;

        let request = self.options.apply(Classification::of(self.text).question(DECISION, question));
        let response = request.classify().await?;
        let answer = response.choice(DECISION)?;

        if self.threshold.is_some_and(|threshold| answer.probability_of(&answer.choice) < threshold) {
            return Ok(None);
        }

        Ok(items.shift_remove(&answer.choice))
    }
}

impl<T: Serialize + Send + 'static> IntoFuture for PendingChoice<T> {
    type Output = Result<Option<T>, Error>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.send())
    }
}

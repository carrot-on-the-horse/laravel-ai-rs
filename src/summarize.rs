//! PHP's `SummarizeAgent` and the `summarize` macros on `Str` and `Stringable`.

use std::future::{Future, IntoFuture};
use std::pin::Pin;

use crate::agent::{Agent, ProviderSelection};
use crate::promptable::Promptable;
use crate::Error;

/// Summarizes the text it is prompted with, on the cheapest model unless told otherwise.
pub struct SummarizeAgent {
    sentences: u32,
}

impl SummarizeAgent {
    /// An agent that summarizes in no more than `sentences` sentences, at least one.
    pub fn new(sentences: u32) -> Self {
        Self { sentences: sentences.max(1) }
    }
}

impl Default for SummarizeAgent {
    fn default() -> Self {
        Self::new(3)
    }
}

impl Agent for SummarizeAgent {
    fn instructions(&self) -> String {
        let noun = if self.sentences == 1 { "sentence" } else { "sentences" };
        format!("Summarize the given text in no more than {} {noun}. Respond with only the summary and nothing else.", self.sentences)
    }

    fn use_cheapest_model(&self) -> bool {
        true
    }
}

/// Summarize `text` (PHP's `Str::summarize($text)` and `str($text)->summarize()`). Await the
/// result for the summary.
pub fn summarize(text: impl Into<String>) -> PendingSummary {
    PendingSummary { text: text.into(), sentences: 3, provider: None, model: None, timeout: None }
}

pub struct PendingSummary {
    text: String,
    sentences: u32,
    provider: Option<ProviderSelection>,
    model: Option<String>,
    timeout: Option<u64>,
}

impl PendingSummary {
    pub fn sentences(mut self, sentences: u32) -> Self {
        self.sentences = sentences;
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

    pub fn timeout(mut self, seconds: u64) -> Self {
        self.timeout = Some(seconds);
        self
    }

    pub async fn send(self) -> Result<String, Error> {
        let mut pending = SummarizeAgent::new(self.sentences).prompt(self.text);
        if let Some(provider) = self.provider {
            pending = pending.provider(provider);
        }
        if let Some(model) = self.model {
            pending = pending.model(model);
        }
        if let Some(timeout) = self.timeout {
            pending = pending.timeout(timeout);
        }
        Ok(pending.await?.response.text)
    }
}

impl IntoFuture for PendingSummary {
    type Output = Result<String, Error>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(self.send())
    }
}

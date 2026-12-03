//! PHP's `Reranking` facade, `PendingReranking`, `RerankingPrompt`, `RerankingResponse`
//! and `FakeRerankingGateway`.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::agent::ProviderSelection;
use crate::manager::AiManager;
use crate::provider_options::ForProvider;
use crate::providers::Provider;
use crate::responses::RawResponse;
use crate::responses::data::Meta;
use crate::Error;

/// PHP's `RankedDocument`: a document, its index in the input, and its relevance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankedDocument {
    pub index: usize,
    pub document: String,
    pub score: f64,
}

impl RankedDocument {
    pub fn new(index: usize, document: impl Into<String>, score: f64) -> Self {
        Self { index, document: document.into(), score }
    }
}

impl std::fmt::Display for RankedDocument {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.document)
    }
}

/// PHP's `RerankingUsage`. It reads back what it writes: the `output_tokens` it always
/// writes as 0 is ignored.
#[derive(Debug, Clone, Copy, Default, PartialEq, Deserialize)]
pub struct RerankingUsage {
    pub input_tokens: u64,
    pub search_units: Option<f64>,
}

impl Serialize for RerankingUsage {
    /// PHP's `toArray()`: the base usage counts (reranking has no output tokens), then the
    /// search units.
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut state = serializer.serialize_struct("RerankingUsage", 3)?;
        state.serialize_field("input_tokens", &self.input_tokens)?;
        state.serialize_field("output_tokens", &0)?;
        state.serialize_field("search_units", &self.search_units)?;
        state.end()
    }
}

/// PHP's `RerankingResponse`: the documents, most relevant first.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankingResponse {
    pub results: Vec<RankedDocument>,
    pub usage: RerankingUsage,
    pub meta: Meta,
    #[serde(skip)]
    pub raw: Option<RawResponse>,
}

impl RerankingResponse {
    pub fn new(results: Vec<RankedDocument>, usage: RerankingUsage, meta: Meta) -> Self {
        Self { results, usage, meta, raw: None }
    }

    pub fn with_raw_response(mut self, raw: impl Into<RawResponse>) -> Self {
        self.raw = Some(raw.into());
        self
    }

    pub fn first(&self) -> Option<&RankedDocument> {
        self.results.first()
    }

    /// The document texts, in reranked order.
    pub fn documents(&self) -> Vec<String> {
        self.results.iter().map(|r| r.document.clone()).collect()
    }

    pub fn len(&self) -> usize {
        self.results.len()
    }

    pub fn is_empty(&self) -> bool {
        self.results.is_empty()
    }

    pub fn iter(&self) -> std::slice::Iter<'_, RankedDocument> {
        self.results.iter()
    }
}

impl<'a> IntoIterator for &'a RerankingResponse {
    type Item = &'a RankedDocument;
    type IntoIter = std::slice::Iter<'a, RankedDocument>;

    fn into_iter(self) -> Self::IntoIter {
        self.results.iter()
    }
}

impl IntoIterator for RerankingResponse {
    type Item = RankedDocument;
    type IntoIter = std::vec::IntoIter<RankedDocument>;

    fn into_iter(self) -> Self::IntoIter {
        self.results.into_iter()
    }
}

/// PHP's `RerankingPrompt`, as recorded by the fake.
#[derive(Debug, Clone)]
pub struct RerankingPrompt {
    pub documents: Vec<String>,
    pub query: String,
    pub limit: Option<usize>,
    pub provider: Arc<Provider>,
    pub model: String,
    pub timeout: u64,
    pub provider_options: Map<String, Value>,
}

impl RerankingPrompt {
    /// Whether the query contains the string.
    pub fn contains(&self, needle: &str) -> bool {
        self.query.contains(needle)
    }

    pub fn documents_contain(&self, needle: &str) -> bool {
        self.documents.iter().any(|d| d.contains(needle))
    }

    pub fn count(&self) -> usize {
        self.documents.len()
    }
}

/// PHP's `RerankingGateway`.
#[async_trait::async_trait]
pub trait RerankingGateway: Send + Sync {
    #[allow(clippy::too_many_arguments)]
    async fn rerank(
        &self,
        provider: &Provider,
        model: &str,
        documents: &[String],
        query: &str,
        limit: Option<usize>,
        timeout: u64,
        provider_options: &Map<String, Value>,
    ) -> Result<RerankingResponse, Error>;
}

/// PHP's `Reranking` facade.
pub struct Reranking;

impl Reranking {
    pub fn of<I, S>(documents: I) -> PendingReranking
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        PendingReranking::new(documents.into_iter().map(Into::into).collect())
    }

    #[track_caller]
    pub fn fake(responses: impl Into<FakeRerankingResponses>) -> Arc<FakeRerankingGateway> {
        AiManager::current().fake_reranking(FakeRerankingGateway::new(responses.into()))
    }

    #[track_caller]
    pub fn is_faked() -> bool {
        AiManager::current().reranking_fake().is_some()
    }

    #[track_caller]
    pub fn recorded() -> Vec<RerankingPrompt> {
        AiManager::current().recorded_rerankings()
    }

    #[track_caller]
    pub fn assert_reranked(callback: impl Fn(&RerankingPrompt) -> bool) {
        assert!(Self::recorded().iter().any(callback), "An expected reranking was not recorded.");
    }

    #[track_caller]
    pub fn assert_not_reranked(callback: impl Fn(&RerankingPrompt) -> bool) {
        assert!(!Self::recorded().iter().any(callback), "An unexpected reranking was recorded.");
    }

    #[track_caller]
    pub fn assert_nothing_reranked() {
        assert!(Self::recorded().is_empty(), "Unexpected rerankings were recorded.");
    }
}

/// PHP's `PendingReranking`: configure, then `.rerank(query).await`.
#[must_use = "documents are only reranked when `rerank()` is awaited"]
#[derive(Clone)]
pub struct PendingReranking {
    documents: Vec<String>,
    limit: Option<usize>,
    timeout: u64,
    provider: Option<ProviderSelection>,
    model: Option<String>,
    provider_options: ForProvider,
    headers: ForProvider,
}

impl PendingReranking {
    fn new(documents: Vec<String>) -> Self {
        Self {
            documents,
            limit: None,
            timeout: 30,
            provider: None,
            model: None,
            provider_options: ForProvider::None,
            headers: ForProvider::None,
        }
    }

    pub fn limit(mut self, limit: impl Into<Option<usize>>) -> Self {
        self.limit = limit.into();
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

    fn validate(&self) -> Result<(), Error> {
        if self.documents.is_empty() {
            return Err(Error::invalid("At least one document is required to rerank."));
        }
        if let Some(index) = self.documents.iter().position(|d| d.trim().is_empty()) {
            return Err(Error::invalid(format!("Each document to rerank must be a non-blank string (index {index}).")));
        }
        Ok(())
    }

    /// Rank the documents against the query, failing over between providers.
    pub async fn rerank(self, query: impl Into<String>) -> Result<RerankingResponse, Error> {
        self.validate()?;
        let query = query.into();
        let manager = AiManager::current();
        let providers: Vec<(String, Option<String>)> = match self.provider.clone() {
            None => vec![(manager.config().default_for_reranking.clone(), self.model.clone())],
            Some(ProviderSelection::One(name)) => vec![(name, self.model.clone())],
            Some(ProviderSelection::Failover(list)) => list,
        };
        let attempts = providers.len();
        let mut last_error = None;
        for (index, (name, model)) in providers.into_iter().enumerate() {
            let provider = manager.text_provider(&name)?;
            let model = model.unwrap_or_else(|| provider.default_reranking_model());
            let options = self.provider_options.resolve(&provider);
            let headers = self.headers.resolve(&provider);
            let provider = Arc::new(provider.with_headers(&headers));
            let prompt = RerankingPrompt {
                documents: self.documents.clone(),
                query: query.clone(),
                limit: self.limit,
                provider,
                model,
                timeout: self.timeout,
                provider_options: options,
            };
            match provider_rerank(&manager, prompt).await {
                Ok(response) => return Ok(response),
                Err(error) if error.is_failoverable() && index + 1 < attempts => last_error = Some(error),
                Err(error) => return Err(error),
            }
        }
        Err(last_error.unwrap_or_else(|| Error::Runtime("No AI providers were configured.".into())))
    }
}

/// PHP's `Provider::rerank()`.
/// Reported with its operation events.
async fn provider_rerank(manager: &AiManager, prompt: RerankingPrompt) -> Result<RerankingResponse, Error> {
    crate::events::reporting(&prompt, attempt_rerank(manager, &prompt)).await
}

async fn attempt_rerank(manager: &AiManager, prompt: &RerankingPrompt) -> Result<RerankingResponse, Error> {
    if let Some(fake) = manager.reranking_fake() {
        manager.record_reranking(prompt.clone());
        return fake.rerank(prompt);
    }
    let provider = prompt.provider.clone();
    let gateway = crate::drivers::reranking_gateway(provider.driver())
        .ok_or_else(|| Error::Logic(format!("Provider [{}] does not support reranking.", provider.name())))?;
    gateway
        .rerank(&provider, &prompt.model, &prompt.documents, &prompt.query, prompt.limit, prompt.timeout, &prompt.provider_options)
        .await
}

/// The request body of a `/rerank` call: provider options first, then the core fields,
/// which always win; an absent limit leaves any provider option for it in place.
pub(crate) fn rerank_body(
    model: &str,
    query: &str,
    documents: &[String],
    limit_key: &str,
    limit: Option<usize>,
    provider_options: &Map<String, Value>,
) -> Map<String, Value> {
    let mut body = provider_options.clone();
    body.insert("model".into(), model.into());
    body.insert("query".into(), query.into());
    body.insert("documents".into(), documents.into());
    if let Some(limit) = limit.filter(|l| *l > 0) {
        body.insert(limit_key.into(), limit.into());
    }
    body
}

/// Ranked documents from `[{index, relevance_score}]` results.
pub(crate) fn ranked_documents(results: Option<&Value>, documents: &[String]) -> Vec<RankedDocument> {
    results
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|result| {
            let index = result.get("index")?.as_u64()? as usize;
            Some(RankedDocument::new(
                index,
                documents.get(index).cloned().unwrap_or_default(),
                result.get("relevance_score").and_then(Value::as_f64).unwrap_or(0.0),
            ))
        })
        .collect()
}

type RerankingResponder = dyn Fn(&RerankingPrompt) -> Result<FakeRerankingResponse, Error> + Send + Sync;

/// One fake response: ranked documents, a whole response, or a closure given the prompt.
#[derive(Clone)]
pub enum FakeRerankingResponse {
    Ranked(Vec<RankedDocument>),
    Response(RerankingResponse),
    Using(Arc<RerankingResponder>),
}

impl FakeRerankingResponse {
    pub fn using<R: Into<FakeRerankingResponse>>(respond: impl Fn(&RerankingPrompt) -> R + Send + Sync + 'static) -> Self {
        FakeRerankingResponse::Using(Arc::new(move |prompt| Ok(respond(prompt).into())))
    }

    /// A closure that may fail, like a PHP fake closure that throws.
    pub fn try_using<R: Into<FakeRerankingResponse>>(
        respond: impl Fn(&RerankingPrompt) -> Result<R, Error> + Send + Sync + 'static,
    ) -> Self {
        FakeRerankingResponse::Using(Arc::new(move |prompt| respond(prompt).map(Into::into)))
    }
}

impl From<Vec<RankedDocument>> for FakeRerankingResponse {
    fn from(results: Vec<RankedDocument>) -> Self {
        FakeRerankingResponse::Ranked(results)
    }
}

impl From<RerankingResponse> for FakeRerankingResponse {
    fn from(response: RerankingResponse) -> Self {
        FakeRerankingResponse::Response(response)
    }
}

/// The responses a fake gives, in order, or one closure for every reranking.
#[derive(Clone)]
pub enum FakeRerankingResponses {
    List(Vec<FakeRerankingResponse>),
    Each(FakeRerankingResponse),
}

impl From<()> for FakeRerankingResponses {
    fn from(_: ()) -> Self {
        FakeRerankingResponses::List(Vec::new())
    }
}

impl<R: Into<FakeRerankingResponse>> From<Vec<R>> for FakeRerankingResponses {
    fn from(responses: Vec<R>) -> Self {
        FakeRerankingResponses::List(responses.into_iter().map(Into::into).collect())
    }
}

impl From<FakeRerankingResponse> for FakeRerankingResponses {
    fn from(response: FakeRerankingResponse) -> Self {
        FakeRerankingResponses::Each(response)
    }
}

/// PHP's `FakeRerankingGateway`.
pub struct FakeRerankingGateway {
    responses: FakeRerankingResponses,
    index: AtomicUsize,
    prevent_stray: AtomicBool,
}

impl FakeRerankingGateway {
    pub fn new(responses: FakeRerankingResponses) -> Self {
        Self { responses, index: AtomicUsize::new(0), prevent_stray: AtomicBool::new(false) }
    }

    pub fn prevent_stray_rerankings(&self) -> &Self {
        self.prevent_stray.store(true, Ordering::SeqCst);
        self
    }

    fn rerank(&self, prompt: &RerankingPrompt) -> Result<RerankingResponse, Error> {
        let index = self.index.fetch_add(1, Ordering::SeqCst);
        let mut response = match &self.responses {
            FakeRerankingResponses::List(list) => list.get(index).cloned(),
            FakeRerankingResponses::Each(response) => Some(response.clone()),
        };
        if let Some(FakeRerankingResponse::Using(respond)) = &response {
            response = Some(respond(prompt)?);
        }
        let results = match response {
            Some(FakeRerankingResponse::Response(response)) => return Ok(response),
            Some(FakeRerankingResponse::Ranked(results)) => results,
            Some(FakeRerankingResponse::Using(_)) => {
                return Err(Error::Runtime("A fake reranking closure returned another closure.".into()));
            }
            None if self.prevent_stray.load(Ordering::SeqCst) => {
                return Err(Error::Runtime("Attempted reranking without a fake response.".into()));
            }
            None => fake_ranking(&prompt.documents, prompt.limit),
        };
        Ok(RerankingResponse::new(results, RerankingUsage::default(), Meta::new(prompt.provider.name(), prompt.model.clone())))
    }
}

/// The documents in a random order, scored from 1.0 down.
fn fake_ranking(documents: &[String], limit: Option<usize>) -> Vec<RankedDocument> {
    let mut indices: Vec<usize> = (0..documents.len()).collect();
    for i in (1..indices.len()).rev() {
        let j = (crate::support::rand_u64() % (i as u64 + 1)) as usize;
        indices.swap(i, j);
    }
    indices.truncate(limit.unwrap_or(documents.len()));
    let count = indices.len() as f64;
    indices
        .into_iter()
        .enumerate()
        .map(|(position, index)| RankedDocument::new(index, documents[index].clone(), 1.0 - position as f64 / count))
        .collect()
}

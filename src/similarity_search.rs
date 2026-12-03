//! PHP's `Laravel\Ai\Tools\SimilaritySearch`: a tool that hands the model the records most
//! similar to its query.
//!
//! PHP subclasses override `search(Request)`; here [`SimilaritySearch::searching`] takes that
//! function. PHP's `usingModel()` builds an Eloquent vector query; here the model is any type
//! implementing [`VectorModel`], whose query implements [`VectorQuery`].

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use serde::Serialize;
use serde_json::{Map, Value};

use crate::json_schema::{JsonSchema, Type};
use crate::tool::{Tool, ToolError, ToolRequest};
use crate::Error;

type BoxFuture<T> = Pin<Box<dyn Future<Output = T> + Send>>;
type Search = Arc<dyn Fn(ToolRequest) -> BoxFuture<Result<Vec<Value>, Error>> + Send + Sync>;

/// A query that can filter records by vector similarity (PHP's Eloquent builder with
/// `whereVectorSimilarTo`).
#[async_trait::async_trait]
pub trait VectorQuery: Send + Sized + 'static {
    /// Keep the records whose `column` is at least `min_similarity` similar to `query`, most
    /// similar first.
    fn where_vector_similar_to(self, column: &str, query: &str, min_similarity: f64) -> Self;

    fn limit(self, limit: usize) -> Self;

    /// Run the query, giving each record's attributes.
    async fn get(self) -> Result<Vec<Map<String, Value>>, Error>;
}

/// A model whose records can be searched by vector similarity (PHP's model class).
pub trait VectorModel: 'static {
    type Query: VectorQuery;

    fn query() -> Self::Query;
}

/// How [`SimilaritySearch::using_model`] queries the model. PHP's defaults: a minimum
/// similarity of 0.6 and at most 15 records; a limit of 0 means no limit.
pub struct ModelSearch<Q> {
    pub min_similarity: f64,
    pub limit: usize,
    query: Option<Arc<dyn Fn(Q) -> Q + Send + Sync>>,
}

impl<Q> Default for ModelSearch<Q> {
    fn default() -> Self {
        Self { min_similarity: 0.6, limit: 15, query: None }
    }
}

impl<Q> ModelSearch<Q> {
    pub fn min_similarity(mut self, min_similarity: f64) -> Self {
        self.min_similarity = min_similarity;
        self
    }

    pub fn limit(mut self, limit: usize) -> Self {
        self.limit = limit;
        self
    }

    /// Change the query before it runs, such as to add a constraint.
    pub fn query(mut self, query: impl Fn(Q) -> Q + Send + Sync + 'static) -> Self {
        self.query = Some(Arc::new(query));
        self
    }
}

pub struct SimilaritySearch {
    search: Search,
    description: Option<String>,
}

impl SimilaritySearch {
    /// Search with an async function of the query string.
    pub fn using<F, Fut, T>(using: F) -> Self
    where
        F: Fn(String) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Vec<T>, Error>> + Send + 'static,
        T: Serialize,
    {
        let using = Arc::new(using);
        Self::searching(move |request: ToolRequest| {
            let using = using.clone();
            async move { using(request.string("query").unwrap_or_default().to_string()).await }
        })
    }

    /// Search with an async function of the whole tool request (PHP's `search()` override).
    pub fn searching<F, Fut, T>(search: F) -> Self
    where
        F: Fn(ToolRequest) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = Result<Vec<T>, Error>> + Send + 'static,
        T: Serialize,
    {
        let search: Search = Arc::new(move |request| {
            let results = search(request);
            Box::pin(async move {
                results.await?.iter().map(|result| serde_json::to_value(result).map_err(|e| Error::invalid(e.to_string()))).collect()
            })
        });
        Self { search, description: None }
    }

    /// Search the records of `M` whose `column` is similar to the query, leaving that column
    /// out of the results.
    pub fn using_model<M: VectorModel>(column: &str, options: ModelSearch<M::Query>) -> Result<Self, Error> {
        if column.trim().is_empty() {
            return Err(Error::invalid("A vector column name is required for similarity search."));
        }
        let column = column.to_string();
        let options = Arc::new(options);

        Ok(Self::using(move |query: String| {
            let column = column.clone();
            let options = options.clone();
            async move {
                let mut pending = M::query().where_vector_similar_to(&column, &query, options.min_similarity);
                if let Some(constrain) = &options.query {
                    pending = constrain(pending);
                }
                if options.limit != 0 {
                    pending = pending.limit(options.limit);
                }
                let mut records = pending.get().await?;
                for record in &mut records {
                    record.shift_remove(&column);
                }
                Ok(records)
            }
        }))
    }

    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }
}

/// PHP's `JSON_PRETTY_PRINT`: four space indents.
fn pretty_json(value: &[Value]) -> String {
    let mut out = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut out, serde_json::ser::PrettyFormatter::with_indent(b"    "));
    value.serialize(&mut serializer).expect("JSON values always serialize");
    String::from_utf8(out).expect("serde_json writes UTF-8")
}

#[async_trait::async_trait]
impl Tool for SimilaritySearch {
    fn name(&self) -> String {
        "SimilaritySearch".into()
    }

    fn description(&self) -> String {
        self.description.clone().unwrap_or_else(|| "Search for documents similar to a given query.".into())
    }

    fn schema(&self) -> Vec<(String, Type)> {
        vec![("query".into(), JsonSchema::string().description("The search query.").required())]
    }

    async fn handle(&self, request: ToolRequest) -> Result<String, ToolError> {
        let results = (self.search)(request).await.map_err(|e| ToolError::new(e.to_string()))?;
        if results.is_empty() {
            return Ok("No relevant results found.".into());
        }
        Ok(format!("Relevant results found. They are listed below in order of relevance:\n\n{}", pretty_json(&results)))
    }
}

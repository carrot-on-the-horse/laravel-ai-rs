//! Ported from tests/Feature/SimilaritySearchTest.php.
//!
//! PHP's anonymous subclass overriding `search(Request)` is `SimilaritySearch::searching`, and
//! PHP's fake Eloquent model and builder are a fake `VectorModel` and `VectorQuery`.
//!
//! Skipped: "using model rejects blank model class". The model is a type parameter here, so
//! there is no class name that can be blank.

use std::sync::Mutex;

use laravel_ai_rs::Error;
use laravel_ai_rs::similarity_search::{ModelSearch, SimilaritySearch, VectorModel, VectorQuery};
use laravel_ai_rs::tool::{Tool, ToolRequest};
use serde_json::{Map, Value, json};

fn request(arguments: Value) -> ToolRequest {
    ToolRequest::new(arguments.as_object().cloned().unwrap())
}

/// PHP's `json_encode($data, JSON_PRETTY_PRINT)`.
fn php_pretty(value: &Value) -> String {
    let mut out = Vec::new();
    let mut serializer = serde_json::Serializer::with_formatter(&mut out, serde_json::ser::PrettyFormatter::with_indent(b"    "));
    serde::Serialize::serialize(value, &mut serializer).unwrap();
    String::from_utf8(out).unwrap()
}

/// The conditions each fake query was built with, to show the query closure ran.
static CONDITIONS: Mutex<Vec<Map<String, Value>>> = Mutex::new(Vec::new());

struct FakeVectorModel;

#[derive(Default)]
struct FakeQueryBuilder {
    conditions: Map<String, Value>,
}

impl FakeQueryBuilder {
    fn r#where(mut self, column: &str, value: Value) -> Self {
        self.conditions.insert(column.into(), value);
        self
    }
}

#[async_trait::async_trait]
impl VectorQuery for FakeQueryBuilder {
    fn where_vector_similar_to(mut self, column: &str, query: &str, _min_similarity: f64) -> Self {
        self.conditions.insert("vector".into(), json!([column, query]));
        self
    }

    fn limit(self, _limit: usize) -> Self {
        self
    }

    async fn get(self) -> Result<Vec<Map<String, Value>>, Error> {
        CONDITIONS.lock().unwrap().push(self.conditions);
        Ok(vec![
            json!({"id": 1, "content": "First document", "embedding": [0.1, 0.2, 0.3]}).as_object().cloned().unwrap(),
            json!({"id": 2, "content": "Second document", "embedding": [0.4, 0.5, 0.6]}).as_object().cloned().unwrap(),
        ])
    }
}

impl VectorModel for FakeVectorModel {
    type Query = FakeQueryBuilder;

    fn query() -> FakeQueryBuilder {
        FakeQueryBuilder::default()
    }
}

#[tokio::test]
async fn search_results_are_returned() {
    let data = json!([{"id": 1, "query": "Test query"}, {"id": 2, "query": "Test query"}]);
    let rows = data.as_array().cloned().unwrap();

    let search = SimilaritySearch::using(move |_query: String| {
        let rows = rows.clone();
        async move { Ok(rows) }
    });

    let results = search.handle(request(json!({"query": "Test query"}))).await.unwrap();

    assert!(results.contains(&php_pretty(&data)), "{results}");
}

#[tokio::test]
async fn subclasses_can_override_the_search_using_the_tool_request() {
    let search = SimilaritySearch::searching(|request: ToolRequest| async move { Ok(vec![json!({"tags": request.get("tags").cloned()})]) });

    let results = search.handle(request(json!({"query": "Test query", "tags": ["api_docs"]}))).await.unwrap();

    assert!(results.contains("\"api_docs\""), "{results}");
}

#[test]
fn using_model_rejects_blank_column_name() {
    let result = SimilaritySearch::using_model::<FakeVectorModel>("  ", ModelSearch::default());

    assert!(matches!(&result, Err(Error::InvalidArgument(message)) if message == "A vector column name is required for similarity search."));
}

#[tokio::test]
async fn using_model_creates_similarity_search() {
    let search = SimilaritySearch::using_model::<FakeVectorModel>("embedding", ModelSearch::default().min_similarity(0.7)).unwrap();

    let results = search.handle(request(json!({"query": "search term"}))).await.unwrap();

    assert!(results.contains("Relevant results found."));
    assert!(results.contains("First document"));
    assert!(results.contains("Second document"));
}

#[tokio::test]
async fn using_model_applies_custom_query_closure() {
    let options = ModelSearch::default().min_similarity(0.7).query(|query: FakeQueryBuilder| query.r#where("active", json!(true)));
    let search = SimilaritySearch::using_model::<FakeVectorModel>("embedding", options).unwrap();

    let results = search.handle(request(json!({"query": "custom closure term"}))).await.unwrap();

    assert!(results.contains("Relevant results found."));
    let conditions = CONDITIONS.lock().unwrap();
    let built = conditions.iter().find(|c| c["vector"] == json!(["embedding", "custom closure term"])).unwrap();
    assert_eq!(built["active"], json!(true));
}

#[tokio::test]
async fn using_model_excludes_embedding_column_from_results() {
    let search = SimilaritySearch::using_model::<FakeVectorModel>("embedding", ModelSearch::default()).unwrap();

    let results = search.handle(request(json!({"query": "search term"}))).await.unwrap();

    assert!(!results.contains("embedding"), "{results}");
    assert!(results.contains("First document"));
}

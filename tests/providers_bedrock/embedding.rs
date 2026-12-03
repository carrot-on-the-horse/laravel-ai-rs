//! Ported from tests/Feature/Providers/Bedrock/EmbeddingTest.php.

use laravel::http::client::{self, FakeResponse, HttpFake};
use laravel::testing::prelude::*;
use laravel_ai_rs::embeddings::{EmbeddingGateway, EmbeddingInput, EmbeddingsResponse};
use laravel_ai_rs::gateway::bedrock::BedrockGateway;
use laravel_ai_rs::Error;
use serde_json::{Map, Value, json};

use crate::helpers::{self, body, model_id, result};

async fn embed(model: &str, inputs: &[&str], dimensions: u32) -> Result<EmbeddingsResponse, Error> {
    let inputs: Vec<EmbeddingInput> = inputs.iter().map(|input| EmbeddingInput::from(*input)).collect();
    BedrockGateway::new().generate_embeddings(&helpers::provider(), model, &inputs, dimensions, 30, &Map::new()).await
}

fn fake(response: FakeResponse) -> HttpFake {
    client::fake().with("*", response)
}

fn sent_body(http: &HttpFake) -> Value {
    body(http.sent().last().unwrap())
}

#[laravel::test(app = helpers::app)]
async fn unwraps_the_float_vectors_when_embeddings_are_keyed_by_embedding_type(_app: Application) {
    let _http = fake(result(json!({"embeddings": {"float": [[0.1, 0.2, 0.3]], "int8": [[1, 2, 3]]}, "response_type": "embeddings_by_type"})));

    let response = embed("cohere.embed-v4:0", &["The quick brown fox."], 1024).await.unwrap();

    assert_eq!(response.embeddings[0], [0.1, 0.2, 0.3]);
}

#[laravel::test(app = helpers::app)]
async fn returns_the_vectors_when_embeddings_are_a_bare_list(_app: Application) {
    let _http = fake(result(json!({"embeddings": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]})));

    let response = embed("cohere.embed-english-v3", &["The quick brown fox.", "Jumps over the lazy dog."], 1024).await.unwrap();

    assert_eq!(response.embeddings[0], [0.1, 0.2, 0.3]);
    assert_eq!(response.embeddings.len(), 2);
}

#[laravel::test(app = helpers::app)]
async fn throws_when_the_response_carries_no_float_embeddings(_app: Application) {
    let _http = fake(result(json!({"embeddings": {"int8": [[1, 2, 3]]}})));

    let error = embed("cohere.embed-v4:0", &["The quick brown fox."], 1024).await.unwrap_err();

    assert!(matches!(&error, Error::Ai(message) if message.contains("only float embeddings are supported")), "{error:?}");
}

#[laravel::test(app = helpers::app)]
async fn returns_an_empty_response_when_the_body_cannot_be_decoded(_app: Application) {
    let _http = fake(client::response().body(""));

    let response = embed("cohere.embed-v4:0", &["The quick brown fox."], 1024).await.unwrap();

    assert!(response.embeddings.is_empty());
}

#[laravel::test(app = helpers::app)]
async fn reports_the_input_token_count_from_the_response_header(_app: Application) {
    let _http = fake(client::response().header("x-amzn-bedrock-input-token-count", "7").json(json!({"embeddings": [[0.1, 0.2, 0.3]]})));

    let response = embed("cohere.embed-v4:0", &["The quick brown fox."], 1024).await.unwrap();

    assert_eq!(response.usage.input_tokens, 7);
}

#[laravel::test(app = helpers::app)]
async fn sends_the_cohere_request_shape_rather_than_the_titan_one(_app: Application) {
    let http = fake(result(json!({"embeddings": {"float": [[0.1, 0.2, 0.3]]}})));

    embed("cohere.embed-v4:0", &["The quick brown fox."], 1024).await.unwrap();

    assert_eq!(sent_body(&http), json!({"input_type": "search_document", "texts": ["The quick brown fox."]}));
}

#[laravel::test(app = helpers::app)]
async fn routes_region_prefixed_cohere_models_to_the_cohere_request_shape(_app: Application) {
    let http = fake(result(json!({"embeddings": {"float": [[0.1, 0.2, 0.3]]}})));

    let response = embed("us.cohere.embed-v4:0", &["The quick brown fox."], 1024).await.unwrap();

    assert!(sent_body(&http).get("texts").is_some());
    assert_eq!(model_id(http.sent().last().unwrap()), "us.cohere.embed-v4:0");
    assert_eq!(response.embeddings[0], [0.1, 0.2, 0.3]);
}

#[laravel::test(app = helpers::app)]
async fn requests_the_given_dimensions(_app: Application) {
    let http = fake(result(json!({"embedding": [0.1, 0.2, 0.3], "inputTextTokenCount": 5})));

    embed("amazon.titan-embed-text-v2:0", &["The quick brown fox."], 256).await.unwrap();

    assert_eq!(sent_body(&http), json!({"inputText": "The quick brown fox.", "dimensions": 256}));
}

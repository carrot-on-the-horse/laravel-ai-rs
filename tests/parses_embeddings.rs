//! Ported from tests/Unit/Gateway/Cohere/ParsesEmbeddingsTest.php.
//!
//! PHP's `ParsesEmbeddings::parseCohereEmbeddings()` is `gateway::cohere::parse_embeddings()`;
//! a body that could not be decoded is `None`.

use laravel_ai_rs::Error;
use laravel_ai_rs::gateway::cohere::parse_embeddings;
use serde_json::json;

#[test]
fn parses_embeddings_returned_as_a_bare_list_of_vectors() {
    let embeddings = parse_embeddings(Some(&json!([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]))).unwrap();

    assert_eq!(embeddings, vec![vec![0.1, 0.2, 0.3], vec![0.4, 0.5, 0.6]]);
}

#[test]
fn unwraps_the_float_type_when_embeddings_are_keyed_by_embedding_type() {
    let embeddings = parse_embeddings(Some(&json!({"float": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]}))).unwrap();

    assert_eq!(embeddings, vec![vec![0.1, 0.2, 0.3], vec![0.4, 0.5, 0.6]]);
}

#[test]
fn throws_when_the_response_carries_no_float_embeddings() {
    let error = parse_embeddings(Some(&json!({"int8": [[1, 2, 3]], "binary": [[1, 0, 1]]}))).unwrap_err();

    match error {
        Error::Ai(message) => assert_eq!(message, "Cohere returned [int8, binary] embeddings, but only float embeddings are supported."),
        other => panic!("expected an AiException, got {other:?}"),
    }
}

#[test]
fn returns_an_empty_list_when_the_embeddings_are_absent() {
    assert!(parse_embeddings(Some(&json!([]))).unwrap().is_empty());
}

#[test]
fn returns_an_empty_list_when_the_response_body_could_not_be_decoded() {
    assert!(parse_embeddings(None).unwrap().is_empty());
}

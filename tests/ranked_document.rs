//! Ported from tests/Unit/Responses/Data/RankedDocumentTest.php.

use laravel_ai_rs::reranking::RankedDocument;
use serde_json::json;

#[test]
fn ranked_document_stores_index_document_and_score() {
    let document = RankedDocument::new(0, "test document content", 0.95);

    assert_eq!(document.index, 0);
    assert_eq!(document.document, "test document content");
    assert_eq!(document.score, 0.95);
}

#[test]
fn ranked_document_to_array_returns_all_properties() {
    let array = serde_json::to_value(RankedDocument::new(2, "relevant content", 0.85)).unwrap();

    assert_eq!(array, json!({"index": 2, "document": "relevant content", "score": 0.85}));
}

#[test]
fn ranked_document_json_serialize_returns_to_array() {
    let json: serde_json::Value = serde_json::from_str(&serde_json::to_string(&RankedDocument::new(1, "search result", 0.75)).unwrap()).unwrap();

    assert_eq!(json["index"], 1);
    assert_eq!(json["document"], "search result");
    assert_eq!(json["score"], 0.75);
}

#[test]
fn ranked_document_to_string_returns_document_content() {
    assert_eq!(RankedDocument::new(0, "document text content", 0.5).to_string(), "document text content");
}

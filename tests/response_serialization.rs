//! Ported from tests/Feature/ResponseSerializationTest.php.
//!
//! PHP's `unserialize(serialize(..))` is a serde JSON round trip here; the raw HTTP response is
//! never serialized, so it comes back as `None`.
//!
//! Skipped: "serialization preserves private properties declared on text response subclasses"
//! and "serialization preserves private properties declared on step subclasses". Rust structs
//! can't be subclassed, so there are no private subclass properties to keep.

use indexmap::IndexMap;
use laravel_ai_rs::classification::{BooleanAnswer, ClassificationResponse};
use laravel_ai_rs::embeddings::EmbeddingsResponse;
use laravel_ai_rs::image::{GeneratedImage, ImageResponse, ImageUsage};
use laravel_ai_rs::reranking::{RankedDocument, RerankingResponse, RerankingUsage};
use laravel_ai_rs::responses::RawResponse;
use laravel_ai_rs::responses::data::{Meta, TextUsage, Usage};
use laravel_ai_rs::transcription::{TranscriptionResponse, TranscriptionSegment, TranscriptionUsage};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::json;

fn raw() -> RawResponse {
    RawResponse::new(200, [], "{}")
}

fn round_trip<T: Serialize + DeserializeOwned>(value: &T) -> T {
    serde_json::from_str(&serde_json::to_string(value).unwrap()).unwrap()
}

#[test]
fn serialization_preserves_classification_answers_and_drops_the_raw_response() {
    let answers = IndexMap::from([("is_urgent".to_string(), BooleanAnswer::new(0.9).into())]);
    let response = ClassificationResponse::new(answers, TextUsage::new(1, 2), Meta::new("openai", "gpt-6-luna")).with_raw_response(raw());

    let restored = round_trip(&response);

    assert_eq!(restored.boolean("is_urgent").unwrap().probability, 0.9);
    assert_eq!(restored.usage.output_tokens, 2);
    assert_eq!(restored.meta.model.as_deref(), Some("gpt-6-luna"));
    assert!(restored.raw.is_none());
}

#[test]
fn serialization_preserves_embeddings_and_drops_the_raw_response() {
    let usage = Usage { input_tokens: 10, ..Default::default() };
    let response = EmbeddingsResponse::new(vec![vec![0.1, 0.2], vec![0.3, 0.4]], usage, Meta::new("openai", "text-embedding-3-small")).with_raw_response(raw());

    let restored = round_trip(&response);

    assert_eq!(restored.embeddings, [[0.1, 0.2], [0.3, 0.4]]);
    assert_eq!(restored.usage.input_tokens, 10);
    assert_eq!(restored.meta.provider.as_deref(), Some("openai"));
    assert_eq!(restored.meta.model.as_deref(), Some("text-embedding-3-small"));
    assert!(restored.raw.is_none());
}

#[test]
fn serialization_preserves_transcription_data_and_drops_the_raw_response() {
    let usage = TranscriptionUsage { input_tokens: 10, output_tokens: 4, audio_seconds: Some(3.25), ..Default::default() };
    let response = TranscriptionResponse::new(
        "Hello, world!",
        vec![TranscriptionSegment::new("Hello, world!", "Speaker 1", 1.5, 3.25)],
        usage,
        Meta::new("openai", "gpt-4o-transcribe"),
    )
    .with_raw_response(raw());

    let restored = round_trip(&response);

    assert_eq!(restored.text, "Hello, world!");
    assert_eq!(
        serde_json::to_value(&restored.segments).unwrap(),
        json!([{"text": "Hello, world!", "speaker": "Speaker 1", "start_seconds": 1.5, "end_seconds": 3.25}])
    );
    assert_eq!(restored.usage.input_tokens, 10);
    assert_eq!(restored.usage.output_tokens, 4);
    assert_eq!(restored.usage.audio_seconds, Some(3.25));
    assert_eq!(restored.meta.provider.as_deref(), Some("openai"));
    assert_eq!(restored.meta.model.as_deref(), Some("gpt-4o-transcribe"));
    assert!(restored.raw.is_none());
}

#[test]
fn serialization_preserves_image_data_and_drops_the_raw_response() {
    use base64::Engine;

    let image = GeneratedImage::new(base64::engine::general_purpose::STANDARD.encode("image-content"), Some("image/webp"));
    let usage = ImageUsage { input_tokens: 41, output_tokens: 1024, image_output_tokens: Some(1000), ..Default::default() };
    let response = ImageResponse::new(vec![image], usage, Meta::new("openai", "gpt-image-1")).with_raw_response(raw());

    let restored = round_trip(&response);

    assert_eq!(restored.images.len(), 1);
    assert_eq!(restored.first_image().unwrap().content(), b"image-content");
    assert_eq!(restored.first_image().unwrap().mime(), "image/webp");
    assert_eq!(restored.usage.input_tokens, 41);
    assert_eq!(restored.usage.output_tokens, 1024);
    assert_eq!(restored.usage.image_output_tokens, Some(1000));
    assert_eq!(restored.meta.provider.as_deref(), Some("openai"));
    assert_eq!(restored.meta.model.as_deref(), Some("gpt-image-1"));
    assert!(restored.raw.is_none());
}

#[test]
fn serialization_preserves_reranking_data_and_drops_the_raw_response() {
    let response = RerankingResponse::new(
        vec![RankedDocument::new(1, "Laravel is a PHP framework", 0.95), RankedDocument::new(0, "React is a JS library", 0.12)],
        RerankingUsage { input_tokens: 320, search_units: Some(2.0) },
        Meta::new("cohere", "rerank-v3.5"),
    )
    .with_raw_response(raw());

    let restored = round_trip(&response);

    assert_eq!(restored.results, response.results);
    assert_eq!(restored.usage, RerankingUsage { input_tokens: 320, search_units: Some(2.0) });
    assert_eq!(restored.meta, Meta::new("cohere", "rerank-v3.5"));
    assert!(restored.raw.is_none());
}

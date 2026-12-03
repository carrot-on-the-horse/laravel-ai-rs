//! Ported from tests/Unit/Responses/Data/TranscriptionSegmentTest.php.

use laravel_ai_rs::transcription::TranscriptionSegment;
use serde_json::json;

#[test]
fn transcription_segment_stores_text_speaker_and_timestamps() {
    let segment = TranscriptionSegment::new("Hello world", "Speaker 1", 0.0, 2.5);

    assert_eq!(segment.text, "Hello world");
    assert_eq!(segment.speaker, "Speaker 1");
    assert_eq!(segment.start_seconds, 0.0);
    assert_eq!(segment.end_seconds, 2.5);
}

#[test]
fn transcription_segment_to_array_returns_all_properties() {
    let array = serde_json::to_value(TranscriptionSegment::new("Test speech", "Speaker A", 1.0, 3.5)).unwrap();

    assert_eq!(array, json!({"text": "Test speech", "speaker": "Speaker A", "start_seconds": 1.0, "end_seconds": 3.5}));
}

#[test]
fn transcription_segment_json_serialize_returns_to_array() {
    let json: serde_json::Value = serde_json::from_str(&serde_json::to_string(&TranscriptionSegment::new("Content", "Speaker", 5.0, 10.0)).unwrap()).unwrap();

    assert_eq!(json["text"], "Content");
    assert_eq!(json["speaker"], "Speaker");
}

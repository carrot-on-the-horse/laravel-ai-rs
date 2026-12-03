//! Ported from tests/Unit/Responses/Data/StoreFileCountsTest.php.

use laravel_ai_rs::stores::StoreFileCounts;
use serde_json::json;

#[test]
fn store_file_counts_stores_completed_pending_and_failed_counts() {
    let counts = StoreFileCounts::new(10, 5, 2);

    assert_eq!((counts.completed, counts.pending, counts.failed), (10, 5, 2));
}

#[test]
fn store_file_counts_to_array_returns_all_counts() {
    assert_eq!(serde_json::to_string(&StoreFileCounts::new(1, 0, 0)).unwrap(), r#"{"completed":1,"pending":0,"failed":0}"#);
}

#[test]
fn store_file_counts_json_serialize_returns_to_array() {
    let counts = StoreFileCounts::new(5, 5, 5);

    assert_eq!(serde_json::to_value(counts).unwrap(), json!({"completed": 5, "pending": 5, "failed": 5}));
}

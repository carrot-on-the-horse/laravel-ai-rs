//! Ported from tests/Unit/Streaming/ProviderToolEventTest.php.
//!
//! PHP's `toArray()` is `StreamEvent::to_value()`.

use laravel_ai_rs::streaming::StreamEvent;
use laravel_ai_rs::streaming::events::ProviderToolEvent;
use serde_json::json;

#[test]
fn a_provider_tool_event_includes_the_invocation_it_belongs_to() {
    let event = StreamEvent::from(ProviderToolEvent {
        id: "event-1".into(),
        invocation_id: None,
        item_id: "search-1".into(),
        kind: "web_search_call".into(),
        data: json!({"query": "Laravel"}),
        status: "in_progress".into(),
        provider: "openai".into(),
        timestamp: 100,
    })
    .with_invocation_id("invocation-1");

    let array = event.to_value();

    assert_eq!(
        array,
        json!({
            "id": "event-1",
            "invocation_id": "invocation-1",
            "item_id": "search-1",
            "type": "web_search_call",
            "data": {"query": "Laravel"},
            "status": "in_progress",
            "timestamp": 100,
            "provider": "openai",
        })
    );
}

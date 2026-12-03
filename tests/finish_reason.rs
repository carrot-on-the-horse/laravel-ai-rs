//! Ported from tests/Unit/Responses/Data/FinishReasonTest.php.

use laravel_ai_rs::responses::data::FinishReason;

#[test]
fn finish_reason_enum_has_expected_cases() {
    assert_eq!(FinishReason::Stop.as_str(), "stop");
    assert_eq!(FinishReason::ToolCalls.as_str(), "tool_calls");
    assert_eq!(FinishReason::Length.as_str(), "length");
    assert_eq!(FinishReason::ContentFilter.as_str(), "content_filter");
    assert_eq!(FinishReason::Error.as_str(), "error");
    assert_eq!(FinishReason::Unknown.as_str(), "unknown");
    assert_eq!(serde_json::to_value(FinishReason::ToolCalls).unwrap(), "tool_calls");
}

//! Port of tests/Feature/VercelDataProtocolStreamTest.php.
//!
//! Skipped:
//! - "an unknown citation type is skipped instead of ending the stream": Rust citations are only
//!   `UrlCitation`, so there is no unknown citation type to stream.

mod common;

use common::protocol::*;
use laravel::foundation::Application;
use laravel_ai_rs::Error;
use laravel_ai_rs::approvals::PendingApproval;
use laravel_ai_rs::responses::data::TextUsage;
use laravel_ai_rs::streaming::VercelDataProtocol;
use laravel_ai_rs::streaming::events::StreamEvent;
use laravel_ai_rs::vercel::Vercel;
use serde_json::{Value, json};

async fn parts(events: Vec<StreamEvent>) -> Vec<Value> {
    protocol_parts(ok(events), VercelDataProtocol::new(None)).await
}

async fn parts_for(events: Vec<StreamEvent>, message_id: &str) -> Vec<Value> {
    protocol_parts(ok(events), VercelDataProtocol::new(Some(message_id.into()))).await
}

fn finish_part(reason: &str, usage: TextUsage) -> Value {
    json!({
        "type": "finish",
        "finishReason": reason,
        "messageMetadata": {
            "usage": {
                "inputTokens": usage.input_tokens,
                "outputTokens": usage.output_tokens,
                "totalTokens": usage.input_tokens + usage.output_tokens,
                "reasoningTokens": usage.reasoning_tokens,
                "cachedInputTokens": usage.cache_read_input_tokens,
            },
        },
    })
}

fn finish(reason: &str) -> Value {
    finish_part(reason, TextUsage::default())
}

fn none() -> TextUsage {
    TextUsage::default()
}

fn start() -> StreamEvent {
    stream_start("msg-1", "anthropic", "claude-sonnet-4-6")
}

#[tokio::test]
async fn a_text_stream_emits_start_delta_and_end_parts_for_the_message() {
    let parts = parts(vec![
        start(),
        text_start("event-1", "msg-1"),
        text_delta("event-2", "msg-1", "Hello."),
        text_end("event-3", "msg-1"),
        stream_end("event-4", "stop", none()),
    ])
    .await;

    assert_eq!(
        parts,
        vec![
            json!({"type": "start", "messageId": "msg-1"}),
            json!({"type": "start-step"}),
            json!({"type": "text-start", "id": "msg-1"}),
            json!({"type": "text-delta", "id": "msg-1", "delta": "Hello."}),
            json!({"type": "text-end", "id": "msg-1"}),
            json!({"type": "finish-step"}),
            finish("stop"),
            json!({"type": "done"}),
        ]
    );
}

#[tokio::test]
async fn a_reasoning_stream_emits_start_delta_and_end_parts_for_the_reasoning_block() {
    let parts = parts(vec![
        start(),
        reasoning_start("event-1", "reasoning-1"),
        reasoning_delta("event-2", "reasoning-1", "Considering the options."),
        reasoning_end("event-3", "reasoning-1"),
        stream_end("event-4", "stop", none()),
    ])
    .await;

    assert_eq!(
        parts,
        vec![
            json!({"type": "start", "messageId": "msg-1"}),
            json!({"type": "start-step"}),
            json!({"type": "reasoning-start", "id": "reasoning-1"}),
            json!({"type": "reasoning-delta", "id": "reasoning-1", "delta": "Considering the options."}),
            json!({"type": "reasoning-end", "id": "reasoning-1"}),
            json!({"type": "finish-step"}),
            finish("stop"),
            json!({"type": "done"}),
        ]
    );
}

#[tokio::test]
async fn a_cited_text_stream_emits_a_source_url_part_for_the_cited_page() {
    let parts = parts(vec![
        start(),
        text_start("event-1", "msg-1"),
        text_delta("event-2", "msg-1", "Laravel is a PHP framework."),
        citation("event-3", "msg-1", "https://laravel.com/docs", Some("Laravel Documentation")),
        text_end("event-4", "msg-1"),
        stream_end("event-5", "stop", none()),
    ])
    .await;

    assert_eq!(
        parts,
        vec![
            json!({"type": "start", "messageId": "msg-1"}),
            json!({"type": "start-step"}),
            json!({"type": "text-start", "id": "msg-1"}),
            json!({"type": "text-delta", "id": "msg-1", "delta": "Laravel is a PHP framework."}),
            json!({"type": "source-url", "sourceId": "https://laravel.com/docs", "url": "https://laravel.com/docs", "title": "Laravel Documentation"}),
            json!({"type": "text-end", "id": "msg-1"}),
            json!({"type": "finish-step"}),
            finish("stop"),
            json!({"type": "done"}),
        ]
    );
}

#[tokio::test]
async fn a_url_citation_without_a_title_omits_only_the_title_from_the_source_url_part() {
    let parts = parts(vec![
        start(),
        citation("event-1", "msg-1", "https://laravel.com/docs", None),
        stream_end("event-2", "stop", none()),
    ])
    .await;

    assert_eq!(parts[2], json!({"type": "source-url", "sourceId": "https://laravel.com/docs", "url": "https://laravel.com/docs"}));
}

#[tokio::test]
async fn a_failed_stream_emits_an_error_part_instead_of_a_finish_part() {
    let parts = parts(vec![start(), text_start("event-1", "msg-1"), error("event-2", "overloaded_error", "Overloaded")]).await;

    assert_eq!(
        parts,
        vec![
            json!({"type": "start", "messageId": "msg-1"}),
            json!({"type": "start-step"}),
            json!({"type": "text-start", "id": "msg-1"}),
            json!({"type": "error", "errorText": "Overloaded"}),
            json!({"type": "done"}),
        ]
    );
}

#[tokio::test]
async fn a_paused_stream_emits_an_approval_request_part_for_each_pending_approval() {
    let parts = parts(vec![
        start(),
        tool_call("event-1", "call-1", "DeleteFile", json!({"path": "a.txt"})),
        approval_request(
            "event-2",
            vec![PendingApproval::new("call-1", "DeleteFile", args(json!({"path": "a.txt"})), Some("Destructive operation."))],
        ),
        stream_end("event-3", "tool_calls", none()),
    ])
    .await;

    assert_eq!(
        parts,
        vec![
            json!({"type": "start", "messageId": "msg-1"}),
            json!({"type": "start-step"}),
            json!({"type": "tool-input-available", "toolCallId": "call-1", "toolName": "DeleteFile", "input": {"path": "a.txt"}}),
            json!({"type": "tool-approval-request", "toolCallId": "call-1", "approvalId": "call-1", "reason": "Destructive operation."}),
            json!({"type": "finish-step"}),
            finish("tool-calls"),
            json!({"type": "done"}),
        ]
    );
}

#[tokio::test]
async fn a_resumed_stream_emits_the_approved_tool_output_for_the_prior_turn_tool_call() {
    let parts = parts_for(
        vec![
            tool_result("event-1", result("call-1", "DeleteFile", json!({"path": "a.txt"}), "deleted"), true, None),
            stream_start("msg-2", "anthropic", "claude-sonnet-4-6"),
            text_delta("event-2", "msg-2", "Done."),
            stream_end("event-3", "stop", none()),
        ],
        "client-message-1",
    )
    .await;

    assert_eq!(
        parts,
        vec![
            json!({"type": "start", "messageId": "client-message-1"}),
            json!({"type": "start-step"}),
            json!({"type": "tool-output-available", "toolCallId": "call-1", "output": "deleted"}),
            json!({"type": "finish-step"}),
            json!({"type": "start-step"}),
            json!({"type": "text-delta", "id": "msg-2", "delta": "Done."}),
            json!({"type": "finish-step"}),
            finish("stop"),
            json!({"type": "done"}),
        ]
    );
}

#[tokio::test]
async fn a_resumed_stream_may_continue_an_existing_client_side_message() {
    let parts = parts_for(
        vec![
            tool_result("event-1", result("call-1", "DeleteFile", json!({"path": "a.txt"}), "deleted"), true, None),
            stream_start("msg-2", "anthropic", "claude-sonnet-4-6"),
            stream_end("event-2", "stop", none()),
        ],
        "client-message-1",
    )
    .await;

    assert_eq!(parts[0], json!({"type": "start", "messageId": "client-message-1"}));
    assert_eq!(types(&parts).iter().filter(|t| **t == "start").count(), 1);
}

#[tokio::test]
async fn a_resumed_chat_streams_the_approved_tool_output_into_its_assistant_message() {
    let chat = Vercel::chat([
        json!({"id": "m1", "role": "user", "parts": [{"type": "text", "text": "Delete a.txt"}]}),
        json!({"id": "m2", "role": "assistant", "parts": [
            {"type": "tool-DeleteFile", "toolCallId": "call-1", "state": "approval-responded", "input": {"path": "a.txt"}, "approval": {"id": "call-1", "approved": true}},
        ]}),
    ]);

    let parts = protocol_parts(
        ok(vec![
            tool_result("event-1", result("call-1", "DeleteFile", json!({"path": "a.txt"}), "deleted"), true, None),
            stream_end("event-2", "stop", none()),
        ]),
        chat.protocol(),
    )
    .await;

    assert_eq!(parts[0], json!({"type": "start", "messageId": "m2"}));
    assert_eq!(parts[2], json!({"type": "tool-output-available", "toolCallId": "call-1", "output": "deleted"}));
}

#[tokio::test]
async fn a_rejected_approval_streams_as_a_denied_tool_output() {
    let rejected = "The user rejected this tool call.";
    let parts = parts_for(
        vec![
            denied(tool_result("event-1", result("call-1", "DeleteFile", json!({"path": "a.txt"}), rejected), false, Some(rejected))),
            stream_end("event-2", "stop", none()),
        ],
        "client-message-1",
    )
    .await;

    assert_eq!(
        parts,
        vec![
            json!({"type": "start", "messageId": "client-message-1"}),
            json!({"type": "start-step"}),
            json!({"type": "tool-output-denied", "toolCallId": "call-1"}),
            json!({"type": "finish-step"}),
            finish("stop"),
            json!({"type": "done"}),
        ]
    );
}

#[tokio::test]
async fn a_tool_result_without_a_prior_call_or_existing_message_is_skipped() {
    let parts = parts(vec![
        tool_result("event-1", result("call-1", "DeleteFile", json!({"path": "a.txt"}), "deleted"), true, None),
        stream_end("event-2", "stop", none()),
    ])
    .await;

    assert_eq!(parts, vec![json!({"type": "done"})]);
}

#[tokio::test]
async fn an_unexecuted_tool_call_streams_as_a_tool_output_error() {
    let message = "The agent reached its maximum number of steps without running this tool call.";
    let parts = parts(vec![
        start(),
        tool_call("event-1", "call-1", "DeleteFile", json!({"path": "a.txt"})),
        tool_result("event-2", result("call-1", "DeleteFile", json!({"path": "a.txt"}), message), false, Some(message)),
        stream_end("event-3", "stop", none()),
    ])
    .await;

    assert_eq!(parts[3], json!({"type": "tool-output-error", "toolCallId": "call-1", "errorText": message}));
}

#[tokio::test]
async fn a_failed_tool_call_without_an_error_message_streams_a_default_error_text() {
    let parts = parts(vec![
        start(),
        tool_call("event-1", "call-1", "GetWeather", json!({"city": "Lisbon"})),
        tool_result("event-2", result("call-1", "GetWeather", json!({"city": "Lisbon"}), Value::Null), false, None),
        stream_end("event-3", "stop", none()),
    ])
    .await;

    assert_eq!(parts[3], json!({"type": "tool-output-error", "toolCallId": "call-1", "errorText": "The tool call failed."}));
}

#[tokio::test]
async fn the_finish_part_carries_the_stream_usage_and_finish_reason_as_message_metadata() {
    let parts = parts(vec![start(), text_delta("event-1", "msg-1", "Hello."), stream_end("event-2", "length", usage(10, 20))]).await;

    assert_eq!(parts[parts.len() - 2], finish_part("length", usage(10, 20)));
}

#[tokio::test]
async fn finish_reasons_outside_the_vercel_enum_emit_as_other() {
    let parts = parts(vec![start(), stream_end("event-1", "continue", none())]).await;

    assert_eq!(parts[parts.len() - 2], finish("other"));
}

#[tokio::test]
async fn an_unknown_finish_reason_emits_as_other() {
    let parts = parts(vec![start(), stream_end("event-1", "unknown", none())]).await;

    assert_eq!(parts[parts.len() - 2], finish("other"));
}

#[tokio::test]
async fn a_provider_tool_event_emits_as_a_custom_provider_part() {
    let parts = parts(vec![
        stream_start("msg-1", "openai", "gpt-5"),
        provider_tool_event("event-1", "search-1", "web_search_call", json!({"query": "Laravel"}), "in_progress", "openai"),
        stream_end("event-2", "stop", none()),
    ])
    .await;

    assert_eq!(
        parts[2],
        json!({
            "type": "custom",
            "kind": "openai.web_search_call",
            "providerMetadata": {"openai": {"itemId": "search-1", "status": "in_progress", "data": {"query": "Laravel"}}},
        })
    );
}

#[tokio::test]
async fn a_multi_step_stream_emits_one_finish_part_with_combined_usage_and_the_final_reason() {
    let parts = parts(vec![
        start(),
        tool_call("event-1", "call-1", "GetWeather", json!({"city": "Lisbon"})),
        stream_end("event-2", "tool_calls", usage(10, 5)),
        tool_result("event-3", result("call-1", "GetWeather", json!({"city": "Lisbon"}), "sunny"), true, None),
        start(),
        text_delta("event-4", "msg-1", "Sunny."),
        stream_end("event-5", "stop", usage(20, 15)),
    ])
    .await;

    let finishes: Vec<&Value> = parts.iter().filter(|p| p["type"] == "finish").collect();
    assert_eq!(finishes, vec![&finish_part("stop", usage(30, 20))]);
    assert_eq!(
        types(&parts),
        vec![
            "start",
            "start-step",
            "tool-input-available",
            "tool-output-available",
            "finish-step",
            "start-step",
            "text-delta",
            "finish-step",
            "finish",
            "done",
        ]
    );
}

#[laravel::test(app = app)]
async fn an_exception_mid_stream_is_reported_and_emitted_as_a_masked_terminal_error_part(_app: Application) {
    let message = "SQLSTATE[HY000] [2002] Connection refused (vercel)";

    let parts = protocol_parts(
        vec![Ok(start()), Ok(text_delta("event-1", "msg-1", "Hel")), Err(runtime(message))],
        VercelDataProtocol::new(None),
    )
    .await;

    assert_eq!(
        parts,
        vec![
            json!({"type": "start", "messageId": "msg-1"}),
            json!({"type": "start-step"}),
            json!({"type": "text-delta", "id": "msg-1", "delta": "Hel"}),
            json!({"type": "error", "errorText": "An error occurred."}),
            json!({"type": "done"}),
        ]
    );
    assert!(reported(message));
}

#[laravel::test(app = app)]
async fn a_provider_stream_error_followed_by_the_loop_exception_emits_a_single_error_part(_app: Application) {
    let message = "Overloaded (vercel provider stream error)";
    let event = error("event-2", "overloaded_error", message);
    let StreamEvent::Error(inner) = event.clone() else { unreachable!() };

    let parts = protocol_parts(
        vec![Ok(start()), Ok(text_delta("event-1", "msg-1", "Hel")), Ok(event), Err(Error::Stream(Some(Box::new(inner))))],
        VercelDataProtocol::new(None),
    )
    .await;

    assert_eq!(
        parts,
        vec![
            json!({"type": "start", "messageId": "msg-1"}),
            json!({"type": "start-step"}),
            json!({"type": "text-delta", "id": "msg-1", "delta": "Hel"}),
            json!({"type": "error", "errorText": message}),
            json!({"type": "done"}),
        ]
    );
    assert!(!reported(message));
}

#[laravel::test(app = app)]
async fn an_unexpected_exception_after_an_error_part_is_still_reported(_app: Application) {
    let message = "Broken pipe (vercel)";

    let parts = protocol_parts(
        vec![Ok(start()), Ok(error("event-1", "overloaded_error", "Overloaded")), Err(runtime(message))],
        VercelDataProtocol::new(None),
    )
    .await;

    assert_eq!(types(&parts).iter().filter(|t| **t == "error").count(), 1);
    assert!(reported(message));
}

#[tokio::test]
async fn a_stream_end_after_an_error_does_not_emit_finish_parts() {
    let parts = parts(vec![start(), error("event-1", "overloaded_error", "Overloaded"), stream_end("event-2", "error", none())]).await;

    assert_eq!(
        parts,
        vec![
            json!({"type": "start", "messageId": "msg-1"}),
            json!({"type": "start-step"}),
            json!({"type": "error", "errorText": "Overloaded"}),
            json!({"type": "done"}),
        ]
    );
}

#[tokio::test]
async fn a_tool_executed_within_the_stream_emits_its_input_and_output_parts() {
    let parts = parts(vec![
        start(),
        tool_call("event-1", "call-1", "GetWeather", json!({"city": "Lisbon"})),
        tool_result("event-2", result("call-1", "GetWeather", json!({"city": "Lisbon"}), "sunny"), true, None),
        stream_end("event-3", "stop", none()),
    ])
    .await;

    assert_eq!(
        parts,
        vec![
            json!({"type": "start", "messageId": "msg-1"}),
            json!({"type": "start-step"}),
            json!({"type": "tool-input-available", "toolCallId": "call-1", "toolName": "GetWeather", "input": {"city": "Lisbon"}}),
            json!({"type": "tool-output-available", "toolCallId": "call-1", "output": "sunny"}),
            json!({"type": "finish-step"}),
            finish("stop"),
            json!({"type": "done"}),
        ]
    );
}

#[tokio::test]
async fn a_tool_input_streamed_by_the_provider_emits_start_and_delta_parts_before_the_input_is_available() {
    let parts = parts(vec![
        start(),
        tool_input_start("event-1", "call-1", "GetWeather"),
        tool_input_delta("event-2", "call-1", "{\"city\":"),
        tool_input_delta("event-3", "call-1", "\"Lisbon\"}"),
        tool_call("event-4", "call-1", "GetWeather", json!({"city": "Lisbon"})),
        tool_result("event-5", result("call-1", "GetWeather", json!({"city": "Lisbon"}), "sunny"), true, None),
        stream_end("event-6", "stop", none()),
    ])
    .await;

    assert_eq!(
        parts,
        vec![
            json!({"type": "start", "messageId": "msg-1"}),
            json!({"type": "start-step"}),
            json!({"type": "tool-input-start", "toolCallId": "call-1", "toolName": "GetWeather"}),
            json!({"type": "tool-input-delta", "toolCallId": "call-1", "inputTextDelta": "{\"city\":"}),
            json!({"type": "tool-input-delta", "toolCallId": "call-1", "inputTextDelta": "\"Lisbon\"}"}),
            json!({"type": "tool-input-available", "toolCallId": "call-1", "toolName": "GetWeather", "input": {"city": "Lisbon"}}),
            json!({"type": "tool-output-available", "toolCallId": "call-1", "output": "sunny"}),
            json!({"type": "finish-step"}),
            finish("stop"),
            json!({"type": "done"}),
        ]
    );
}

#[tokio::test]
async fn a_tool_input_that_never_completed_emits_an_input_error_part() {
    let message = "This tool call was not executed because its input did not complete.";
    let parts = parts(vec![
        start(),
        tool_input_start("event-1", "call-1", "GetWeather"),
        tool_input_delta("event-2", "call-1", "{\"city\":"),
        tool_input_error("event-3", "call-1", "GetWeather", "{\"city\":", message),
        stream_end("event-4", "length", none()),
    ])
    .await;

    assert_eq!(
        parts,
        vec![
            json!({"type": "start", "messageId": "msg-1"}),
            json!({"type": "start-step"}),
            json!({"type": "tool-input-start", "toolCallId": "call-1", "toolName": "GetWeather"}),
            json!({"type": "tool-input-delta", "toolCallId": "call-1", "inputTextDelta": "{\"city\":"}),
            json!({"type": "tool-input-error", "toolCallId": "call-1", "toolName": "GetWeather", "input": "{\"city\":", "errorText": message}),
            json!({"type": "finish-step"}),
            finish("length"),
            json!({"type": "done"}),
        ]
    );
}

#[tokio::test]
async fn a_tool_input_error_for_a_call_that_never_started_still_emits_an_input_error_part() {
    let message = "This tool call was not executed because its input did not complete.";
    let parts = parts(vec![start(), tool_input_error("event-1", "call-1", "GetWeather", "", message), stream_end("event-2", "stop", none())]).await;

    assert_eq!(parts[2], json!({"type": "tool-input-error", "toolCallId": "call-1", "toolName": "GetWeather", "input": "", "errorText": message}));
}

#[tokio::test]
async fn a_tool_still_producing_its_output_emits_preliminary_parts_without_changing_the_run_lifecycle() {
    let task = json!({"task": "Report"});
    let parts = parts(vec![
        start(),
        text_delta("event-1", "msg-1", "Working on it."),
        tool_call("event-2", "call-1", "document_specialist", task.clone()),
        preliminary(tool_result("event-3", result("call-1", "document_specialist", task.clone(), "internal monologue"), true, None)),
        tool_result("event-4", result("call-1", "document_specialist", task.clone(), "done"), true, None),
        text_delta("event-5", "msg-1", " Done."),
        stream_end("event-6", "stop", none()),
    ])
    .await;

    assert_eq!(
        parts,
        vec![
            json!({"type": "start", "messageId": "msg-1"}),
            json!({"type": "start-step"}),
            json!({"type": "text-delta", "id": "msg-1", "delta": "Working on it."}),
            json!({"type": "tool-input-available", "toolCallId": "call-1", "toolName": "document_specialist", "input": {"task": "Report"}}),
            json!({"type": "tool-output-available", "toolCallId": "call-1", "output": "internal monologue", "preliminary": true}),
            json!({"type": "tool-output-available", "toolCallId": "call-1", "output": "done"}),
            json!({"type": "text-delta", "id": "msg-1", "delta": " Done."}),
            json!({"type": "finish-step"}),
            finish("stop"),
            json!({"type": "done"}),
        ]
    );
}

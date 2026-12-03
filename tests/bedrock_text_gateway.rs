//! Ported from tests/Unit/Gateway/Bedrock/BedrockTextGatewayTest.php.
//!
//! PHP calls the gateway's protected helpers through a subclass; here they are the public
//! functions of `gateway::bedrock::request` and `gateway::bedrock::attachments`. The REST API
//! takes attachment bytes base64-encoded, so the tests decode them before comparing. The model
//! is part of the request URL, so the converse parameters carry no `modelId`. PHP's
//! `buildAssistantConversationMessage()` and `buildToolResultConversationMessage()` build the
//! same messages as `format_assistant_message()` and `format_tool_result_message()`. An
//! uploaded file, which a Rust attachment can't be, is replaced by an audio attachment, which
//! Bedrock doesn't support either; a non-tool value in the tool list, which Rust's types rule
//! out, by a provider tool, which `format_tools()` leaves out likewise.
//!
//! Skipped:
//! - "generic non assistant message falls back to user role": a Rust `Message` has no generic
//!   role, so `Message::new("tool_result", ..)` is rejected rather than formatted.
//! - "resolve max steps returns one when no tools", "resolve max steps honors explicit option"
//!   and "resolve max steps falls back to tool count times one and a half": the shared text
//!   loop resolves the step budget for every gateway, and Bedrock has none of its own.

mod common;

use std::sync::Arc;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use laravel_ai_rs::files::{Audio, Document, File, FileSource, Image};
use laravel_ai_rs::gateway::TextGenerationOptions;
use laravel_ai_rs::gateway::bedrock::attachments::{document_format, image_format, map_attachment};
use laravel_ai_rs::gateway::bedrock::request::{
    build_converse_parameters, build_inference_config, build_schema_tools, build_tool_config, format_assistant_message, format_messages,
    format_tool_result_message, format_tools, format_user_message,
};
use laravel_ai_rs::messages::{AssistantMessage, Message, ToolResultMessage, UserMessage};
use laravel_ai_rs::provider_tools::WebSearch;
use laravel_ai_rs::responses::data::{ToolCall, ToolResult};
use laravel_ai_rs::{Error, Tool, ToolError, ToolRequest};
use serde_json::{Map, Value, json};

use common::agents::ProviderOptionsAgent;
use common::tools::NamedTool;

struct BedrockSampleTool;

#[async_trait::async_trait]
impl Tool for BedrockSampleTool {
    fn name(&self) -> String {
        "BedrockSampleTool".into()
    }

    fn description(&self) -> String {
        "Sample description".into()
    }

    async fn handle(&self, _request: ToolRequest) -> Result<String, ToolError> {
        Ok("ok".into())
    }
}

fn args(value: Value) -> Map<String, Value> {
    value.as_object().cloned().unwrap()
}

fn b64(bytes: &str) -> String {
    STANDARD.encode(bytes)
}

fn decoded(value: &Value) -> String {
    String::from_utf8(STANDARD.decode(value.as_str().unwrap()).unwrap()).unwrap()
}

async fn formatted(messages: Vec<Message>) -> Vec<Value> {
    format_messages(&messages).await.unwrap()
}

async fn user_message(content: &str, attachments: Vec<File>) -> Value {
    format_user_message(&UserMessage { content: content.into(), attachments }).await.unwrap()
}

async fn mapped_error(file: File) -> String {
    match map_attachment(&file).await.unwrap_err() {
        Error::InvalidArgument(message) => message,
        other => panic!("expected an invalid argument, got {other:?}"),
    }
}

fn sample_tools(count: usize) -> Vec<Arc<dyn Tool>> {
    (0..count).map(|_| Arc::new(BedrockSampleTool) as Arc<dyn Tool>).collect()
}

#[tokio::test]
async fn user_message_is_formatted_with_text_block() {
    assert_eq!(formatted(vec![Message::user("hello")]).await, [json!({"role": "user", "content": [{"text": "hello"}]})]);
}

#[tokio::test]
async fn assistant_message_is_formatted_with_text_block() {
    assert_eq!(formatted(vec![Message::assistant("hi there")]).await, [json!({"role": "assistant", "content": [{"text": "hi there"}]})]);
}

#[tokio::test]
async fn assistant_message_with_tool_calls_is_formatted_with_tool_use_blocks() {
    let assistant = Message::assistant_with_tool_calls("calling tool", vec![ToolCall::new("tool-1", "RandomGenerator", args(json!({"n": 5})))]);

    assert_eq!(
        formatted(vec![assistant]).await[0],
        json!({
            "role": "assistant",
            "content": [
                {"text": "calling tool"},
                {"toolUse": {"toolUseId": "tool-1", "name": "RandomGenerator", "input": {"n": 5}}},
            ],
        })
    );
}

#[tokio::test]
async fn assistant_message_with_empty_tool_input_is_formatted_as_a_json_object() {
    let assistant = Message::assistant_with_tool_calls("", vec![ToolCall::new("tool-1", "NoArgGenerator", Map::new())]);

    let input = formatted(vec![assistant]).await[0]["content"][0]["toolUse"]["input"].clone();

    assert_eq!(input.to_string(), "{}");
}

#[tokio::test]
async fn assistant_message_with_replayblocks_is_formatted_verbatim() {
    let message = Message::Assistant(AssistantMessage {
        content: "Hello".into(),
        tool_calls: vec![ToolCall::new("tool-1", "doIt", Map::new())],
        replay_blocks: vec![
            json!({"reasoningContent": {"reasoningText": {"text": "think", "signature": "sig"}}}),
            json!({"text": "Hello"}),
            json!({"toolUse": {"toolUseId": "tool-1", "name": "doIt", "input": []}}),
        ],
        ..Default::default()
    });

    let formatted = formatted(vec![message]).await;
    let content = &formatted[0]["content"];

    assert_eq!(formatted[0]["role"], "assistant");
    assert_eq!(content[0], json!({"reasoningContent": {"reasoningText": {"text": "think", "signature": "sig"}}}));
    assert_eq!(content[1], json!({"text": "Hello"}));
    assert_eq!(content[2]["toolUse"]["toolUseId"], "tool-1");
    assert_eq!(content[2]["toolUse"]["name"], "doIt");
    assert_eq!(content[2]["toolUse"]["input"].to_string(), "{}");
}

#[tokio::test]
async fn tool_result_message_is_formatted_with_tool_result_blocks() {
    let message = Message::tool_results(vec![ToolResult::new("tool-1", "RandomGenerator", Map::new(), "the result")]);

    assert_eq!(
        formatted(vec![message]).await[0],
        json!({"role": "user", "content": [{"toolResult": {"toolUseId": "tool-1", "content": [{"text": "the result"}]}}]})
    );
}

#[tokio::test]
async fn tool_result_non_string_results_are_json_encoded() {
    let message = Message::tool_results(vec![ToolResult::new("tool-1", "RandomGenerator", Map::new(), json!({"answer": 42}))]);

    assert_eq!(formatted(vec![message]).await[0]["content"][0]["toolResult"]["content"][0]["text"], r#"{"answer":42}"#);
}

#[tokio::test]
async fn array_shaped_message_is_formatted() {
    let message = Message::try_from_value(&json!({"role": "assistant", "content": "hello"})).unwrap();

    assert_eq!(formatted(vec![message]).await[0], json!({"role": "assistant", "content": [{"text": "hello"}]}));
}

#[tokio::test]
async fn user_message_with_pdf_document_attachment_produces_document_block() {
    let formatted = user_message("here", vec![Document::from_base64(b64("pdf-bytes"), Some("application/pdf"))]).await;

    assert_eq!(formatted["role"], "user");
    assert_eq!(formatted["content"][0], json!({"text": "here"}));
    assert_eq!(formatted["content"][1]["document"]["format"], "pdf");
    assert_eq!(formatted["content"][1]["document"]["name"], "document");
    assert_eq!(decoded(&formatted["content"][1]["document"]["source"]["bytes"]), "pdf-bytes");
}

#[tokio::test]
async fn s3_document_attachment_is_sent_as_s3location_reference() {
    let document = Document::from_s3("s3://my-bucket/path/report.pdf", None).with_mime_type("application/pdf").named("report");

    let formatted = user_message("summarize this", vec![document]).await;

    assert_eq!(formatted["content"][1]["document"]["format"], "pdf");
    assert_eq!(formatted["content"][1]["document"]["name"], "report");
    assert_eq!(formatted["content"][1]["document"]["source"], json!({"s3Location": {"uri": "s3://my-bucket/path/report.pdf"}}));
}

#[tokio::test]
async fn s3_document_attachment_includes_bucketowner_when_set() {
    let document = Document::from_s3("s3://my-bucket/path/report.pdf", Some("123456789012")).with_mime_type("application/pdf").named("report");

    let formatted = user_message("summarize this", vec![document]).await;

    assert_eq!(
        formatted["content"][1]["document"]["source"],
        json!({"s3Location": {"uri": "s3://my-bucket/path/report.pdf", "bucketOwner": "123456789012"}})
    );
}

#[test]
fn s3_document_can_be_created_with_constructor_from_s3_url() {
    let document = Document::from_s3("s3://my-bucket/path/report.pdf", None);

    assert!(matches!(&document.source, FileSource::S3 { url, .. } if url == "s3://my-bucket/path/report.pdf"));
}

#[tokio::test]
async fn s3_document_content_throws_unsupported_exception() {
    let error = Document::from_s3("s3://my-bucket/path/report.pdf", None).content().await.unwrap_err();

    assert!(matches!(error, Error::InvalidArgument(_)), "{error:?}");
}

#[test]
fn document_format_maps_common_mime_types() {
    let cases = [
        ("application/pdf", "pdf"),
        ("text/csv", "csv"),
        ("application/msword", "doc"),
        ("application/vnd.openxmlformats-officedocument.wordprocessingml.document", "docx"),
        ("application/vnd.ms-excel", "xls"),
        ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "xlsx"),
        ("text/html", "html"),
        ("text/markdown", "md"),
        ("text/x-markdown", "md"),
        ("text/plain; charset=utf-8", "txt"),
    ];
    for (mime, format) in cases {
        assert_eq!(document_format(Some(mime)), Some(format), "{mime}");
    }
    assert_eq!(document_format(Document::from_base64(b64("doc-bytes"), None).declared_mime_type()), None);
}

#[tokio::test]
async fn user_message_with_base64_image_attachment_produces_image_block() {
    let formatted = user_message("see this", vec![Image::from_base64(b64("image-bytes"), Some("image/png"))]).await;

    assert_eq!(formatted["role"], "user");
    assert_eq!(formatted["content"][0], json!({"text": "see this"}));
    assert_eq!(formatted["content"][1]["image"]["format"], "png");
    assert_eq!(decoded(&formatted["content"][1]["image"]["source"]["bytes"]), "image-bytes");
}

#[tokio::test]
async fn local_image_attachment_is_read_from_disk_into_bytes() {
    let path = std::env::temp_dir().join(format!("bedrock-image-{}", std::process::id()));
    std::fs::write(&path, "local-image-bytes").unwrap();

    let mapped = map_attachment(&Image::from_path(&path).with_mime_type("image/jpeg")).await;
    let _ = std::fs::remove_file(&path);
    let mapped = mapped.unwrap();

    assert_eq!(mapped["image"]["format"], "jpeg");
    assert_eq!(decoded(&mapped["image"]["source"]["bytes"]), "local-image-bytes");
}

#[tokio::test]
async fn remote_image_attachment_is_rejected() {
    let message = mapped_error(Image::from_url("https://example.com/cat.png").with_mime_type("image/png")).await;

    assert!(message.contains("Remote attachments are not supported by Bedrock"), "{message}");
}

#[tokio::test]
async fn provider_image_attachment_is_rejected() {
    let message = mapped_error(Image::from_id("img_123")).await;

    assert!(message.contains("Provider-stored attachments are not supported by Bedrock"), "{message}");
}

#[tokio::test]
async fn uploaded_file_attachment_is_rejected_as_unsupported() {
    let message = mapped_error(Audio::from_base64(b64("audio-bytes"), Some("audio/mpeg"))).await;

    assert!(message.contains("Unsupported attachment type"), "{message}");
}

#[tokio::test]
async fn image_format_maps_common_image_mime_types() {
    for (mime, format) in [("image/png", "png"), ("image/jpeg", "jpeg"), ("image/jpg", "jpeg"), ("image/gif", "gif"), ("image/webp", "webp")] {
        assert_eq!(image_format(&Image::from_base64(b64("image-bytes"), Some(mime))).await.unwrap(), format, "{mime}");
    }
}

#[tokio::test]
async fn image_format_throws_when_mime_type_is_unsupported() {
    let error = image_format(&Image::from_base64(b64("image-bytes"), Some("image/unsupported"))).await.unwrap_err();

    assert!(matches!(&error, Error::InvalidArgument(m) if m.contains("Unsupported image MIME type [image/unsupported]")), "{error:?}");
}

#[tokio::test]
async fn image_format_throws_when_mime_type_is_missing() {
    let error = image_format(&Image::from_base64(b64("image-bytes"), None)).await.unwrap_err();

    assert!(matches!(&error, Error::InvalidArgument(m) if m.contains("Unable to determine MIME type")), "{error:?}");
}

#[test]
fn format_tools_produces_converse_tool_specs() {
    let formatted = format_tools(&sample_tools(1));

    assert_eq!(formatted.len(), 1);
    assert_eq!(formatted[0]["toolSpec"]["name"], "BedrockSampleTool");
    assert_eq!(formatted[0]["toolSpec"]["description"], "Sample description");
    assert!(formatted[0]["toolSpec"]["inputSchema"]["json"].is_object());
}

#[test]
fn format_tools_uses_a_tool_name_method_when_present() {
    let formatted = format_tools(&[Arc::new(NamedTool::new("aliased_tool")) as Arc<dyn Tool>]);

    assert_eq!(formatted.len(), 1);
    assert_eq!(formatted[0]["toolSpec"]["name"], "aliased_tool");
}

#[test]
fn format_tools_ignores_non_tool_values() {
    let formatted = format_tools(&[Arc::new(BedrockSampleTool) as Arc<dyn Tool>, Arc::new(WebSearch::new())]);

    assert_eq!(formatted.len(), 1);
}

#[test]
fn build_schema_tools_prepends_structured_output_tool() {
    let schema_tools = build_schema_tools(&vec![], &sample_tools(1));

    assert_eq!(schema_tools.len(), 2);
    assert_eq!(schema_tools[0]["toolSpec"]["name"], "structured_output");
    assert!(schema_tools[0]["toolSpec"]["inputSchema"]["json"].is_object());
    assert_eq!(schema_tools[1]["toolSpec"]["name"], "BedrockSampleTool");
}

#[test]
fn build_tool_config_returns_null_when_no_tools_present() {
    assert_eq!(build_tool_config(None, None, true, false), None);
}

#[test]
fn build_tool_config_returns_formatted_tools_when_no_schema_present() {
    let formatted = vec![json!({"toolSpec": {"name": "X"}})];

    assert_eq!(build_tool_config(None, Some(formatted.clone()), false, false), Some(json!({"tools": formatted})));
}

#[test]
fn build_tool_config_uses_auto_tool_choice_on_non_final_schema_step() {
    let schema_tools = vec![json!({"toolSpec": {"name": "structured_output"}})];

    let config = build_tool_config(Some(schema_tools.clone()), None, false, false).unwrap();

    assert_eq!(config["tools"], json!(schema_tools));
    assert!(config["toolChoice"].get("auto").is_some());
}

#[test]
fn build_tool_config_forces_structured_tool_on_final_schema_step() {
    let config = build_tool_config(Some(vec![json!({"toolSpec": {"name": "structured_output"}})]), None, false, true).unwrap();

    assert_eq!(config["toolChoice"], json!({"tool": {"name": "structured_output"}}));
}

#[test]
fn build_tool_config_forces_structured_tool_when_no_real_tools_provided() {
    let config = build_tool_config(Some(vec![json!({"toolSpec": {"name": "structured_output"}})]), None, true, false).unwrap();

    assert_eq!(config["toolChoice"], json!({"tool": {"name": "structured_output"}}));
}

#[test]
fn build_inference_config_is_empty_without_options() {
    assert!(build_inference_config(None).is_empty());
}

#[test]
fn build_inference_config_maps_max_tokens_and_temperature() {
    let options = TextGenerationOptions { max_tokens: Some(500), temperature: Some(0.7), ..Default::default() };

    assert_eq!(Value::Object(build_inference_config(Some(&options))), json!({"maxTokens": 500, "temperature": 0.7}));
}

#[test]
fn build_inference_config_includes_temperature_of_zero() {
    let options = TextGenerationOptions { temperature: Some(0.0), ..Default::default() };

    assert_eq!(Value::Object(build_inference_config(Some(&options))), json!({"temperature": 0.0}));
}

#[test]
fn build_assistant_conversation_message_omits_text_block_when_empty() {
    let message = format_assistant_message(&AssistantMessage { tool_calls: vec![ToolCall::new("t-1", "X", Map::new())], ..Default::default() });

    let content = message["content"].as_array().unwrap();
    assert_eq!(content.len(), 1);
    assert_eq!(content[0]["toolUse"]["name"], "X");
}

#[test]
fn build_assistant_conversation_message_includes_text_and_tool_calls() {
    let message = format_assistant_message(&AssistantMessage {
        content: "thinking".into(),
        tool_calls: vec![ToolCall::new("t-1", "X", args(json!({"a": 1})))],
        ..Default::default()
    });

    assert_eq!(message["content"], json!([{"text": "thinking"}, {"toolUse": {"toolUseId": "t-1", "name": "X", "input": {"a": 1}}}]));
}

#[test]
fn build_tool_result_conversation_message_uses_array_form() {
    let message = format_tool_result_message(&ToolResultMessage { tool_results: vec![ToolResult::new("t-1", "X", Map::new(), json!({"out": true}))] });

    assert_eq!(message, json!({"role": "user", "content": [{"toolResult": {"toolUseId": "t-1", "content": [{"text": r#"{"out":true}"#}]}}]}));
}

#[test]
fn build_converse_parameters_attaches_system_instructions() {
    let messages = vec![json!({"role": "user", "content": [{"text": "hi"}]})];

    let params = build_converse_parameters(Some("you are helpful"), messages.clone(), None, None, true, None, false, None).unwrap();

    assert_eq!(params["system"], json!([{"text": "you are helpful"}]));
    assert_eq!(params["messages"], json!(messages));
    assert!(params.get("toolConfig").is_none());
    assert!(params.get("inferenceConfig").is_none());
}

#[test]
fn build_converse_parameters_includes_tool_config_and_inference_config_when_present() {
    let formatted_tools = vec![json!({"toolSpec": {"name": "X"}})];
    let options = TextGenerationOptions { max_tokens: Some(100), ..Default::default() };

    let params = build_converse_parameters(None, vec![], None, Some(formatted_tools.clone()), false, Some(&options), false, None).unwrap();

    assert!(params.get("system").is_none());
    assert_eq!(params["toolConfig"], json!({"tools": formatted_tools}));
    assert_eq!(params["inferenceConfig"], json!({"maxTokens": 100}));
}

#[test]
fn build_converse_parameters_flat_merges_agent_provider_options_for_bedrock() {
    let options = TextGenerationOptions::for_agent(Arc::new(ProviderOptionsAgent));

    let params =
        build_converse_parameters(None, vec![json!({"role": "user", "content": [{"text": "hi"}]})], None, None, true, Some(&options), false, None).unwrap();

    assert_eq!(params["additionalModelRequestFields"], json!({"thinking": {"type": "adaptive"}, "output_config": {"effort": "high"}}));
    assert_eq!(params["guardrailConfig"], json!({"guardrailIdentifier": "gr-1", "guardrailVersion": "1"}));
}

#[test]
fn build_converse_parameters_omits_provider_options_when_agent_has_none() {
    let params = build_converse_parameters(None, vec![json!({"role": "user", "content": [{"text": "hi"}]})], None, None, true, None, false, None).unwrap();

    assert!(params.get("additionalModelRequestFields").is_none());
    assert!(params.get("guardrailConfig").is_none());
}

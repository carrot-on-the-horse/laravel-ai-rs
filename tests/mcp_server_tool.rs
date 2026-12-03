//! Ported from tests/Unit/Tools/McpServerToolTest.php.
//!
//! PHP's `laravel/mcp` server tools are `McpServerPrimitive`s answering with an `McpReply`: a
//! response, the responses PHP yields or returns as an array (strings become text responses),
//! or structured content.
//!
//! Skipped:
//! - "it detects mcp server tool primitives": PHP's `McpServerTool::supports()` checks an
//!   arbitrary value's class at runtime; `McpServerTool::new` only accepts an
//!   `McpServerPrimitive`, so the compiler makes that check.
//! - "the mcp request binding is cleared after the call": PHP binds the MCP request in the
//!   container for the call. A Rust server tool is handed its request, so nothing is bound.

use std::sync::Mutex;

use laravel_ai_rs::json_schema::{JsonSchema, Type};
use laravel_ai_rs::object_schema::ObjectSchema;
use laravel_ai_rs::tools::McpServerTool;
use laravel_ai_rs::tools::mcp::{McpReply, McpRequest, McpResponse, McpServerPrimitive};
use laravel_ai_rs::{Error, Tool, ToolRequest};
use serde_json::{Map, Value, json};

fn request(arguments: Value) -> ToolRequest {
    let Value::Object(arguments) = arguments else { unreachable!() };
    ToolRequest::new(arguments)
}

/// `FakeMcpServerTool`.
#[derive(Default)]
struct FakeMcpServerTool {
    invocations: Mutex<Vec<Value>>,
}

#[async_trait::async_trait]
impl McpServerPrimitive for FakeMcpServerTool {
    fn description(&self) -> String {
        "Fetches the current weather for a city.".into()
    }

    fn schema(&self) -> Vec<(String, Type)> {
        vec![
            ("city".into(), JsonSchema::string().description("The city to get the weather for.").required()),
            ("units".into(), JsonSchema::string().enum_values(["celsius", "fahrenheit"]).default("celsius")),
        ]
    }

    async fn handle(&self, request: McpRequest) -> Result<McpReply, Error> {
        self.invocations.lock().unwrap().push(Value::Object(request.all().clone()));
        Ok(McpResponse::text(format!("Sunny in {}.", request.get("city").and_then(Value::as_str).unwrap_or_default())).into())
    }
}

/// `FakeStructuredMcpServerTool`.
struct FakeStructuredMcpServerTool;

#[async_trait::async_trait]
impl McpServerPrimitive for FakeStructuredMcpServerTool {
    fn description(&self) -> String {
        "Structured weather.".into()
    }

    async fn handle(&self, _request: McpRequest) -> Result<McpReply, Error> {
        let Value::Object(content) = json!({"temperature": 72, "conditions": "Sunny", "url": "https://example.com/report"}) else { unreachable!() };
        Ok(McpReply::structured(content))
    }
}

/// `FakeErroringMcpServerTool`.
struct FakeErroringMcpServerTool;

#[async_trait::async_trait]
impl McpServerPrimitive for FakeErroringMcpServerTool {
    fn description(&self) -> String {
        "Fails.".into()
    }

    async fn handle(&self, _request: McpRequest) -> Result<McpReply, Error> {
        Ok(McpResponse::error("Something went wrong.").into())
    }
}

/// `FakeStreamingMcpServerTool`: a notification, then text responses.
struct FakeStreamingMcpServerTool;

#[async_trait::async_trait]
impl McpServerPrimitive for FakeStreamingMcpServerTool {
    fn description(&self) -> String {
        "Streams.".into()
    }

    async fn handle(&self, _request: McpRequest) -> Result<McpReply, Error> {
        Ok(vec![
            McpResponse::notification("processing/progress", json!({"step": 1})),
            McpResponse::text("First. "),
            McpResponse::text("Second. "),
            McpResponse::text("Third."),
        ]
        .into())
    }
}

/// `FakeArrayMcpServerTool`.
struct FakeArrayMcpServerTool;

#[async_trait::async_trait]
impl McpServerPrimitive for FakeArrayMcpServerTool {
    fn description(&self) -> String {
        "Answers with an array.".into()
    }

    async fn handle(&self, _request: McpRequest) -> Result<McpReply, Error> {
        Ok(vec![McpResponse::text("First. "), McpResponse::text("Second. "), McpResponse::text("Third.")].into())
    }
}

#[test]
fn it_exposes_the_tool_name_description_and_schema() {
    let tool = McpServerTool::new(FakeMcpServerTool::default());

    assert_eq!(tool.name(), "fake-mcp-server-tool");
    assert_eq!(tool.description(), "Fetches the current weather for a city.");

    let schema = ObjectSchema::new(tool.schema()).to_schema();
    assert_eq!(schema["required"], json!(["city"]));
    assert_eq!(schema["properties"]["city"], json!({"type": "string", "description": "The city to get the weather for."}));
    assert_eq!(schema["properties"]["units"], json!({"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"}));
}

#[laravel::test]
async fn it_invokes_the_underlying_tool_and_returns_text_content() {
    let server_tool = std::sync::Arc::new(FakeMcpServerTool::default());
    let tool = McpServerTool::from_arc(server_tool.clone());

    assert_eq!(tool.handle(request(json!({"city": "Paris"}))).await.unwrap(), "Sunny in Paris.");
    assert_eq!(*server_tool.invocations.lock().unwrap(), [json!({"city": "Paris"})]);
}

#[laravel::test]
async fn it_serializes_structured_tool_responses_as_json() {
    let result: Map<String, Value> =
        serde_json::from_str(&McpServerTool::new(FakeStructuredMcpServerTool).handle(request(json!({"city": "Paris"}))).await.unwrap()).unwrap();

    assert_eq!(result["temperature"], 72);
    assert_eq!(result["conditions"], "Sunny");
}

#[laravel::test]
async fn it_does_not_escape_slashes_in_structured_content_json() {
    let result = McpServerTool::new(FakeStructuredMcpServerTool).handle(request(json!({"city": "Paris"}))).await.unwrap();

    assert!(result.contains(r#""url":"https://example.com/report""#), "{result}");
}

#[laravel::test]
async fn it_surfaces_tool_errors_with_the_standard_prefix() {
    assert_eq!(McpServerTool::new(FakeErroringMcpServerTool).handle(request(json!({}))).await.unwrap(), "MCP tool error: Something went wrong.");
}

#[laravel::test]
async fn it_returns_only_the_final_yielded_response_and_ignores_notifications_and_intermediate_updates() {
    assert_eq!(McpServerTool::new(FakeStreamingMcpServerTool).handle(request(json!({}))).await.unwrap(), "Third.");
}

#[laravel::test]
async fn it_returns_only_the_final_item_from_an_array_response() {
    assert_eq!(McpServerTool::new(FakeArrayMcpServerTool).handle(request(json!({}))).await.unwrap(), "Third.");
}

/// A tool whose last response reads the request it was called with.
struct RequestReadingTool;

#[async_trait::async_trait]
impl McpServerPrimitive for RequestReadingTool {
    fn description(&self) -> String {
        "Reads its request.".into()
    }

    async fn handle(&self, request: McpRequest) -> Result<McpReply, Error> {
        let city = request.get("city").and_then(Value::as_str).unwrap_or_default().to_string();
        Ok(vec![McpResponse::text("First. "), McpResponse::text(city)].into())
    }
}

#[laravel::test]
async fn lazily_yielded_responses_still_resolve_the_scoped_mcp_request() {
    assert_eq!(McpServerTool::new(RequestReadingTool).handle(request(json!({"city": "Paris"}))).await.unwrap(), "Paris");
}

//! Ported from tests/Unit/Tools/McpToolTest.php.
//!
//! PHP's `laravel/mcp` client tool is the `McpClientTool` trait; `FakeMcpTool` calls its
//! `FakeMcpClient`, which records calls and answers with scripted results.
//!
//! Skipped:
//! - "it detects mcp client tool primitives": PHP's `McpTool::supports()` checks an arbitrary
//!   value's class at runtime. `McpTool::new` only accepts an `McpClientTool`, so the compiler
//!   makes that check.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use laravel_ai_rs::Tool;
use laravel_ai_rs::object_schema::ObjectSchema;
use laravel_ai_rs::tools::McpTool;
use laravel_ai_rs::tools::mcp::{McpClientTool, McpToolResult};
use laravel_ai_rs::{Error, ToolRequest};
use serde_json::{Map, Value, json};

/// `FakeMcpClient`.
#[derive(Default)]
struct FakeMcpClient {
    results: Mutex<HashMap<String, McpToolResult>>,
    tool_calls: Mutex<Vec<Value>>,
    connects: Mutex<usize>,
    disconnects: Mutex<usize>,
}

impl FakeMcpClient {
    fn call_tool(&self, name: &str, arguments: Map<String, Value>) -> McpToolResult {
        self.tool_calls.lock().unwrap().push(json!({"name": name, "arguments": arguments}));
        self.results.lock().unwrap()[name].clone()
    }
}

/// `FakeMcpTool`.
struct FakeMcpTool {
    client: Arc<FakeMcpClient>,
    name: String,
    title: Option<String>,
    description: Option<String>,
    input_schema: Value,
}

#[async_trait::async_trait]
impl McpClientTool for FakeMcpTool {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn title(&self) -> Option<String> {
        self.title.clone()
    }

    fn description(&self) -> Option<String> {
        self.description.clone()
    }

    fn input_schema(&self) -> Value {
        self.input_schema.clone()
    }

    async fn call(&self, arguments: Map<String, Value>) -> Result<McpToolResult, Error> {
        Ok(self.client.call_tool(&self.name, arguments))
    }
}

/// `mcpTool()` with its defaults.
fn mcp_tool(client: &Arc<FakeMcpClient>) -> FakeMcpTool {
    FakeMcpTool {
        client: client.clone(),
        name: "tool".into(),
        title: None,
        description: Some("Tool description.".into()),
        input_schema: json!({"type": "object", "properties": []}),
    }
}

fn with_schema(input_schema: Value) -> McpTool {
    McpTool::new(FakeMcpTool { input_schema, ..mcp_tool(&Arc::default()) })
}

fn named(client: &Arc<FakeMcpClient>, name: &str) -> McpTool {
    McpTool::new(FakeMcpTool { name: name.into(), ..mcp_tool(client) })
}

fn schema(tool: &McpTool) -> Value {
    ObjectSchema::new(tool.schema()).to_schema()
}

fn request(arguments: Value) -> ToolRequest {
    let Value::Object(arguments) = arguments else { unreachable!() };
    ToolRequest::new(arguments)
}

/// Every key of `expected` matches in `actual`, recursively for objects (Pest's `toMatchArray`).
fn assert_matches(actual: &Value, expected: &Value) {
    match (actual, expected) {
        (Value::Object(actual_map), Value::Object(expected_map)) => {
            for (key, value) in expected_map {
                let Some(found) = actual_map.get(key) else { panic!("{key} is missing from {actual}") };
                assert_matches(found, value);
            }
        }
        _ => assert_eq!(actual, expected),
    }
}

#[test]
fn it_does_not_own_the_mcp_client_lifecycle() {
    let client = Arc::new(FakeMcpClient::default());

    let _tool = McpTool::new(mcp_tool(&client));

    assert_eq!(*client.connects.lock().unwrap(), 0);
    assert_eq!(*client.disconnects.lock().unwrap(), 0);
}

#[test]
fn it_translates_mcp_input_schemas_to_laravel_tool_schemas() {
    let tool = with_schema(json!({
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query.", "enum": ["name", "email"]},
            "limit": {"type": "integer", "description": "Maximum result count.", "minimum": 1, "maximum": 10},
            "filters": {
                "type": "object",
                "properties": {"active": {"type": "boolean", "description": "Only active records."}},
                "required": ["active"],
            },
            "tags": {"type": "array", "items": {"type": "string", "enum": ["vip", "trial"]}},
            "email": {"type": ["string", "null"], "format": "email"},
        },
        "required": ["query", "filters"],
    }));

    assert_matches(
        &schema(&tool),
        &json!({
            "required": ["query", "filters"],
            "properties": {
                "query": {"type": "string", "description": "Search query.", "enum": ["name", "email"]},
                "limit": {"type": "integer", "description": "Maximum result count.", "minimum": 1, "maximum": 10},
                "filters": {
                    "type": "object",
                    "required": ["active"],
                    "additionalProperties": false,
                    "properties": {"active": {"type": "boolean", "description": "Only active records."}},
                },
                "tags": {"type": "array", "items": {"type": "string", "enum": ["vip", "trial"]}},
                "email": {"type": ["string", "null"], "format": "email"},
            },
        }),
    );
}

#[test]
fn it_resolves_ref_against_defs_and_merges_sibling_keys() {
    let tool = with_schema(json!({
        "type": "object",
        "properties": {"address": {"$ref": "#/$defs/Address", "description": "Shipping address."}},
        "required": ["address"],
        "$defs": {"Address": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}},
    }));

    assert_matches(
        &schema(&tool)["properties"]["address"],
        &json!({"type": "object", "description": "Shipping address.", "required": ["city"], "properties": {"city": {"type": "string"}}}),
    );
}

#[test]
fn it_drops_an_unresolvable_ref_instead_of_failing_the_whole_tool() {
    let tool = with_schema(json!({
        "type": "object",
        "properties": {
            "address": {"$ref": "#/$defs/Missing", "description": "Shipping address."},
            "name": {"type": "string"},
        },
        "required": ["name"],
    }));

    let schema = schema(&tool);
    assert!(schema["properties"].get("address").is_some() && schema["properties"].get("name").is_some(), "{schema}");
    assert_matches(&schema["properties"]["address"], &json!({"type": "string", "description": "Shipping address."}));
    assert_matches(&schema["properties"]["name"], &json!({"type": "string"}));
}

#[test]
fn it_drops_the_parameter_schema_when_shared_ref_expansion_exceeds_the_node_budget() {
    let mut defs = Map::new();
    defs.insert("a13".into(), json!({"type": "string"}));
    for i in 0..13 {
        let next = format!("#/$defs/a{}", i + 1);
        defs.insert(format!("a{i}"), json!({"type": "object", "properties": {"left": {"$ref": next}, "right": {"$ref": next}}}));
    }

    let tool = with_schema(json!({"$ref": "#/$defs/a0", "$defs": defs}));

    assert!(tool.schema().is_empty());
}

#[test]
fn it_keeps_the_properties_of_a_nullable_object_root() {
    let tool = with_schema(json!({
        "anyOf": [
            {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
            {"type": "null"},
        ],
    }));

    let schema = schema(&tool);
    assert_matches(&schema["properties"]["query"], &json!({"type": "string"}));
}

#[test]
fn it_marks_fields_nullable_when_anyof_or_oneof_lists_null_after_the_typed_branch() {
    let tool = with_schema(json!({
        "type": "object",
        "properties": {
            "nickname": {"anyOf": [{"type": "string", "minLength": 1}, {"type": "null"}]},
            "count": {"oneOf": [{"type": "integer", "minimum": 0}, {"type": "null"}]},
        },
    }));

    let schema = schema(&tool);
    assert_matches(&schema["properties"]["nickname"], &json!({"type": ["string", "null"], "minLength": 1}));
    assert_matches(&schema["properties"]["count"], &json!({"type": ["integer", "null"], "minimum": 0}));
}

#[laravel::test]
async fn it_returns_text_content_from_successful_mcp_calls() {
    let client = Arc::new(FakeMcpClient::default());
    let tool = named(&client, "search");
    client.results.lock().unwrap().insert("search".into(), McpToolResult::new(vec![json!({"type": "text", "text": "Found results."})], false));

    assert_eq!(tool.handle(request(json!({"query": "laravel"}))).await.unwrap(), "Found results.");
    assert_eq!(*client.tool_calls.lock().unwrap(), [json!({"name": "search", "arguments": {"query": "laravel"}})]);
}

#[laravel::test]
async fn it_prefers_structured_content_from_successful_mcp_calls() {
    let client = Arc::new(FakeMcpClient::default());
    let tool = named(&client, "lookup");
    client.results.lock().unwrap().insert(
        "lookup".into(),
        McpToolResult::new(vec![json!({"type": "text", "text": "ignored"})], false).with_structured_content(json!({"id": 1, "name": "Taylor"})),
    );

    let result: Value = serde_json::from_str(&tool.handle(request(json!({"id": 1}))).await.unwrap()).unwrap();
    assert_matches(&result, &json!({"id": 1, "name": "Taylor"}));
}

#[laravel::test]
async fn it_does_not_escape_slashes_in_structured_content_json() {
    let client = Arc::new(FakeMcpClient::default());
    let tool = named(&client, "lookup");
    client.results.lock().unwrap().insert(
        "lookup".into(),
        McpToolResult::new(vec![json!({"type": "text", "text": "ignored"})], false).with_structured_content(json!({"url": "https://example.com/report"})),
    );

    assert_eq!(tool.handle(request(json!({"id": 1}))).await.unwrap(), r#"{"url":"https://example.com/report"}"#);
}

#[laravel::test]
async fn it_surfaces_application_level_mcp_errors_as_tool_output() {
    let client = Arc::new(FakeMcpClient::default());
    let tool = named(&client, "lookup");
    client.results.lock().unwrap().insert("lookup".into(), McpToolResult::new(vec![json!({"type": "text", "text": "Record not found."})], true));

    assert_eq!(tool.handle(request(json!({"id": 1}))).await.unwrap(), "MCP tool error: Record not found.");
}

#[test]
fn it_falls_back_to_title_then_name_when_description_is_null() {
    let client = Arc::new(FakeMcpClient::default());
    let with_title =
        McpTool::new(FakeMcpTool { name: "lookup".into(), title: Some("Lookup record".into()), description: None, ..mcp_tool(&client) });
    let without_title = McpTool::new(FakeMcpTool { name: "fallback_name".into(), description: None, ..mcp_tool(&client) });

    assert_eq!(with_title.description(), "Lookup record");
    assert_eq!(without_title.description(), "fallback_name");
}

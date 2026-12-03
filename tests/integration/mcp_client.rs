//! Ported from tests/Integration/McpClientTest.php.
//!
//! PHP connects `laravel/mcp`'s local client to `npx -y @modelcontextprotocol/server-everything`.
//! Rust has no MCP client package, so `StdioClient` is a minimal one: newline-delimited JSON-RPC
//! over the server's stdin and stdout, enough to initialize, list the tools and call them. Its
//! tools are offered to the agent through `McpTool`, as PHP's are. The test also skips when
//! `npx` is missing.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};

use crate::live::{self, AGENT_PROVIDERS};
use laravel::testing::prelude::*;
use laravel_ai_rs::tools::McpTool;
use laravel_ai_rs::tools::mcp::{McpClientTool, McpToolResult};
use laravel_ai_rs::{Error, Promptable, Tool, agent};
use serde_json::{Map, Value, json};

struct Connection {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: u64,
}

impl Connection {
    fn send(&mut self, message: &Value) -> Result<(), Error> {
        writeln!(self.stdin, "{message}").and_then(|()| self.stdin.flush()).map_err(|error| Error::Runtime(error.to_string()))
    }

    /// Send a request and read until its response, skipping notifications.
    fn request(&mut self, method: &str, params: Value) -> Result<Value, Error> {
        self.next_id += 1;
        let id = self.next_id;
        self.send(&json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}))?;
        loop {
            let mut line = String::new();
            if self.stdout.read_line(&mut line).map_err(|error| Error::Runtime(error.to_string()))? == 0 {
                return Err(Error::Runtime("The MCP server closed its output.".into()));
            }
            let Ok(message) = serde_json::from_str::<Value>(&line) else { continue };
            if message["id"] != json!(id) {
                continue;
            }
            if let Some(error) = message.get("error") {
                return Err(Error::Runtime(format!("MCP error: {error}")));
            }
            return Ok(message["result"].clone());
        }
    }
}

/// A local MCP server reached over stdio.
#[derive(Clone)]
struct StdioClient {
    connection: Arc<Mutex<Connection>>,
}

impl StdioClient {
    fn connect(command: &str, args: &[&str]) -> Result<Self, Error> {
        let mut child = Command::new(command)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|error| Error::Runtime(error.to_string()))?;
        let stdin = child.stdin.take().unwrap();
        let stdout = BufReader::new(child.stdout.take().unwrap());
        let mut connection = Connection { child, stdin, stdout, next_id: 0 };
        connection.request(
            "initialize",
            json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "laravel-ai-rs-tests", "version": "1.0.0"}}),
        )?;
        connection.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"}))?;
        Ok(Self { connection: Arc::new(Mutex::new(connection)) })
    }

    async fn request(&self, method: &'static str, params: Value) -> Result<Value, Error> {
        let connection = self.connection.clone();
        tokio::task::spawn_blocking(move || connection.lock().unwrap().request(method, params))
            .await
            .map_err(|error| Error::Runtime(error.to_string()))?
    }

    async fn tools(&self) -> Result<Vec<RemoteTool>, Error> {
        let listed = self.request("tools/list", json!({})).await?;
        Ok(listed["tools"].as_array().into_iter().flatten().map(|tool| RemoteTool { client: self.clone(), tool: tool.clone() }).collect())
    }

    fn disconnect(&self) {
        let _ = self.connection.lock().unwrap().child.kill();
    }
}

/// A tool the server listed.
struct RemoteTool {
    client: StdioClient,
    tool: Value,
}

#[async_trait::async_trait]
impl McpClientTool for RemoteTool {
    fn name(&self) -> String {
        self.tool["name"].as_str().unwrap_or_default().to_string()
    }

    fn title(&self) -> Option<String> {
        self.tool["title"].as_str().map(str::to_string)
    }

    fn description(&self) -> Option<String> {
        self.tool["description"].as_str().map(str::to_string)
    }

    fn input_schema(&self) -> Value {
        self.tool.get("inputSchema").cloned().unwrap_or_else(|| json!({}))
    }

    async fn call(&self, arguments: Map<String, Value>) -> Result<McpToolResult, Error> {
        let result = self.client.request("tools/call", json!({"name": self.name(), "arguments": arguments})).await?;
        let content = result["content"].as_array().cloned().unwrap_or_default();
        let mut converted = McpToolResult::new(content, result["isError"].as_bool().unwrap_or(false));
        if let Some(structured) = result.get("structuredContent").filter(|value| !value.is_null()) {
            converted = converted.with_structured_content(structured.clone());
        }
        Ok(converted)
    }
}

/// Disconnects the client however the test ends, like PHP's `finally`.
struct Disconnect(StdioClient);

impl Drop for Disconnect {
    fn drop(&mut self) {
        self.0.disconnect();
    }
}

fn has_npx() -> bool {
    Command::new("npx").arg("--version").stdout(Stdio::null()).stderr(Stdio::null()).status().is_ok_and(|status| status.success())
}

#[laravel::test(app = live::app)]
#[ignore = "live: set AI_LIVE=1"]
async fn every_weird_mcp_tool_from_the_everything_server_works_across_providers(_app: Application) {
    let cases = live::cases(AGENT_PROVIDERS);
    if !cases.is_empty() && !has_npx() {
        eprintln!("skipped: missing npx for the live MCP server test");
        return;
    }
    for case in cases {
        case.announce();
        let client = StdioClient::connect("npx", &["-y", "@modelcontextprotocol/server-everything"]).unwrap();
        let _disconnect = Disconnect(client.clone());

        let tools: Vec<Arc<dyn Tool>> =
            client.tools().await.unwrap().into_iter().map(|tool| Arc::new(McpTool::new(tool)) as Arc<dyn Tool>).collect();

        assert!(!tools.is_empty());
        for tool in &tools {
            let _ = tool.schema();
        }

        let response = agent()
            .with_instructions(
                "You echo text for the user. Always call the echo tool with the exact text provided, then reply with the tool output verbatim.",
            )
            .with_tools(tools)
            .prompt("Echo the text 'hello-mcp-123' using the echo tool.")
            .provider(case.provider)
            .model(case.model())
            .await
            .unwrap();

        assert!(response.tool_calls.iter().any(|call| call.name == "mcp_tools_echo"));
        assert!(response.text.contains("hello-mcp-123"), "{}", response.text);
    }
}

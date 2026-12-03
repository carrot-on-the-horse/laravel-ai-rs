//! Ported from tests/Unit/Gateway/Concerns/ResolvesToolNameTest.php.
//!
//! PHP's `ToolNameResolver::resolve()` is `Tool::name()`, whose default is the type's short
//! name, and `InvokesTools::findTool()` is `provider_tools::find_tool()`. A Rust tool has no
//! inaccessible `name()`: PHP's `ProtectedNameTool` is a tool that keeps the default.

mod common;

use std::sync::Arc;

use common::tools::{FixedNumberGenerator, NamedTool};
use laravel_ai_rs::provider_tools::find_tool;
use laravel_ai_rs::{Tool, ToolError, ToolRequest};

struct ProtectedNameTool;

#[async_trait::async_trait]
impl Tool for ProtectedNameTool {
    fn description(&self) -> String {
        "A tool with an inaccessible name method.".into()
    }

    async fn handle(&self, _request: ToolRequest) -> Result<String, ToolError> {
        Ok("ok".into())
    }
}

#[test]
fn resolvetoolname_falls_back_to_class_basename_when_tool_has_no_name_method() {
    assert_eq!(FixedNumberGenerator::default().name(), "FixedNumberGenerator");
}

#[test]
fn resolvetoolname_prefers_the_declared_name_method_when_present() {
    assert_eq!(NamedTool::new("aliased_tool").name(), "aliased_tool");
}

#[test]
fn resolvetoolname_falls_back_when_name_is_not_callable() {
    assert_eq!(ProtectedNameTool.name(), "ProtectedNameTool");
}

#[test]
fn findtool_matches_a_tool_by_its_declared_name_when_multiple_share_a_class() {
    let tools: Vec<Arc<dyn Tool>> =
        vec![Arc::new(NamedTool::new("aliased_tool")), Arc::new(NamedTool::new("other_aliased_tool")), Arc::new(FixedNumberGenerator::default())];

    assert!(Arc::ptr_eq(find_tool("other_aliased_tool", &tools).unwrap(), &tools[1]));
    assert!(Arc::ptr_eq(find_tool("FixedNumberGenerator", &tools).unwrap(), &tools[2]));
    assert!(find_tool("unknown", &tools).is_none());
}

#[test]
fn findtool_returns_null_when_no_tool_matches() {
    let tools: Vec<Arc<dyn Tool>> = vec![Arc::new(FixedNumberGenerator::default())];

    assert!(find_tool("missing", &tools).is_none());
}

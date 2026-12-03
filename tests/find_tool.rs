//! Ported from tests/Unit/Gateway/FindToolTest.php.
//!
//! PHP's `InvokesTools::findTool()` is `provider_tools::find_tool()`.

mod common;

use std::sync::Arc;

use common::tools::{DeferredTool, NonStrictTool};
use laravel_ai_rs::Tool;
use laravel_ai_rs::provider_tools::{ToolSearch, find_tool};

#[test]
fn finds_a_top_level_tool_by_name() {
    let tools: Vec<Arc<dyn Tool>> = vec![Arc::new(NonStrictTool)];

    assert!(Arc::ptr_eq(find_tool("NonStrictTool", &tools).unwrap(), &tools[0]));
}

#[test]
fn finds_a_tool_nested_inside_a_toolsearch_tool() {
    let nested: Arc<dyn Tool> = Arc::new(DeferredTool);
    let tools: Vec<Arc<dyn Tool>> = vec![Arc::new(NonStrictTool), Arc::new(ToolSearch::new([nested.clone()]))];

    assert!(Arc::ptr_eq(find_tool("DeferredTool", &tools).unwrap(), &nested));
}

#[test]
fn returns_null_when_the_tool_is_not_present_anywhere() {
    let tools: Vec<Arc<dyn Tool>> = vec![Arc::new(NonStrictTool), Arc::new(ToolSearch::new([Arc::new(DeferredTool) as Arc<dyn Tool>]))];

    assert!(find_tool("Missing", &tools).is_none());
}

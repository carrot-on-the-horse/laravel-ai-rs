//! Tool approvals (PHP's `Laravel\Ai\Approvals`). Placeholder until the approvals phase.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PendingApproval {
    pub id: String,
    pub tool: String,
    pub arguments: Map<String, Value>,
    pub reason: Option<String>,
}

impl PendingApproval {
    pub fn new(id: impl Into<String>, tool: impl Into<String>, arguments: Map<String, Value>, reason: Option<&str>) -> Self {
        Self { id: id.into(), tool: tool.into(), arguments, reason: reason.map(str::to_string) }
    }

    /// PHP's `toArray()`.
    pub fn to_value(&self) -> Value {
        serde_json::json!({"id": self.id, "tool": self.tool, "arguments": self.arguments, "reason": self.reason})
    }
}

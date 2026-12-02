use serde_json::Value;

use crate::Error;

/// How the model may pick tools (PHP's `Laravel\Ai\ToolChoice`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolChoice {
    pub mode: String,
    pub tool_name: Option<String>,
}

impl ToolChoice {
    pub const AUTO: &'static str = "auto";
    pub const NONE: &'static str = "none";
    pub const REQUIRED: &'static str = "required";
    pub const TOOL: &'static str = "tool";

    pub fn new(mode: &str, tool_name: Option<&str>) -> Result<Self, Error> {
        if ![Self::AUTO, Self::NONE, Self::REQUIRED, Self::TOOL].contains(&mode) {
            return Err(Error::invalid(format!("Unrecognized tool choice mode \"{mode}\".")));
        }
        if mode == Self::TOOL && tool_name.is_none_or(str::is_empty) {
            return Err(Error::invalid("Tool choice mode \"tool\" requires a tool name."));
        }
        if mode != Self::TOOL && tool_name.is_some() {
            return Err(Error::invalid("Tool choice \"toolName\" is only valid for mode \"tool\"."));
        }
        Ok(Self { mode: mode.to_string(), tool_name: tool_name.map(str::to_string) })
    }

    pub fn auto() -> Self {
        Self { mode: Self::AUTO.into(), tool_name: None }
    }

    pub fn none() -> Self {
        Self { mode: Self::NONE.into(), tool_name: None }
    }

    pub fn required() -> Self {
        Self { mode: Self::REQUIRED.into(), tool_name: None }
    }

    pub fn tool(name: impl Into<String>) -> Self {
        Self { mode: Self::TOOL.into(), tool_name: Some(name.into()) }
    }

    /// PHP's `ToolChoice::from()`: a mode string, or `{"tool"|"toolName"|"name": "..."}`.
    pub fn from_value(value: &Value) -> Result<Self, Error> {
        match value {
            Value::String(mode) => Self::new(mode, None),
            Value::Object(map) => ["toolName", "tool", "name"]
                .iter()
                .find_map(|key| map.get(*key).and_then(Value::as_str))
                .map(Self::tool)
                .ok_or_else(|| Error::invalid("Unrecognized tool choice value.")),
            _ => Err(Error::invalid("Unrecognized tool choice value.")),
        }
    }

    /// Whether the choice forces a tool call, so it is released after the first step.
    pub fn is_forced(&self) -> bool {
        self.mode == Self::REQUIRED || self.mode == Self::TOOL
    }
}

impl std::str::FromStr for ToolChoice {
    type Err = Error;

    fn from_str(mode: &str) -> Result<Self, Error> {
        Self::new(mode, None)
    }
}

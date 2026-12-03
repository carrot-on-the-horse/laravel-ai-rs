//! Tool approvals (PHP's `Laravel\Ai\Approvals`).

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

/// PHP's `Approval`: a tool call needs a person's approval before it runs.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Approval {
    pub reason: Option<String>,
}

impl Approval {
    pub fn required(reason: Option<&str>) -> Self {
        Self { reason: reason.map(str::to_string) }
    }
}

/// What a person decided about one pending tool call (PHP's `Decision`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", content = "value", rename_all = "snake_case")]
pub enum Decision {
    Approve,
    /// Rejected, with the result the model sees instead (none for the default message).
    Reject(Option<String>),
    /// Approved with different arguments.
    Edit(Map<String, Value>),
}

impl Decision {
    pub fn approve() -> Self {
        Decision::Approve
    }

    /// A blank result counts as none.
    pub fn reject(result: Option<&str>) -> Self {
        Decision::Reject(result.filter(|r| !r.trim().is_empty()).map(str::to_string))
    }

    pub fn edit(arguments: Map<String, Value>) -> Self {
        Decision::Edit(arguments)
    }

    /// Approve every pending call.
    pub fn approve_all() -> Decisions {
        Decisions::new([("*", Decision::approve())]).expect("a wildcard approval is valid")
    }

    /// Reject every pending call.
    pub fn reject_all(result: Option<&str>) -> Decisions {
        Decisions::new([("*", Decision::reject(result))]).expect("a wildcard rejection is valid")
    }

    pub fn is_approved(&self) -> bool {
        matches!(self, Decision::Approve)
    }

    pub fn is_rejected(&self) -> bool {
        matches!(self, Decision::Reject(_))
    }

    pub fn is_edited(&self) -> bool {
        matches!(self, Decision::Edit(_))
    }

    /// A rejection's result.
    pub fn result(&self) -> Option<&str> {
        match self {
            Decision::Reject(result) => result.as_deref(),
            _ => None,
        }
    }

    /// An edit's arguments.
    pub fn arguments(&self) -> Option<&Map<String, Value>> {
        match self {
            Decision::Edit(arguments) => Some(arguments),
            _ => None,
        }
    }
}

impl From<bool> for Decision {
    fn from(approved: bool) -> Self {
        if approved { Decision::approve() } else { Decision::reject(None) }
    }
}

/// Decisions keyed by tool call id, with `*` for every call not named (PHP's `Decisions`).
/// The default is no decisions at all, the empty array PHP's loop accepts: a resume that
/// decides nothing rejects every pending call.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Decisions {
    decisions: indexmap::IndexMap<String, Decision>,
}

/// Stored as `[id, decision]` pairs, in order, so a queued resume keeps them.
impl Serialize for Decisions {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.decisions.iter())
    }
}

impl<'de> Deserialize<'de> for Decisions {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let pairs = Vec::<(String, Decision)>::deserialize(deserializer)?;
        Decisions::new(pairs).map_err(serde::de::Error::custom)
    }
}

impl Decisions {
    /// PHP's `Decisions::from()`: fails when empty, or when the wildcard edits.
    pub fn new<K: Into<String>, D: Into<Decision>>(decisions: impl IntoIterator<Item = (K, D)>) -> Result<Self, crate::Error> {
        let decisions: indexmap::IndexMap<String, Decision> = decisions.into_iter().map(|(id, d)| (id.into(), d.into())).collect();
        if decisions.is_empty() {
            return Err(crate::Error::invalid("Tool approval decisions may not be empty."));
        }
        if decisions.get("*").is_some_and(Decision::is_edited) {
            return Err(crate::Error::invalid("The wildcard decision may not use the edit action."));
        }
        Ok(Self { decisions })
    }

    pub fn all(&self) -> &indexmap::IndexMap<String, Decision> {
        &self.decisions
    }

    pub fn get(&self, tool_call_id: &str) -> Option<&Decision> {
        self.decisions.get(tool_call_id)
    }

    /// The decided ids, including `*`.
    pub fn ids(&self) -> Vec<String> {
        self.decisions.keys().cloned().collect()
    }

    /// Approve every call these decisions don't name.
    pub fn approve_remaining(mut self) -> Self {
        self.decisions.insert("*".into(), Decision::approve());
        self
    }

    /// Reject every call these decisions don't name.
    pub fn reject_remaining(mut self, result: Option<&str>) -> Self {
        self.decisions.insert("*".into(), Decision::reject(result));
        self
    }
}

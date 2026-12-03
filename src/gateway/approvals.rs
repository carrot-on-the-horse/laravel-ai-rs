//! PHP's `HandlesToolApprovals` and the approval half of `TextGenerationLoop`: resuming a run
//! that paused because tool calls wait for a person's decision.

use std::collections::HashMap;
use std::sync::Arc;

use crate::middleware::futures_boxed::BoxFuture;
use serde_json::Value;

use crate::Error;
use crate::approvals::{Approval, Decision, Decisions, PendingApproval};
use crate::events::RunContext;
use crate::messages::{Message, ToolResultMessage};
use crate::provider_tools::find_tool;
use crate::responses::data::{ToolCall, ToolResult};
use crate::tool::{Tool, ToolRequest};

/// Called with the results of the decided calls before the run continues, so they are stored
/// even when a later step fails (a retry must not run an approved tool twice).
pub type ApprovalRecorder = Arc<dyn Fn(Vec<ToolResult>) -> BoxFuture<Result<(), Error>> + Send + Sync>;

/// A pending call with the tool it names, when the agent has one.
pub type PendingCall = (ToolCall, Option<Arc<dyn Tool>>);

/// How to resume a paused run.
pub struct Resume {
    pub decisions: Decisions,
    pub recorder: Option<ApprovalRecorder>,
    /// The caller's own [`validate_approval`] result, reused instead of validating again.
    pub validated: Option<Vec<PendingCall>>,
}

impl Resume {
    pub fn new(decisions: Decisions) -> Self {
        Self { decisions, recorder: None, validated: None }
    }
}

pub(crate) struct Resumption {
    pub messages: Vec<Message>,
    pub new_messages: Vec<Message>,
    pub results: Vec<ToolResult>,
    pub should_continue: bool,
}

fn resolved_ids(messages: &[Message]) -> Vec<String> {
    messages
        .iter()
        .filter_map(|m| match m {
            Message::ToolResult(r) => Some(r.tool_results.iter().map(|t| t.id.clone())),
            _ => None,
        })
        .flatten()
        .collect()
}

/// PHP's `pendingToolCalls()`: the latest assistant turn's calls that have no result yet, and
/// the ids of every call that has one.
pub(crate) fn pending_tool_calls(messages: &[Message]) -> (Vec<ToolCall>, Vec<String>) {
    let resolved = resolved_ids(messages);
    let latest = messages.iter().rev().find_map(|m| match m {
        Message::Assistant(a) => Some(a),
        _ => None,
    });
    let pending = latest.map_or_else(Vec::new, |a| a.tool_calls.iter().filter(|c| !resolved.contains(&c.id)).cloned().collect());
    (pending, resolved)
}

fn approval_for_call(tool: Option<&Arc<dyn Tool>>, call: &ToolCall) -> Option<Approval> {
    let tool = tool?;
    crate::tool::approval_for(tool.as_ref(), &ToolRequest::new(call.arguments.clone()).with_ids(Some(call.id.clone()), None))
}

fn tools_for(calls: &[ToolCall], tools: &[Arc<dyn Tool>]) -> Vec<(ToolCall, Option<Arc<dyn Tool>>)> {
    calls.iter().map(|call| (call.clone(), find_tool(&call.name, tools).cloned())).collect()
}

/// PHP's `pausedForApproval()`: whether the history ends in a pause a real run could have left.
pub(crate) fn paused_for_approval(messages: &[Message], tools: &[Arc<dyn Tool>]) -> bool {
    let (pending, _) = pending_tool_calls(messages);
    let pending = tools_for(&pending, tools);
    pending.iter().all(|(_, tool)| tool.is_some()) && pending.iter().any(|(call, tool)| approval_for_call(tool.as_ref(), call).is_some())
}

/// PHP's `validateApproval()`: the pending calls with their tools, or a mismatch error.
pub fn validate_approval(
    decisions: &Decisions,
    messages: &[Message],
    tools: &[Arc<dyn Tool>],
) -> Result<Vec<PendingCall>, Error> {
    let (pending, resolved) = pending_tool_calls(messages);
    let pending_ids: Vec<&str> = pending.iter().map(|c| c.id.as_str()).collect();
    let decision_ids: Vec<&String> = decisions.all().keys().filter(|id| id.as_str() != "*").collect();
    let pending = tools_for(&pending, tools);
    let gated: Vec<(&ToolCall, Approval)> =
        pending.iter().filter_map(|(call, tool)| approval_for_call(tool.as_ref(), call).map(|approval| (call, approval))).collect();
    let unknown: Vec<&String> = decision_ids.iter().copied().filter(|id| !pending_ids.contains(&id.as_str())).collect();
    let missing = !decisions.all().contains_key("*") && gated.iter().any(|(call, _)| !decision_ids.contains(&&call.id));
    if !unknown.is_empty() || missing {
        let message = if unknown.iter().any(|id| resolved.contains(id)) {
            "Approval decisions include already-resolved tool call ids."
        } else {
            "Approval decisions do not match the pending tool calls."
        };
        let pending = gated
            .into_iter()
            .map(|(call, approval)| PendingApproval { id: call.id.clone(), tool: call.name.clone(), arguments: call.arguments.clone(), reason: approval.reason })
            .collect();
        return Err(Error::ApprovalMismatch { message: message.into(), pending });
    }
    if pending.is_empty() {
        return Err(Error::ApprovalMismatch { message: "There are no tool calls pending approval.".into(), pending: Vec::new() });
    }
    Ok(pending)
}

/// PHP's `resumeFromApproval()`: apply the decisions to the paused turn.
pub(crate) async fn resume_from_approval(
    decisions: Decisions,
    messages: Vec<Message>,
    tools: &[Arc<dyn Tool>],
    validated: Option<Vec<PendingCall>>,
    context: Option<&RunContext>,
) -> Result<Resumption, Error> {
    let messages = settle_abandoned_tool_calls(messages, true);
    let pending = match validated {
        Some(validated) => validated,
        None => validate_approval(&decisions, &messages, tools)?,
    };
    let mut results = Vec::new();
    let mut has_bare_rejection = false;
    for (call, tool) in pending {
        let not_pending = tool.as_ref().is_some_and(|tool| !tool.approvable());
        let decision = if not_pending {
            Decision::reject(Some("This tool call was not executed because it was not pending approval."))
        } else {
            decisions
                .get(&call.id)
                .or_else(|| decisions.get("*"))
                .cloned()
                .unwrap_or_else(|| Decision::reject(Some("The user rejected this tool call.")))
        };
        if let Decision::Reject(result) = &decision {
            has_bare_rejection |= result.is_none();
            results.push(ToolResult {
                id: call.id.clone(),
                name: call.name.clone(),
                arguments: call.arguments.clone(),
                result: Value::String(result.clone().unwrap_or_else(|| "The user rejected this tool call.".into())),
                result_id: call.result_id.clone(),
                denied: true,
                failed: false,
            });
            continue;
        }
        let arguments = decision.arguments().cloned().unwrap_or_else(|| call.arguments.clone());
        let Some(tool) = tool else {
            return Err(Error::NoSuchTool(call.name.clone()));
        };
        results.push(super::text_loop::run_approved_tool(&call, &tool, &arguments, context).await?);
    }
    let should_continue = !has_bare_rejection;
    let (messages, new_messages) = if results.is_empty() { (messages, Vec::new()) } else { append_approval_results(messages, results.clone()) };
    Ok(Resumption { messages, new_messages, results, should_continue })
}

/// PHP's `appendApprovalResults()`: answer the paused calls, merged into a trailing result
/// message and in the order the model made them.
fn append_approval_results(mut messages: Vec<Message>, results: Vec<ToolResult>) -> (Vec<Message>, Vec<Message>) {
    let mut results = results;
    if let Some(Message::ToolResult(_)) = messages.last()
        && let Some(Message::ToolResult(last)) = messages.pop()
    {
        let mut merged = last.tool_results;
        merged.extend(results);
        results = merged;
    }
    let positions: HashMap<String, usize> = messages
        .iter()
        .rev()
        .find_map(|m| match m {
            Message::Assistant(a) => Some(a.tool_calls.iter().enumerate().map(|(i, c)| (c.id.clone(), i)).collect()),
            _ => None,
        })
        .unwrap_or_default();
    results.sort_by_key(|r| positions.get(&r.id).copied().unwrap_or(usize::MAX));
    let answer = Message::ToolResult(ToolResultMessage { tool_results: results });
    messages.push(answer.clone());
    (messages, vec![answer])
}

/// Tool calls left without results (an approval abandoned mid-conversation) get denied
/// placeholders, except in the latest assistant turn when `except_latest_assistant_turn`.
pub(crate) fn settle_abandoned_tool_calls(messages: Vec<Message>, except_latest_assistant_turn: bool) -> Vec<Message> {
    let resolved = resolved_ids(&messages);
    let bound = if except_latest_assistant_turn {
        messages.iter().rposition(|m| matches!(m, Message::Assistant(_))).unwrap_or(messages.len())
    } else {
        messages.len()
    };
    let mut output = Vec::with_capacity(messages.len());
    let mut iter = messages.into_iter().enumerate().peekable();
    while let Some((index, message)) = iter.next() {
        let dangling: Vec<ToolCall> = match &message {
            Message::Assistant(a) if index < bound => a.tool_calls.iter().filter(|c| !resolved.contains(&c.id)).cloned().collect(),
            _ => Vec::new(),
        };
        output.push(message);
        if dangling.is_empty() {
            continue;
        }
        let placeholders = dangling.iter().map(|c| ToolResult {
            id: c.id.clone(),
            name: c.name.clone(),
            arguments: c.arguments.clone(),
            result: Value::String("This tool call was not executed because it was not approved before the conversation continued.".into()),
            result_id: c.result_id.clone(),
            denied: true,
            failed: false,
        });
        let mut tool_results = match iter.peek() {
            Some((_, Message::ToolResult(_))) => match iter.next() {
                Some((_, Message::ToolResult(next))) => next.tool_results,
                _ => unreachable!(),
            },
            _ => Vec::new(),
        };
        tool_results.extend(placeholders);
        output.push(Message::ToolResult(ToolResultMessage { tool_results }));
    }
    output
}

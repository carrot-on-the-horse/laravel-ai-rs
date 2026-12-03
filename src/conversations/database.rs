//! PHP's `DatabaseConversationStore`.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use laravel::db::{self, Value as DbValue, col, values};
use laravel::time::Timestamp;
use serde_json::{Map, Value, json};

use super::stored_message::{MessageStatus, StoredMessage, decoded_list, decoded_object};
use super::{ConversationStore, ParticipantKey};
use crate::Error;
use crate::approvals::PendingApproval;
use crate::files::File;
use crate::messages::{AssistantMessage, Message, ToolResultMessage, UserMessage};
use crate::prompt::AgentPrompt;
use crate::responses::AgentResponse;
use crate::responses::data::{TextUsage, ToolCall, ToolResult};

/// Stores conversations in the `agent_conversations` and `agent_conversation_messages` tables
/// (or the tables `ai.conversations` names) on a database connection.
#[derive(Debug, Clone, Default)]
pub struct DatabaseConversationStore {
    connection: Option<String>,
}

#[derive(Debug, Clone, db::FromRow)]
struct MessageRow {
    id: String,
    role: String,
    content: String,
    attachments: String,
    steps: String,
    usage: String,
    meta: String,
    status: String,
    created_at: Option<Timestamp>,
}

const MESSAGE_COLUMNS: [&str; 9] = ["id", "role", "content", "attachments", "steps", "usage", "meta", "status", "created_at"];

/// A step as stored: `content`, `tool_calls`, `reasoning`, `replay_blocks`, `provider_tool_calls`.
type StoredStep = Map<String, Value>;

impl DatabaseConversationStore {
    /// A store on `connection`, or the default connection when `None`.
    pub fn new(connection: Option<String>) -> Self {
        Self { connection }
    }

    fn table(&self, name: &str) -> db::Builder {
        let query = db::table(name.to_string());
        match &self.connection {
            Some(connection) => query.connection(connection.clone()),
            None => query,
        }
    }

    fn conversations_table(&self) -> String {
        crate::manager::AiManager::current().config().conversations.conversations_table.clone()
    }

    fn messages_table(&self) -> String {
        crate::manager::AiManager::current().config().conversations.messages_table.clone()
    }

    fn messages(&self) -> db::Builder {
        self.table(&self.messages_table())
    }

    fn assistant_rows(&self, conversation_id: &str) -> db::Builder {
        self.messages()
            .select(MESSAGE_COLUMNS)
            .filter(col("conversation_id").eq(conversation_id.to_string()) & col("role").eq("assistant"))
            .order_by(col("id").desc())
    }

    /// PHP's `conversationBelongsTo()` (`VerifiesConversationOwnership`).
    pub async fn conversation_belongs_to(
        &self,
        conversation_id: &str,
        participant_type: Option<&str>,
        participant_id: Option<&ParticipantKey>,
    ) -> Result<bool, Error> {
        let query = self.table(&self.conversations_table()).filter(col("id").eq(conversation_id.to_string()));
        let query = match participant_type {
            Some(kind) => query.filter(col("participant_type").eq(kind.to_string())),
            None => query.filter(col("participant_type").is_null()),
        };
        let query = match participant_id {
            Some(key) => query.filter(col("participant_id").eq(key_value(key))),
            None => query.filter(col("participant_id").is_null()),
        };
        Ok(query.exists().await?)
    }

    /// PHP's `paginateConversationMessages()` (`PaginatesConversations`): the conversation's
    /// messages, newest first, `per_page` at a time. Pass the previous page's `next_cursor`.
    pub async fn paginate_conversation_messages(
        &self,
        conversation_id: &str,
        per_page: usize,
        cursor: Option<&str>,
    ) -> Result<ConversationPage, Error> {
        let mut query = self
            .messages()
            .select(MESSAGE_COLUMNS)
            .filter(col("conversation_id").eq(conversation_id.to_string()))
            .order_by(col("id").desc())
            .limit(per_page as u64 + 1);
        if let Some(cursor) = cursor {
            query = query.filter(col("id").lt(cursor.to_string()));
        }
        let mut rows: Vec<MessageRow> = query.get().await?;
        let next_cursor = if rows.len() > per_page {
            rows.truncate(per_page);
            rows.last().map(|row| row.id.clone())
        } else {
            None
        };
        Ok(ConversationPage { items: rows.into_iter().map(stored_message).collect(), next_cursor })
    }

    /// PHP's `pendingApprovalsFor()` (`ResolvesPendingApprovals`): the tool calls the
    /// conversation's newest turn is waiting on.
    pub async fn pending_approvals_for(&self, conversation_id: &str) -> Result<Vec<PendingApproval>, Error> {
        let newest: Option<MessageRow> = self
            .messages()
            .select(MESSAGE_COLUMNS)
            .filter(col("conversation_id").eq(conversation_id.to_string()))
            .order_by(col("id").desc())
            .first()
            .await?;
        Ok(match newest {
            Some(row) if row.role == "assistant" && status(&row) == MessageStatus::Paused => pending_approvals_in(&row),
            _ => Vec::new(),
        })
    }

    async fn touch_conversation(&self, conversation_id: &str, now: Timestamp) -> Result<(), Error> {
        self.table(&self.conversations_table())
            .filter(col("id").eq(conversation_id.to_string()))
            .update(values! { updated_at: now })
            .await?;
        Ok(())
    }

    async fn paused_row_for(&self, conversation_id: &str, decided: &[String]) -> Result<Option<MessageRow>, Error> {
        let paused: Vec<MessageRow> =
            self.assistant_rows(conversation_id).filter(col("status").eq(MessageStatus::Paused.as_str())).get().await?;
        if let Some(named) = paused.into_iter().find(|row| gated_call_ids(row).iter().any(|id| decided.contains(id))) {
            return Ok(Some(named));
        }
        let newest: Option<MessageRow> = self.assistant_rows(conversation_id).first().await?;
        Ok(newest.filter(|row| status(row) == MessageStatus::Paused))
    }

    async fn resume_paused_row(
        &self,
        conversation_id: &str,
        paused: MessageRow,
        prompt: &AgentPrompt,
        response: &AgentResponse,
        error: Option<&Error>,
    ) -> Result<String, Error> {
        let mut steps = decoded_steps(&paused);
        let paused_meta = decoded_object(&paused.meta);
        if paused_meta.get("provider").and_then(Value::as_str) != response.meta.provider.as_deref() {
            steps = without_replay_blocks(steps);
        }
        if !response.steps.is_empty() {
            steps.extend(steps_for(prompt, response));
        }
        if response.pending_approvals.is_empty() {
            steps = without_replay_blocks(steps);
        }
        let mut content = content_for(response, &steps);
        if content.trim().is_empty() {
            content = paused.content.clone();
        }
        let usage = TextUsage::from_value(&Value::Object(decoded_object(&paused.usage))).add(&response.usage);
        let mut meta = meta_for(response, error);
        let mut citations: Vec<Value> = paused_meta.get("citations").and_then(Value::as_array).cloned().unwrap_or_default();
        citations.extend(response.meta.citations.iter().map(|c| serde_json::to_value(c).unwrap_or_default()));
        meta.insert("citations".into(), Value::Array(citations));
        let now = laravel::now().timestamp();
        self.messages()
            .filter(col("id").eq(paused.id.clone()))
            .update(values! {
                content: content,
                steps: Value::Array(steps.into_iter().map(Value::Object).collect()).to_string(),
                usage: usage.to_value().to_string(),
                meta: Value::Object(meta).to_string(),
                status: status_for(response, error).as_str(),
                updated_at: now,
            })
            .await?;
        if response.pending_approvals.is_empty() {
            self.forget_replay_blocks(conversation_id).await?;
        }
        self.touch_conversation(conversation_id, now).await?;
        Ok(paused.id)
    }

    /// PHP's `storeApprovalResults()`, run in its transaction.
    async fn record_approval_results(&self, conversation_id: &str, tool_results: &[ToolResult]) -> Result<(), Error> {
        let result_ids: Vec<String> = tool_results.iter().map(|result| result.id.clone()).collect();
        let paused: Vec<MessageRow> =
            self.assistant_rows(conversation_id).filter(col("status").eq(MessageStatus::Paused.as_str())).lock_for_update().get().await?;
        let Some(row) = paused.iter().find(|row| paused_call_ids(row).iter().any(|id| result_ids.contains(id))) else {
            return Err(Error::ApprovalMismatch {
                message: "The approval results do not match a paused conversation turn.".into(),
                pending: paused.first().map(pending_approvals_in).unwrap_or_default(),
            });
        };
        let resolved: HashMap<&str, &ToolResult> = tool_results.iter().map(|result| (result.id.as_str(), result)).collect();
        let steps: Vec<Value> = decoded_steps(row)
            .into_iter()
            .map(|mut step| {
                let calls: Vec<Value> = step_list(&step, "tool_calls")
                    .into_iter()
                    .map(|call| {
                        let Value::Object(mut call) = call else { return call };
                        let id = call.get("id").and_then(Value::as_str).unwrap_or_default().to_string();
                        if let Some(result) = resolved.get(id.as_str())
                            && !call.contains_key("result")
                        {
                            // Arguments come along because an edited approval runs the tool with different ones...
                            let result = serde_json::to_value(result).unwrap_or_default();
                            for key in ["arguments", "result", "denied", "failed"] {
                                if let Some(value) = result.get(key) {
                                    call.insert(key.into(), value.clone());
                                }
                            }
                        }
                        Value::Object(call)
                    })
                    .collect();
                step.insert("tool_calls".into(), Value::Array(calls));
                Value::Object(step)
            })
            .collect();
        let now = laravel::now().timestamp();
        self.messages()
            .filter(col("id").eq(row.id.clone()))
            .update(values! { steps: Value::Array(steps).to_string(), updated_at: now })
            .await?;
        Ok(())
    }

    async fn forget_replay_blocks(&self, conversation_id: &str) -> Result<(), Error> {
        let rows: Vec<MessageRow> = self
            .messages()
            .select(MESSAGE_COLUMNS)
            .filter(col("conversation_id").eq(conversation_id.to_string()) & col("status").eq(MessageStatus::Paused.as_str()))
            .get()
            .await?;
        for row in rows {
            let steps = decoded_steps(&row);
            if steps.iter().all(|step| step_list(step, "replay_blocks").is_empty()) {
                continue;
            }
            let steps = Value::Array(without_replay_blocks(steps).into_iter().map(Value::Object).collect()).to_string();
            self.messages().filter(col("id").eq(row.id.clone())).update(values! { steps: steps }).await?;
        }
        Ok(())
    }
}

/// One page of [`DatabaseConversationStore::paginate_conversation_messages`].
#[derive(Debug, Clone, PartialEq)]
pub struct ConversationPage {
    pub items: Vec<StoredMessage>,
    /// The cursor of the next page, when there is one.
    pub next_cursor: Option<String>,
}

#[async_trait::async_trait]
impl ConversationStore for DatabaseConversationStore {
    async fn latest_conversation_id(&self, participant_type: &str, participant_id: &ParticipantKey, agent: &str) -> Result<Option<String>, Error> {
        Ok(self
            .messages()
            .filter(
                col("participant_type").eq(participant_type.to_string())
                    & col("participant_id").eq(key_value(participant_id))
                    & col("agent").eq(agent.to_string()),
            )
            .order_by(col("id").desc())
            .value::<String>("conversation_id")
            .await?)
    }

    async fn store_conversation(
        &self,
        participant_type: Option<&str>,
        participant_id: Option<&ParticipantKey>,
        title: &str,
        id: Option<String>,
    ) -> Result<String, Error> {
        let id = id.unwrap_or_else(crate::support::ordered_uuid);
        let now = laravel::now().timestamp();
        self.table(&self.conversations_table())
            .insert(values! {
                id: id.clone(),
                participant_type: participant_type.map(str::to_string),
                participant_id: optional_key_value(participant_id),
                title: title.to_string(),
                created_at: now,
                updated_at: now,
            })
            .await?;
        Ok(id)
    }

    async fn store_user_message(
        &self,
        conversation_id: &str,
        participant_type: Option<&str>,
        participant_id: Option<&ParticipantKey>,
        agent: &str,
        message: &UserMessage,
    ) -> Result<String, Error> {
        let id = crate::support::ordered_uuid();
        let now = laravel::now().timestamp();
        let attachments = Value::Array(message.attachments.iter().map(File::to_value).collect()).to_string();
        self.messages()
            .insert(values! {
                id: id.clone(),
                conversation_id: conversation_id.to_string(),
                participant_type: participant_type.map(str::to_string),
                participant_id: optional_key_value(participant_id),
                agent: agent.to_string(),
                role: "user",
                content: message.content.clone(),
                attachments: attachments,
                steps: "[]",
                usage: "[]",
                meta: "[]",
                status: MessageStatus::Completed.as_str(),
                created_at: now,
                updated_at: now,
            })
            .await?;
        self.touch_conversation(conversation_id, now).await?;
        Ok(id)
    }

    async fn store_assistant_message(
        &self,
        conversation_id: &str,
        participant_type: Option<&str>,
        participant_id: Option<&ParticipantKey>,
        prompt: &AgentPrompt,
        response: &AgentResponse,
        error: Option<&Error>,
    ) -> Result<Option<String>, Error> {
        let decided = decided_ids(prompt);
        if let Some(decided) = &decided
            && let Some(paused) = self.paused_row_for(conversation_id, decided).await?
        {
            return self.resume_paused_row(conversation_id, paused, prompt, response, error).await.map(Some);
        }

        let steps = steps_for(prompt, response);
        if decided.is_some() && response.text.trim().is_empty() && steps.iter().all(|step| step_list(step, "tool_calls").is_empty()) {
            return Ok(None);
        }

        let id = crate::support::ordered_uuid();
        let now = laravel::now().timestamp();
        let content = content_for(response, &steps);
        self.messages()
            .insert(values! {
                id: id.clone(),
                conversation_id: conversation_id.to_string(),
                participant_type: participant_type.map(str::to_string),
                participant_id: optional_key_value(participant_id),
                agent: prompt.agent.stored_name(),
                role: "assistant",
                content: content,
                attachments: "[]",
                steps: Value::Array(steps.into_iter().map(Value::Object).collect()).to_string(),
                usage: response.usage.to_value().to_string(),
                meta: Value::Object(meta_for(response, error)).to_string(),
                status: status_for(response, error).as_str(),
                created_at: now,
                updated_at: now,
            })
            .await?;
        if response.pending_approvals.is_empty() {
            self.forget_replay_blocks(conversation_id).await?;
        }
        self.touch_conversation(conversation_id, now).await?;
        Ok(Some(id))
    }

    async fn latest_conversation_messages(&self, conversation_id: &str, limit: usize) -> Result<Vec<Message>, Error> {
        let mut rows: Vec<MessageRow> = self
            .messages()
            .select(MESSAGE_COLUMNS)
            .filter(col("conversation_id").eq(conversation_id.to_string()))
            .order_by(col("id").desc())
            .limit(limit as u64)
            .get()
            .await?;
        rows.reverse();
        let mut messages = Vec::new();
        for row in rows {
            if row.role == "user" {
                messages.push(user_message_from(&row)?);
            } else {
                messages.extend(assistant_turn_from(&row));
            }
        }
        Ok(messages)
    }

    async fn store_approval_results(&self, conversation_id: &str, tool_results: &[ToolResult]) -> Result<(), Error> {
        if tool_results.is_empty() {
            return Ok(());
        }
        let connection = match &self.connection {
            Some(name) => db::connection(name)?,
            None => db::default_connection()?,
        };
        // The paused row is read and rewritten in one transaction, so two resolutions can't interleave...
        connection.transaction(async |_| Ok(self.record_approval_results(conversation_id, tool_results).await)).await?
    }
}

/// The tool call ids a resume decides, when the prompt resumes approvals.
fn decided_ids(prompt: &AgentPrompt) -> Option<Vec<String>> {
    prompt.approval_decisions.as_ref().map(|decisions| decisions.ids())
}

fn key_value(key: &ParticipantKey) -> DbValue<'static> {
    match key.normalized() {
        ParticipantKey::Int(value) => DbValue::BigInteger(Some(value)),
        ParticipantKey::String(value) => DbValue::Text(Some(Cow::Owned(value))),
    }
}

fn optional_key_value(key: Option<&ParticipantKey>) -> DbValue<'static> {
    key.map(key_value).unwrap_or(DbValue::BigInteger(None))
}

fn status(row: &MessageRow) -> MessageStatus {
    MessageStatus::parse(&row.status).unwrap_or_default()
}

fn status_for(response: &AgentResponse, error: Option<&Error>) -> MessageStatus {
    if error.is_some() {
        MessageStatus::Failed
    } else if !response.pending_approvals.is_empty() {
        MessageStatus::Paused
    } else {
        MessageStatus::Completed
    }
}

fn meta_for(response: &AgentResponse, error: Option<&Error>) -> Map<String, Value> {
    let Value::Object(mut meta) = json!({
        "provider": response.meta.provider,
        "model": response.meta.model,
        "citations": response.meta.citations,
    }) else {
        unreachable!()
    };
    if let Some(error) = error {
        meta.insert("error".into(), Value::String(error.to_string()));
    }
    meta
}

fn step_list(step: &StoredStep, key: &str) -> Vec<Value> {
    step.get(key).and_then(Value::as_array).cloned().unwrap_or_default()
}

fn step_text(step: &StoredStep, key: &str) -> String {
    match step.get(key) {
        Some(Value::String(text)) => text.clone(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

fn stored_step(content: &str, tool_calls: Vec<Value>, reasoning: &str, replay_blocks: Vec<Value>, provider_tool_calls: Vec<Value>) -> StoredStep {
    let Value::Object(step) = json!({
        "content": content,
        "tool_calls": tool_calls,
        "reasoning": reasoning,
        "replay_blocks": replay_blocks,
        "provider_tool_calls": provider_tool_calls,
    }) else {
        unreachable!()
    };
    step
}

fn steps_for(prompt: &AgentPrompt, response: &AgentResponse) -> Vec<StoredStep> {
    let reasons: HashMap<String, Option<String>> =
        response.pending_approvals.iter().map(|approval| (approval.id.clone(), approval.reason.clone())).collect();
    if !response.steps.is_empty() {
        let paused = !response.pending_approvals.is_empty();
        return response
            .steps
            .iter()
            .map(|step| {
                stored_step(
                    &step.text,
                    tool_calls_for(&step.tool_calls, &step.tool_results, &reasons),
                    &step.reasoning,
                    if paused { step.replay_blocks.clone() } else { Vec::new() },
                    step.provider_tool_calls.iter().map(|call| serde_json::to_value(call).unwrap_or_default()).collect(),
                )
            })
            .collect();
    }
    // A resume that ran no step only carries the approval results already written to the paused row...
    let results: &[ToolResult] = if prompt.approval_decisions.is_some() { &[] } else { &response.tool_results };
    vec![stored_step(&response.text, tool_calls_for(&response.tool_calls, results, &reasons), &response.reasoning, Vec::new(), Vec::new())]
}

fn tool_calls_for(tool_calls: &[ToolCall], tool_results: &[ToolResult], reasons: &HashMap<String, Option<String>>) -> Vec<Value> {
    let results: HashMap<&str, &ToolResult> = tool_results.iter().map(|result| (result.id.as_str(), result)).collect();
    tool_calls
        .iter()
        .map(|call| {
            let Value::Object(mut stored) = serde_json::to_value(call).unwrap_or_default() else { unreachable!() };
            for key in ["reasoning_id", "reasoning_summary", "reasoning_encrypted_content"] {
                stored.remove(key);
            }
            if call.thought_signature.is_none() {
                stored.remove("thought_signature");
            }
            if let Some(reason) = reasons.get(&call.id) {
                stored.insert("approval_reason".into(), reason.clone().map(Value::String).unwrap_or(Value::Null));
            }
            if let Some(result) = results.get(call.id.as_str()) {
                let result = serde_json::to_value(result).unwrap_or_default();
                for key in ["result", "denied", "failed"] {
                    if let Some(value) = result.get(key) {
                        stored.insert(key.into(), value.clone());
                    }
                }
            }
            Value::Object(stored)
        })
        .collect()
}

/// PHP's `TextDelta::join()`: the non-blank texts, a paragraph apart.
fn join_texts(texts: impl IntoIterator<Item = String>) -> String {
    texts.into_iter().filter(|text| !text.trim().is_empty()).collect::<Vec<_>>().join("\n\n")
}

fn content_for(response: &AgentResponse, steps: &[StoredStep]) -> String {
    if response.structured.is_some() {
        return response.text.clone();
    }
    // A step that called tools ends a paragraph; continuation steps join without a break...
    let mut chunks: Vec<String> = Vec::new();
    let mut previous_had_calls = true;
    for step in steps {
        let content = step_text(step, "content");
        if previous_had_calls {
            chunks.push(content);
        } else if let Some(last) = chunks.last_mut() {
            last.push_str(&content);
        }
        previous_had_calls = !step_list(step, "tool_calls").is_empty();
    }
    join_texts(chunks)
}

fn without_replay_blocks(steps: Vec<StoredStep>) -> Vec<StoredStep> {
    steps
        .into_iter()
        .map(|mut step| {
            step.insert("replay_blocks".into(), Value::Array(Vec::new()));
            step
        })
        .collect()
}

fn decoded_steps(row: &MessageRow) -> Vec<StoredStep> {
    decoded_list(&row.steps)
        .into_iter()
        .filter_map(|step| step.as_object().cloned())
        .map(|step| {
            let list = |key: &str| match step.get(key) {
                Some(Value::Array(list)) => list.clone(),
                Some(Value::Object(map)) => map.values().cloned().collect(),
                _ => Vec::new(),
            };
            let text = |key: &str| step_text(&step, key);
            stored_step(&text("content"), list("tool_calls"), &text("reasoning"), list("replay_blocks"), list("provider_tool_calls"))
        })
        .collect()
}

fn tool_calls_of(row: &MessageRow) -> Vec<Map<String, Value>> {
    decoded_steps(row)
        .iter()
        .flat_map(|step| step_list(step, "tool_calls"))
        .filter_map(|call| call.as_object().cloned())
        .collect()
}

fn call_id(call: &Map<String, Value>) -> Option<String> {
    call.get("id").and_then(Value::as_str).map(str::to_string)
}

/// PHP's `PendingApproval::isAnswered()`.
fn is_answered(call: &Map<String, Value>) -> bool {
    call.contains_key("result")
}

/// PHP's `PendingApproval::isPending()`.
fn is_pending(call: &Map<String, Value>) -> bool {
    call.contains_key("approval_reason") && !is_answered(call)
}

fn pending_approvals_in(row: &MessageRow) -> Vec<PendingApproval> {
    tool_calls_of(row)
        .into_iter()
        .filter(is_pending)
        .map(|call| PendingApproval {
            id: call_id(&call).unwrap_or_default(),
            tool: call.get("name").and_then(Value::as_str).unwrap_or_default().to_string(),
            arguments: call.get("arguments").and_then(Value::as_object).cloned().unwrap_or_default(),
            reason: call.get("approval_reason").and_then(Value::as_str).map(str::to_string),
        })
        .collect()
}

fn paused_call_ids(row: &MessageRow) -> Vec<String> {
    pending_approvals_in(row).into_iter().map(|approval| approval.id).collect()
}

fn gated_call_ids(row: &MessageRow) -> Vec<String> {
    tool_calls_of(row).iter().filter(|call| call.contains_key("approval_reason")).filter_map(call_id).collect()
}

fn user_message_from(row: &MessageRow) -> Result<Message, Error> {
    let decoded: Value = serde_json::from_str(&row.attachments)
        .map_err(|_| Error::invalid("Stored conversation attachments must be a JSON array."))?;
    let Value::Array(entries) = decoded else {
        return Err(Error::invalid("Stored conversation attachments must be a JSON array."));
    };
    let mut attachments = Vec::new();
    for entry in &entries {
        if !entry.is_object() {
            return Err(Error::invalid("Stored conversation attachment entries must be objects."));
        }
        if let Some(file) = File::from_value(entry)? {
            attachments.push(file);
        }
    }
    Ok(Message::User(UserMessage { content: row.content.clone(), attachments }))
}

fn assistant_turn_from(row: &MessageRow) -> Vec<Message> {
    let pending: HashSet<String> = paused_call_ids(row).into_iter().collect();
    let provider = decoded_object(&row.meta).get("provider").and_then(Value::as_str).map(str::to_string);
    let failed = status(row) == MessageStatus::Failed;
    let mut messages = Vec::new();
    for step in decoded_steps(row) {
        let content = step_text(&step, "content");
        let calls: Vec<Map<String, Value>> = step_list(&step, "tool_calls").into_iter().filter_map(|c| c.as_object().cloned()).collect();
        let replayed: Vec<&Map<String, Value>> = calls
            .iter()
            .filter(|call| failed || is_answered(call) || call_id(call).is_some_and(|id| pending.contains(&id)))
            .collect();
        let tool_calls: Vec<ToolCall> = replayed.iter().filter_map(|call| tool_call_from(call)).collect();
        // A failed turn died with calls it never answered, so the model is told it may have run them...
        let tool_results: Vec<ToolResult> = replayed
            .iter()
            .filter(|call| is_answered(call) || failed)
            .filter_map(|call| if is_answered(call) { tool_result_from(call) } else { Some(interrupted_result_for(call)) })
            .collect();
        // Raw blocks still name a dropped call, so a step missing one rebuilds generically...
        let replay_blocks = if replayed.len() == calls.len() { step_list(&step, "replay_blocks") } else { Vec::new() };
        let is_blank = content.is_empty() && tool_calls.is_empty() && replay_blocks.is_empty();
        if !is_blank {
            messages.push(Message::Assistant(AssistantMessage {
                content,
                tool_calls,
                replay_blocks,
                replay_blocks_provider: provider.clone(),
            }));
        }
        if !tool_results.is_empty() {
            messages.push(Message::ToolResult(ToolResultMessage { tool_results }));
        }
    }
    messages
}

/// PHP's `ToolCall::fromArray()`. PHP stores empty arguments as `[]`, so a list reads as none.
fn tool_call_from(call: &Map<String, Value>) -> Option<ToolCall> {
    let string = |key: &str| call.get(key).and_then(Value::as_str).map(str::to_string);
    Some(ToolCall {
        id: call_id(call)?,
        name: string("name").unwrap_or_default(),
        arguments: call.get("arguments").and_then(Value::as_object).cloned().unwrap_or_default(),
        result_id: string("result_id"),
        reasoning_id: string("reasoning_id"),
        reasoning_summary: call.get("reasoning_summary").filter(|summary| !summary.is_null()).cloned(),
        reasoning_encrypted_content: string("reasoning_encrypted_content"),
        thought_signature: string("thought_signature"),
    })
}

/// PHP's `ToolResult::fromArray()`.
fn tool_result_from(call: &Map<String, Value>) -> Option<ToolResult> {
    Some(ToolResult {
        id: call_id(call)?,
        name: call.get("name").and_then(Value::as_str).unwrap_or_default().to_string(),
        arguments: call.get("arguments").and_then(Value::as_object).cloned().unwrap_or_default(),
        result: call.get("result").cloned().unwrap_or(Value::Null),
        result_id: call.get("result_id").and_then(Value::as_str).map(str::to_string),
        denied: call.get("denied").and_then(Value::as_bool).unwrap_or(false),
        failed: call.get("failed").and_then(Value::as_bool).unwrap_or(false),
    })
}

fn interrupted_result_for(call: &Map<String, Value>) -> ToolResult {
    ToolResult {
        id: call_id(call).unwrap_or_default(),
        name: call.get("name").and_then(Value::as_str).unwrap_or_default().to_string(),
        arguments: call.get("arguments").and_then(Value::as_object).cloned().unwrap_or_default(),
        result: Value::String("This tool call was interrupted before a result was recorded, so it may or may not have run.".into()),
        result_id: call.get("result_id").and_then(Value::as_str).map(str::to_string),
        denied: false,
        failed: false,
    }
}

fn stored_message(row: MessageRow) -> StoredMessage {
    StoredMessage {
        status: status(&row),
        usage: decoded_object(&row.usage),
        meta: decoded_object(&row.meta),
        steps: decoded_list(&row.steps),
        attachments: decoded_list(&row.attachments),
        id: row.id,
        role: row.role,
        content: row.content,
        created_at: row.created_at,
    }
}

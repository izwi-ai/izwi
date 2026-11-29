//! Persistent chat thread storage backed by SQLite.
//!
//! A thread belongs to the tenant that created it, and its messages carry
//! the thread's scope. Every read and write names the [`RecordScope`] it may
//! touch; a thread outside it reads as missing.

use anyhow::{anyhow, Context};
use izwi_hooks::TenantScope;
use sea_orm::sea_query::Expr;
use sea_orm::{
    ColumnTrait, ConnectionTrait, DatabaseConnection, EntityTrait, QueryFilter, QueryOrder,
    QueryResult, Set, TransactionTrait,
};
use serde::{Deserialize, Serialize};
use serde_json::Value as JsonValue;
use std::collections::HashMap;
use std::sync::{Arc, Weak};
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::{Mutex as AsyncMutex, OwnedMutexGuard};

use crate::db::{raw, write_transaction_options, StoreDatabase};
use crate::entity::{chat_messages, chat_threads};
use crate::error::StoreError;
use crate::ids::new_uuid;
use crate::tenancy::RecordScope;
use crate::text_preview::plain_text_preview;

pub(crate) const DEFAULT_THREAD_TITLE: &str = "New chat";

#[derive(Debug, Clone, Serialize)]
pub struct ChatThreadSummary {
    pub id: String,
    pub title: String,
    pub model_id: Option<String>,
    pub system_prompt: Option<String>,
    pub created_at: u64,
    pub updated_at: u64,
    /// Plain-text, length-capped preview of the latest message.
    pub last_message_preview: Option<String>,
    pub message_count: usize,
    /// Whether any message in the thread carries an image.
    pub has_images: bool,
}

/// Position after the last thread of a page, in list order
/// (updated_at, created_at, id, all descending).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatThreadListCursor {
    pub updated_at: u64,
    pub created_at: u64,
    pub id: String,
}

#[derive(Debug, Clone, Default)]
pub struct ChatThreadListQuery {
    /// Case-insensitive match on the title or any message text.
    pub search: Option<String>,
    /// Page size; `None` lists every matching thread.
    pub limit: Option<usize>,
    pub after: Option<ChatThreadListCursor>,
}

#[derive(Debug, Clone)]
pub struct ChatThreadPage {
    pub threads: Vec<ChatThreadSummary>,
    pub next_cursor: Option<ChatThreadListCursor>,
    /// Threads matching the search, ignoring paging.
    pub total_count: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChatThreadMessage {
    pub id: String,
    pub thread_id: String,
    pub role: String,
    pub content: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content_parts: Option<Vec<JsonValue>>,
    pub created_at: u64,
    pub tokens_generated: Option<usize>,
    pub generation_time_ms: Option<f64>,
    /// Model that wrote an assistant message (None for user messages and
    /// messages saved before this was recorded).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// Why an assistant reply ended: stop, length, cancelled or error.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<String>,
    /// How long the reply reasoned before its answer began, measured from
    /// the start of the turn (None when it did not reason, or was not timed).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_ms: Option<u64>,
}

/// Where a turn's messages go in its thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnPlacement {
    /// After the thread's latest message.
    Append,
    /// In place of the user message (same id and time) and everything after
    /// it: a retried reply or an edited prompt.
    ReplaceFromUser,
}

/// A finished, stopped or retried turn to commit in one transaction.
#[derive(Debug, Clone)]
pub struct ChatTurn {
    pub user_message: ChatThreadMessage,
    pub assistant_content: String,
    pub model_id: String,
    pub tokens_generated: Option<usize>,
    pub generation_time_ms: Option<f64>,
    pub reasoning_ms: Option<u64>,
    pub finish_reason: Option<String>,
    /// `Some("")` clears the thread's system prompt; `None` keeps it.
    pub system_prompt_update: Option<String>,
    pub placement: TurnPlacement,
    /// The threads the turn may write to: the one it commits to must still
    /// be in it.
    pub scope: RecordScope,
}

/// A stopped reply may be empty: the user's prompt is still kept.
pub const CANCELLED_FINISH_REASON: &str = "cancelled";

#[derive(Clone)]
pub struct ChatStore {
    db: StoreDatabase,
    turn_locks: Arc<AsyncMutex<HashMap<String, Weak<AsyncMutex<()>>>>>,
}

impl ChatStore {
    pub fn initialize() -> anyhow::Result<Self> {
        Ok(Self {
            db: StoreDatabase::from_default_path()?,
            turn_locks: Arc::new(AsyncMutex::new(HashMap::new())),
        })
    }

    pub fn initialize_with_database(db: StoreDatabase) -> Self {
        Self {
            db,
            turn_locks: Arc::new(AsyncMutex::new(HashMap::new())),
        }
    }

    /// Serialize the complete read-generate-persist lifecycle for one thread.
    ///
    /// Locks are weakly retained so idle thread ids do not accumulate forever.
    /// The owned guard can move into a streaming response task and remains valid
    /// even when the `ChatStore` handle used to acquire it is dropped.
    pub async fn lock_turn(&self, thread_id: &str) -> OwnedMutexGuard<()> {
        let turn_lock = {
            let mut locks = self.turn_locks.lock().await;
            locks.retain(|_, lock| lock.strong_count() > 0);

            if let Some(lock) = locks.get(thread_id).and_then(Weak::upgrade) {
                lock
            } else {
                let lock = Arc::new(AsyncMutex::new(()));
                locks.insert(thread_id.to_string(), Arc::downgrade(&lock));
                lock
            }
        };

        turn_lock.lock_owned().await
    }

    /// Build the user half of a turn without writing it to storage. The exact
    /// id is returned to streaming clients immediately and is committed only
    /// if generation completes successfully.
    pub async fn prepare_user_message(
        &self,
        thread_id: String,
        content: String,
        content_parts: Option<Vec<JsonValue>>,
        scope: &RecordScope,
    ) -> anyhow::Result<ChatThreadMessage> {
        let db = self.db.connection().await?;
        let thread = find_thread(db, &thread_id, scope).await?;
        let previous_timestamp = latest_thread_message_timestamp(db, &thread_id)
            .await?
            .unwrap_or(thread.updated_at)
            .max(thread.updated_at);
        let created_at = now_unix_millis_i64().max(previous_timestamp.saturating_add(1));

        Ok(ChatThreadMessage {
            id: new_uuid(),
            thread_id,
            role: "user".to_string(),
            content,
            content_parts,
            created_at: i64_to_u64(created_at),
            tokens_generated: None,
            generation_time_ms: None,
            model_id: None,
            finish_reason: None,
            reasoning_ms: None,
        })
    }

    /// Every tenant's threads, unpaged; the API goes through
    /// `list_threads_page`.
    #[cfg(test)]
    pub async fn list_threads(&self) -> anyhow::Result<Vec<ChatThreadSummary>> {
        Ok(self
            .list_threads_page(ChatThreadListQuery::default(), &RecordScope::All)
            .await?
            .threads)
    }

    /// One page of `scope`'s Chat threads matching `query`, with the total
    /// of `scope`'s that match.
    pub async fn list_threads_page(
        &self,
        query: ChatThreadListQuery,
        scope: &RecordScope,
    ) -> anyhow::Result<ChatThreadPage> {
        let db = self.db.connection().await?;
        let pattern = query
            .search
            .as_deref()
            .map(str::trim)
            .filter(|search| !search.is_empty())
            .map(raw::like_contains_pattern);
        let after = query.after.as_ref();
        // SQLite treats a negative LIMIT as "no limit"; fetch one extra row to
        // learn whether another page exists.
        let fetch_limit = query
            .limit
            .map(|limit| i64::try_from(limit.clamp(1, 500)).unwrap_or(500) + 1)
            .unwrap_or(-1);
        let mut values = vec![
            pattern.clone().into(),
            after.map(|cursor| u64_to_i64(cursor.updated_at)).into(),
            after.map(|cursor| u64_to_i64(cursor.created_at)).into(),
            after.map(|cursor| cursor.id.clone()).into(),
            fetch_limit.into(),
        ];
        let mut count_values = vec![pattern.into()];
        // The scope binds after every other value, so their numbers stand.
        let page_in_scope = scope.and_condition("t.tenant_scope", &mut values);
        let count_in_scope = scope.and_condition("t.tenant_scope", &mut count_values);
        let rows = db
            .query_all_raw(raw::statement(
                db,
                format!("{THREAD_SUMMARY_PAGE_SQL}{page_in_scope}{THREAD_SUMMARY_PAGE_ORDER_SQL}"),
                values,
            )?)
            .await
            .context("Failed to list chat threads")?;
        let mut threads = rows
            .iter()
            .map(map_thread_summary)
            .collect::<anyhow::Result<Vec<_>>>()?;

        let next_cursor = match query.limit {
            Some(limit) if threads.len() > limit => {
                threads.truncate(limit);
                threads.last().map(|thread| ChatThreadListCursor {
                    updated_at: thread.updated_at,
                    created_at: thread.created_at,
                    id: thread.id.clone(),
                })
            }
            _ => None,
        };

        let total_row = db
            .query_one_raw(raw::statement(
                db,
                format!("{THREAD_COUNT_SQL}{count_in_scope}"),
                count_values,
            )?)
            .await
            .context("Failed to count chat threads")?;
        let total_count = total_row
            .map(|row| row.try_get_by_index::<i64>(0))
            .transpose()?
            .map(i64_to_usize)
            .unwrap_or(0);

        Ok(ChatThreadPage {
            threads,
            next_cursor,
            total_count,
        })
    }

    /// The thread `thread_id`, if it is in `scope`.
    pub async fn get_thread(
        &self,
        thread_id: String,
        scope: &RecordScope,
    ) -> anyhow::Result<Option<ChatThreadSummary>> {
        let db = self.db.connection().await?;
        fetch_thread_summary(db, &thread_id, scope).await
    }

    /// A thread of the anonymous scope without a system prompt, for tests.
    #[cfg(test)]
    pub async fn create_thread(
        &self,
        title: Option<String>,
        model_id: Option<String>,
    ) -> anyhow::Result<ChatThreadSummary> {
        self.create_thread_with_system_prompt(title, model_id, None, &TenantScope::anonymous())
            .await
    }

    pub async fn create_thread_with_system_prompt(
        &self,
        title: Option<String>,
        model_id: Option<String>,
        system_prompt: Option<String>,
        owner: &TenantScope,
    ) -> anyhow::Result<ChatThreadSummary> {
        self.insert_thread(title, model_id, system_prompt, None, owner)
            .await
    }

    /// The thread holding a voice session's agent memory, in the session's
    /// scope. It is not listed in Chat, and goes when the voice session is
    /// deleted.
    pub async fn create_voice_thread(
        &self,
        voice_session_id: String,
        model_id: Option<String>,
        owner: &TenantScope,
    ) -> anyhow::Result<ChatThreadSummary> {
        self.insert_thread(
            Some("Voice Session".to_string()),
            model_id,
            None,
            Some(voice_session_id),
            owner,
        )
        .await
    }

    /// Delete the threads of a voice session that are in `scope`; returns
    /// how many went.
    pub async fn delete_voice_threads(
        &self,
        voice_session_id: String,
        scope: &RecordScope,
    ) -> anyhow::Result<u64> {
        let db = self.db.connection().await?;
        let delete = chat_threads::Entity::delete_many()
            .filter(chat_threads::Column::VoiceSessionId.eq(voice_session_id));
        let result = in_scope(delete, scope)
            .exec(db)
            .await
            .context("Failed to delete voice session threads")?;
        Ok(result.rows_affected)
    }

    async fn insert_thread(
        &self,
        title: Option<String>,
        model_id: Option<String>,
        system_prompt: Option<String>,
        voice_session_id: Option<String>,
        owner: &TenantScope,
    ) -> anyhow::Result<ChatThreadSummary> {
        let db = self.db.connection().await?;
        let now = now_unix_millis_i64();
        let thread_id = new_uuid();
        let resolved_title = sanitize_thread_title(title.as_deref());
        let system_prompt = sanitize_system_prompt(system_prompt.as_deref());

        chat_threads::Entity::insert(chat_threads::ActiveModel {
            id: Set(thread_id.clone()),
            title: Set(resolved_title.clone()),
            model_id: Set(model_id.clone()),
            system_prompt: Set(system_prompt.clone()),
            created_at: Set(now),
            updated_at: Set(now),
            voice_session_id: Set(voice_session_id),
            tenant_scope: Set(owner.as_str().to_string()),
        })
        .exec(db)
        .await
        .context("Failed to create chat thread")?;

        Ok(ChatThreadSummary {
            id: thread_id,
            title: resolved_title,
            model_id,
            system_prompt,
            created_at: now as u64,
            updated_at: now as u64,
            last_message_preview: None,
            message_count: 0,
            has_images: false,
        })
    }

    /// Delete the thread `thread_id` (and its messages) if it is in `scope`.
    pub async fn delete_thread(
        &self,
        thread_id: String,
        scope: &RecordScope,
    ) -> anyhow::Result<bool> {
        let db = self.db.connection().await?;
        let delete =
            chat_threads::Entity::delete_many().filter(chat_threads::Column::Id.eq(thread_id));
        let result = in_scope(delete, scope)
            .exec(db)
            .await
            .context("Failed to delete chat thread")?;
        Ok(result.rows_affected > 0)
    }

    /// The messages of the thread `thread_id`, oldest first; none when the
    /// thread is not in `scope`.
    pub async fn list_messages(
        &self,
        thread_id: String,
        scope: &RecordScope,
    ) -> anyhow::Result<Vec<ChatThreadMessage>> {
        let db = self.db.connection().await?;
        let mut values = vec![thread_id.into()];
        let in_scope = scope.and_condition("tenant_scope", &mut values);
        let rows = db
            .query_all_raw(raw::statement(
                db,
                format!("{CHAT_MESSAGES_LIST_SQL}{in_scope}{CHAT_MESSAGES_LIST_ORDER_SQL}"),
                values,
            )?)
            .await
            .context("Failed to list chat messages")?;
        rows.iter().map(map_thread_message).collect()
    }

    /// Update thread-owned settings of a thread in `scope`. `Some("")`
    /// explicitly clears the system prompt, while `None` inherits the
    /// existing value.
    pub async fn update_thread_settings(
        &self,
        thread_id: String,
        title: Option<String>,
        system_prompt: Option<String>,
        scope: &RecordScope,
    ) -> anyhow::Result<Option<ChatThreadSummary>> {
        let db = self.db.connection().await?;
        let now = now_unix_millis_i64();
        let mut update = chat_threads::Entity::update_many()
            .col_expr(chat_threads::Column::UpdatedAt, Expr::value(now));
        if let Some(title) = title {
            update = update.col_expr(
                chat_threads::Column::Title,
                Expr::value(sanitize_thread_title(Some(title.as_str()))),
            );
        }
        if let Some(system_prompt) = system_prompt {
            update = update.col_expr(
                chat_threads::Column::SystemPrompt,
                Expr::value(sanitize_system_prompt(Some(system_prompt.as_str()))),
            );
        }

        let update = update.filter(chat_threads::Column::Id.eq(thread_id.clone()));
        let result = in_scope(update, scope)
            .exec(db)
            .await
            .context("Failed to update chat thread settings")?;

        if result.rows_affected == 0 {
            return Ok(None);
        }

        fetch_thread_summary(db, &thread_id, scope).await
    }

    /// Set a generated title on a thread still called "New chat"; a thread
    /// renamed meanwhile keeps its name. Returns the thread as it now is, or
    /// `None` when it is not in `scope`. The thread keeps its place in the
    /// list.
    pub async fn set_generated_title(
        &self,
        thread_id: String,
        title: String,
        scope: &RecordScope,
    ) -> anyhow::Result<Option<ChatThreadSummary>> {
        let db = self.db.connection().await?;
        let update = chat_threads::Entity::update_many()
            .col_expr(
                chat_threads::Column::Title,
                Expr::value(sanitize_thread_title(Some(title.as_str()))),
            )
            .filter(chat_threads::Column::Id.eq(thread_id.clone()))
            .filter(chat_threads::Column::Title.eq(DEFAULT_THREAD_TITLE));
        in_scope(update, scope)
            .exec(db)
            .await
            .context("Failed to set the chat thread title")?;
        fetch_thread_summary(db, &thread_id, scope).await
    }

    /// Append a message to a thread in `scope`; the message takes the
    /// thread's scope.
    #[allow(clippy::too_many_arguments)]
    pub async fn append_message(
        &self,
        thread_id: String,
        role: String,
        content: String,
        content_parts: Option<Vec<JsonValue>>,
        model_id: Option<String>,
        tokens_generated: Option<usize>,
        generation_time_ms: Option<f64>,
        scope: &RecordScope,
    ) -> anyhow::Result<ChatThreadMessage> {
        let db = self.db.connection().await?;
        let tx = db
            .begin_with_options(write_transaction_options())
            .await
            .context("Failed to start chat message transaction")?;

        let thread = find_thread(&tx, &thread_id, scope).await?;

        let previous_timestamp = latest_thread_message_timestamp(&tx, &thread_id)
            .await?
            .unwrap_or(thread.updated_at)
            .max(thread.updated_at);
        let created_at = now_unix_millis_i64().max(previous_timestamp.saturating_add(1));
        if created_at == i64::MAX {
            return Err(anyhow!("Chat message timestamp space is exhausted"));
        }
        let message_id = new_uuid();
        let tokens_i64 = opt_usize_to_i64(tokens_generated)?;
        let serialized_content_parts = content_parts
            .as_ref()
            .map(serde_json::to_string)
            .transpose()
            .context("Failed serializing chat message content_parts")?;

        let message_model_id = (role == "assistant").then(|| model_id.clone()).flatten();
        chat_messages::Entity::insert(chat_messages::ActiveModel {
            id: Set(message_id.clone()),
            thread_id: Set(thread_id.clone()),
            role: Set(role.clone()),
            content: Set(content.clone()),
            content_parts: Set(serialized_content_parts),
            created_at: Set(created_at),
            tokens_generated: Set(tokens_i64),
            generation_time_ms: Set(generation_time_ms),
            model_id: Set(message_model_id.clone()),
            finish_reason: Set(None),
            reasoning_ms: Set(None),
            tenant_scope: Set(thread.tenant_scope.clone()),
        })
        .exec(&tx)
        .await
        .context("Failed to append chat message")?;

        chat_threads::Entity::update_many()
            .col_expr(chat_threads::Column::UpdatedAt, Expr::value(created_at))
            .col_expr(chat_threads::Column::ModelId, Expr::value(model_id.clone()))
            .filter(chat_threads::Column::Id.eq(thread_id.clone()))
            .exec(&tx)
            .await
            .context("Failed to update chat thread metadata")?;

        tx.commit()
            .await
            .context("Failed to commit chat message transaction")?;

        Ok(ChatThreadMessage {
            id: message_id,
            thread_id,
            role,
            content,
            content_parts,
            created_at: i64_to_u64(created_at),
            tokens_generated,
            generation_time_ms,
            model_id: message_model_id,
            finish_reason: None,
            reasoning_ms: None,
        })
    }

    /// Delete one message. Returns false when the thread has no such message
    /// in `scope`.
    pub async fn delete_message(
        &self,
        thread_id: String,
        message_id: String,
        scope: &RecordScope,
    ) -> anyhow::Result<bool> {
        let db = self.db.connection().await?;
        let mut delete = chat_messages::Entity::delete_many()
            .filter(chat_messages::Column::ThreadId.eq(thread_id))
            .filter(chat_messages::Column::Id.eq(message_id));
        if let Some(tenant) = scope.tenant() {
            delete = delete.filter(chat_messages::Column::TenantScope.eq(tenant.as_str()));
        }
        let result = delete
            .exec(db)
            .await
            .context("Failed to delete chat message")?;
        Ok(result.rows_affected > 0)
    }

    /// Atomically append a complete user/assistant turn and an optional
    /// thread system-prompt change. `Some("")` clears the prompt; `None`
    /// preserves it.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub async fn append_turn_with_system_prompt(
        &self,
        user_message: ChatThreadMessage,
        assistant_content: String,
        model_id: String,
        tokens_generated: usize,
        generation_time_ms: f64,
        finish_reason: Option<String>,
        system_prompt_update: Option<String>,
    ) -> anyhow::Result<(ChatThreadMessage, ChatThreadMessage)> {
        self.commit_turn(ChatTurn {
            user_message,
            assistant_content,
            model_id,
            tokens_generated: Some(tokens_generated),
            generation_time_ms: Some(generation_time_ms),
            reasoning_ms: None,
            finish_reason,
            system_prompt_update,
            placement: TurnPlacement::Append,
            scope: RecordScope::All,
        })
        .await
    }

    /// Commit a user/assistant turn in one transaction. A failed generation
    /// never calls this, so no orphan user message can become part of a
    /// future prompt; a stopped one may, with an empty reply. The assistant
    /// timestamp is forced after the user timestamp so ordering is
    /// deterministic even within one millisecond.
    pub async fn commit_turn(
        &self,
        turn: ChatTurn,
    ) -> anyhow::Result<(ChatThreadMessage, ChatThreadMessage)> {
        let ChatTurn {
            mut user_message,
            assistant_content,
            model_id,
            tokens_generated,
            generation_time_ms,
            reasoning_ms,
            finish_reason,
            system_prompt_update,
            placement,
            scope,
        } = turn;
        if user_message.role != "user" {
            return Err(anyhow!("Chat turn must start with a user message"));
        }
        if user_message.thread_id.is_empty() {
            return Err(anyhow!("Chat turn requires a thread id"));
        }

        let stopped = finish_reason.as_deref() == Some(CANCELLED_FINISH_REASON);
        if assistant_content.trim().is_empty() && !stopped {
            return Err(anyhow!(
                "Cannot persist a chat turn with an empty assistant response"
            ));
        }

        let db = self.db.connection().await?;
        let tx = db
            .begin_with_options(write_transaction_options())
            .await
            .context("Failed to start chat turn transaction")?;

        // The turn's thread is still in its scope, or the turn is not
        // stored.
        let thread = find_thread(&tx, &user_message.thread_id, &scope).await?;
        let requested_user_timestamp = i64::try_from(user_message.created_at)
            .context("Pending chat user timestamp is out of range")?;
        if placement == TurnPlacement::ReplaceFromUser {
            chat_messages::Entity::delete_many()
                .filter(chat_messages::Column::ThreadId.eq(user_message.thread_id.clone()))
                .filter(chat_messages::Column::CreatedAt.gte(requested_user_timestamp))
                .exec(&tx)
                .await
                .context("Failed to remove the replaced chat messages")?;
        }
        let latest_kept = latest_thread_message_timestamp(&tx, &user_message.thread_id).await?;
        let previous_timestamp = match placement {
            // The thread was touched after the replaced turn; only the kept
            // messages bound the new timestamps.
            TurnPlacement::ReplaceFromUser => latest_kept.unwrap_or(0),
            TurnPlacement::Append => latest_kept
                .unwrap_or(thread.updated_at)
                .max(thread.updated_at),
        };
        let user_created_at = requested_user_timestamp.max(previous_timestamp.saturating_add(1));
        if user_created_at == i64::MAX {
            return Err(anyhow!("Chat message timestamp space is exhausted"));
        }
        user_message.created_at = i64_to_u64(user_created_at);
        let assistant_created_at = now_unix_millis_i64().max(user_created_at.saturating_add(1));
        let assistant_message = ChatThreadMessage {
            id: new_uuid(),
            thread_id: user_message.thread_id.clone(),
            role: "assistant".to_string(),
            content: assistant_content,
            content_parts: None,
            created_at: i64_to_u64(assistant_created_at),
            tokens_generated,
            generation_time_ms,
            model_id: Some(model_id.clone()),
            finish_reason,
            reasoning_ms,
        };

        insert_thread_message(&tx, &user_message, &thread.tenant_scope).await?;
        insert_thread_message(&tx, &assistant_message, &thread.tenant_scope).await?;

        let mut thread_update = chat_threads::Entity::update_many()
            .col_expr(
                chat_threads::Column::UpdatedAt,
                Expr::value(assistant_created_at.max(thread.updated_at)),
            )
            .col_expr(chat_threads::Column::ModelId, Expr::value(Some(model_id)));
        if let Some(system_prompt_update) = system_prompt_update {
            thread_update = thread_update.col_expr(
                chat_threads::Column::SystemPrompt,
                Expr::value(sanitize_system_prompt(Some(system_prompt_update.as_str()))),
            );
        }
        thread_update
            .filter(chat_threads::Column::Id.eq(user_message.thread_id.clone()))
            .exec(&tx)
            .await
            .context("Failed to update chat thread metadata")?;

        tx.commit()
            .await
            .context("Failed to commit chat turn transaction")?;

        Ok((user_message, assistant_message))
    }
}

/// The thread `thread_id` if it is in `scope`, else a not-found error.
async fn find_thread<C>(
    db: &C,
    thread_id: &str,
    scope: &RecordScope,
) -> anyhow::Result<chat_threads::Model>
where
    C: ConnectionTrait,
{
    in_scope(
        chat_threads::Entity::find_by_id(thread_id.to_string()),
        scope,
    )
    .one(db)
    .await
    .context("Failed to load chat thread")?
    .ok_or_else(|| StoreError::not_found("Thread not found").into())
}

/// `query` kept to the threads in `scope`.
fn in_scope<Q: QueryFilter>(query: Q, scope: &RecordScope) -> Q {
    match scope.tenant() {
        Some(tenant) => query.filter(chat_threads::Column::TenantScope.eq(tenant.as_str())),
        None => query,
    }
}

async fn latest_thread_message_timestamp<C>(db: &C, thread_id: &str) -> anyhow::Result<Option<i64>>
where
    C: ConnectionTrait,
{
    Ok(chat_messages::Entity::find()
        .filter(chat_messages::Column::ThreadId.eq(thread_id.to_string()))
        .order_by_desc(chat_messages::Column::CreatedAt)
        .order_by_desc(chat_messages::Column::Id)
        .one(db)
        .await
        .context("Failed to load latest chat message")?
        .map(|message| message.created_at))
}

/// Insert `message` under its thread's `tenant_scope`.
async fn insert_thread_message<C>(
    db: &C,
    message: &ChatThreadMessage,
    tenant_scope: &str,
) -> anyhow::Result<()>
where
    C: ConnectionTrait,
{
    let serialized_content_parts = message
        .content_parts
        .as_ref()
        .map(serde_json::to_string)
        .transpose()
        .context("Failed serializing chat message content_parts")?;

    chat_messages::Entity::insert(chat_messages::ActiveModel {
        id: Set(message.id.clone()),
        thread_id: Set(message.thread_id.clone()),
        role: Set(message.role.clone()),
        content: Set(message.content.clone()),
        content_parts: Set(serialized_content_parts),
        created_at: Set(i64::try_from(message.created_at).unwrap_or(i64::MAX)),
        tokens_generated: Set(opt_usize_to_i64(message.tokens_generated)?),
        generation_time_ms: Set(message.generation_time_ms),
        model_id: Set(message.model_id.clone()),
        finish_reason: Set(message.finish_reason.clone()),
        reasoning_ms: Set(message.reasoning_ms.map(u64_to_i64)),
        tenant_scope: Set(tenant_scope.to_string()),
    })
    .exec(db)
    .await
    .context("Failed to append chat turn message")?;

    Ok(())
}

/// Columns map_thread_summary reads, in order.
macro_rules! thread_summary_columns {
    () => {
        r#"
        t.id,
        t.title,
        t.model_id,
        t.system_prompt,
        t.created_at,
        t.updated_at,
        (
            SELECT m.content
            FROM chat_messages m
            WHERE m.thread_id = t.id
            ORDER BY m.created_at DESC, m.id DESC
            LIMIT 1
        ) AS last_message_preview,
        (
            SELECT COUNT(1)
            FROM chat_messages m
            WHERE m.thread_id = t.id
        ) AS message_count,
        EXISTS (
            SELECT 1
            FROM chat_messages m
            WHERE m.thread_id = t.id
              AND (m.content_parts LIKE '%input_image%' OR m.content_parts LIKE '%image_url%')
        ) AS has_images
        "#
    };
}

/// ?1 search pattern (or NULL), ?2-?4 cursor (or NULL), ?5 limit (-1 =
/// all, in THREAD_SUMMARY_PAGE_ORDER_SQL); the scope condition goes between
/// the two.
const THREAD_SUMMARY_PAGE_SQL: &str = concat!(
    "SELECT",
    thread_summary_columns!(),
    r#"
    FROM chat_threads t
    WHERE t.voice_session_id IS NULL
    AND (
        ?1 IS NULL
        OR t.title LIKE ?1 ESCAPE '\'
        OR EXISTS (
            SELECT 1 FROM chat_messages m
            WHERE m.thread_id = t.id AND m.content LIKE ?1 ESCAPE '\'
        )
    )
    AND (
        ?2 IS NULL
        OR t.updated_at < ?2
        OR (t.updated_at = ?2 AND t.created_at < ?3)
        OR (t.updated_at = ?2 AND t.created_at = ?3 AND t.id < ?4)
    )
    "#
);

const THREAD_SUMMARY_PAGE_ORDER_SQL: &str = r#"
    ORDER BY t.updated_at DESC, t.created_at DESC, t.id DESC
    LIMIT ?5
"#;

const THREAD_COUNT_SQL: &str = r#"
    SELECT COUNT(1)
    FROM chat_threads t
    WHERE t.voice_session_id IS NULL
    AND (
        ?1 IS NULL
        OR t.title LIKE ?1 ESCAPE '\'
        OR EXISTS (
            SELECT 1 FROM chat_messages m
            WHERE m.thread_id = t.id AND m.content LIKE ?1 ESCAPE '\'
        )
    )
"#;

const THREAD_SUMMARY_BY_ID_SQL: &str = concat!(
    "SELECT",
    thread_summary_columns!(),
    r#"
    FROM chat_threads t
    WHERE t.id = ?1
    "#
);

const CHAT_MESSAGES_LIST_SQL: &str = r#"
    SELECT
        id,
        thread_id,
        role,
        content,
        content_parts,
        created_at,
        tokens_generated,
        generation_time_ms,
        model_id,
        finish_reason,
        reasoning_ms
    FROM chat_messages
    WHERE thread_id = ?1
"#;

const CHAT_MESSAGES_LIST_ORDER_SQL: &str = r#"
    ORDER BY created_at ASC, id ASC
"#;

async fn fetch_thread_summary(
    db: &DatabaseConnection,
    thread_id: &str,
    scope: &RecordScope,
) -> anyhow::Result<Option<ChatThreadSummary>> {
    let mut values = vec![thread_id.into()];
    let in_scope = scope.and_condition("t.tenant_scope", &mut values);
    let row = db
        .query_one_raw(raw::statement(
            db,
            format!("{THREAD_SUMMARY_BY_ID_SQL}{in_scope}"),
            values,
        )?)
        .await
        .context("Failed to load chat thread summary")?;
    row.as_ref().map(map_thread_summary).transpose()
}

fn map_thread_summary(row: &QueryResult) -> anyhow::Result<ChatThreadSummary> {
    let message_count_raw: i64 = row.try_get_by_index(7)?;
    let has_images_raw: i64 = row.try_get_by_index(8)?;
    let latest_content: Option<String> = row.try_get_by_index(6)?;
    Ok(ChatThreadSummary {
        id: row.try_get_by_index(0)?,
        title: row.try_get_by_index(1)?,
        model_id: row.try_get_by_index(2)?,
        system_prompt: row.try_get_by_index(3)?,
        created_at: i64_to_u64(row.try_get_by_index(4)?),
        updated_at: i64_to_u64(row.try_get_by_index(5)?),
        last_message_preview: latest_content
            .map(|content| plain_text_preview(&content))
            .filter(|preview| !preview.is_empty()),
        message_count: i64_to_usize(message_count_raw),
        has_images: has_images_raw != 0,
    })
}

fn u64_to_i64(value: u64) -> i64 {
    i64::try_from(value).unwrap_or(i64::MAX)
}

fn map_thread_message(row: &QueryResult) -> anyhow::Result<ChatThreadMessage> {
    let content_parts_raw: Option<String> = row.try_get_by_index(4)?;
    let content_parts = content_parts_raw
        .as_deref()
        .and_then(|raw| serde_json::from_str::<Vec<JsonValue>>(raw).ok());
    let tokens_generated_raw: Option<i64> = row.try_get_by_index(6)?;
    Ok(ChatThreadMessage {
        id: row.try_get_by_index(0)?,
        thread_id: row.try_get_by_index(1)?,
        role: row.try_get_by_index(2)?,
        content: row.try_get_by_index(3)?,
        content_parts,
        created_at: i64_to_u64(row.try_get_by_index(5)?),
        tokens_generated: tokens_generated_raw.map(i64_to_usize),
        generation_time_ms: row.try_get_by_index(7)?,
        model_id: row.try_get_by_index(8)?,
        finish_reason: row.try_get_by_index(9)?,
        reasoning_ms: row.try_get_by_index::<Option<i64>>(10)?.map(i64_to_u64),
    })
}

fn now_unix_millis_i64() -> i64 {
    let duration = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    duration.as_millis() as i64
}

fn sanitize_thread_title(raw: Option<&str>) -> String {
    let normalized = raw
        .unwrap_or("")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if normalized.is_empty() {
        DEFAULT_THREAD_TITLE.to_string()
    } else {
        truncate_string(&normalized, 80)
    }
}

pub(crate) fn sanitize_system_prompt(raw: Option<&str>) -> Option<String> {
    raw.map(str::trim)
        .filter(|prompt| !prompt.is_empty())
        .map(|prompt| prompt.chars().take(65_536).collect())
}

fn truncate_string(input: &str, max_chars: usize) -> String {
    let mut result = String::new();
    for (idx, ch) in input.chars().enumerate() {
        if idx >= max_chars {
            break;
        }
        result.push(ch);
    }
    if input.chars().count() > max_chars {
        result.push_str("...");
    }
    result
}

fn opt_usize_to_i64(value: Option<usize>) -> anyhow::Result<Option<i64>> {
    match value {
        Some(number) => Ok(Some(
            i64::try_from(number).context("Numeric conversion overflow for tokens_generated")?,
        )),
        None => Ok(None),
    }
}

fn i64_to_u64(value: i64) -> u64 {
    if value.is_negative() {
        0
    } else {
        value as u64
    }
}

fn i64_to_usize(value: i64) -> usize {
    if value.is_negative() {
        0
    } else {
        value as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::env_lock;
    use serde_json::json;
    use std::future::Future;
    use tempfile::TempDir;

    async fn with_env_lock<T>(action: impl Future<Output = T>) -> T {
        let _guard = env_lock();
        action.await
    }

    fn setup_store() -> (TempDir, ChatStore) {
        let temp_dir = tempfile::tempdir().expect("temp dir should create");
        let db_path = temp_dir.path().join("izwi.sqlite3");
        let media_root = temp_dir.path().join("media");

        std::env::set_var("IZWI_DB_PATH", &db_path);
        std::env::set_var("IZWI_MEDIA_DIR", &media_root);

        let store = ChatStore::initialize().expect("store should init");
        (temp_dir, store)
    }

    fn clear_env() {
        std::env::remove_var("IZWI_DB_PATH");
        std::env::remove_var("IZWI_MEDIA_DIR");
    }

    #[tokio::test]
    async fn a_voice_reply_is_stored_with_its_tool_calls_and_read_back_as_its_rounds() {
        use crate::app::agent_runtime::ThreadMemory;
        use izwi_agent::{
            AgentEngine, AgentSession, MemoryMessageMeta, MemoryMessageRole, MemoryStore,
            ToolCallRecord,
        };

        with_env_lock(async {
            let (_temp, store) = setup_store();
            let store = Arc::new(store);
            let thread = store
                .create_voice_thread(
                    "voice-session-1".to_string(),
                    None,
                    &TenantScope::anonymous(),
                )
                .await
                .expect("voice thread");
            let session = AgentSession {
                id: "s".to_string(),
                agent_id: "voice".to_string(),
                thread_id: thread.id.clone(),
                created_at: 0,
                updated_at: 0,
            };
            let memory = ThreadMemory::new(store.clone(), RecordScope::anonymous(), None);
            let call = |id: &str, status: &str| ToolCallRecord {
                call_id: id.to_string(),
                name: "stock_level".to_string(),
                arguments: r#"{"item":"bolts"}"#.to_string(),
                status: status.to_string(),
                output: "12 left".to_string(),
                round: 0,
            };
            AgentEngine
                .commit_user_message(&memory, &session, "Any bolts?")
                .await
                .unwrap();
            AgentEngine
                .commit_assistant_reply(
                    &memory,
                    &session,
                    "Twelve.",
                    MemoryMessageMeta {
                        tool_calls: vec![call("c1", "ok"), call("c2", "cancelled")],
                        ..Default::default()
                    },
                )
                .await
                .unwrap();
            // A reply nobody heard still keeps what it looked up.
            AgentEngine
                .commit_assistant_reply(
                    &memory,
                    &session,
                    "",
                    MemoryMessageMeta {
                        tool_calls: vec![call("c3", "ok")],
                        ..Default::default()
                    },
                )
                .await
                .unwrap();

            // One assistant row a turn: the thread's readers see the reply.
            let rows = store
                .list_messages(thread.id.clone(), &RecordScope::anonymous())
                .await
                .unwrap();
            assert_eq!(rows.len(), 3);
            assert_eq!(rows[1].content, "Twelve.");
            assert_eq!(
                rows[1].content_parts.as_ref().unwrap()[0]["type"],
                "tool_calls"
            );

            let messages = memory.load_messages(&thread.id).await.unwrap();
            let shape: Vec<_> = messages
                .iter()
                .map(|message| (message.role, message.content.as_str()))
                .collect();
            assert_eq!(
                shape,
                [
                    (MemoryMessageRole::User, "Any bolts?"),
                    (MemoryMessageRole::Assistant, ""),
                    (MemoryMessageRole::Tool, "12 left"),
                    (MemoryMessageRole::Assistant, "Twelve."),
                    (MemoryMessageRole::Assistant, ""),
                    (MemoryMessageRole::Tool, "12 left"),
                ]
            );
            assert_eq!(messages[1].tool_calls[0].id, "c1");
            assert_eq!(
                messages[1].tool_calls.len(),
                1,
                "the cancelled call is gone"
            );
            assert_eq!(messages[2].tool_call_id.as_deref(), Some("c1"));
            clear_env();
        })
        .await;
    }

    #[tokio::test]
    async fn voice_threads_stay_out_of_chat_and_go_with_their_session() {
        with_env_lock(async {
            let (_temp, store) = setup_store();
            let chat = store
                .create_thread(Some("Planets".to_string()), None)
                .await
                .expect("thread");
            let voice = store
                .create_voice_thread(
                    "voice-session-1".to_string(),
                    None,
                    &TenantScope::anonymous(),
                )
                .await
                .expect("voice thread");

            let page = store
                .list_threads_page(ChatThreadListQuery::default(), &RecordScope::anonymous())
                .await
                .expect("list");
            let listed: Vec<_> = page
                .threads
                .iter()
                .map(|thread| thread.id.clone())
                .collect();
            assert_eq!(listed, vec![chat.id.clone()]);
            assert_eq!(page.total_count, 1);
            // The voice agent still reads its own thread.
            assert!(store
                .get_thread(voice.id.clone(), &RecordScope::anonymous())
                .await
                .expect("get")
                .is_some());

            assert_eq!(
                store
                    .delete_voice_threads("voice-session-1".to_string(), &RecordScope::anonymous())
                    .await
                    .expect("delete"),
                1
            );
            assert!(store
                .get_thread(voice.id, &RecordScope::anonymous())
                .await
                .expect("get")
                .is_none());
            assert!(store
                .get_thread(chat.id, &RecordScope::anonymous())
                .await
                .expect("get")
                .is_some());
            clear_env();
        })
        .await;
    }

    #[tokio::test]
    async fn generated_titles_never_replace_a_users_title() {
        with_env_lock(async {
            let (_temp, store) = setup_store();
            let untitled = store.create_thread(None, None).await.expect("thread");
            assert_eq!(untitled.title, DEFAULT_THREAD_TITLE);
            let titled = store
                .set_generated_title(
                    untitled.id.clone(),
                    "  Winter   plant care ".to_string(),
                    &RecordScope::anonymous(),
                )
                .await
                .expect("set title")
                .expect("thread exists");
            assert_eq!(titled.title, "Winter plant care");
            // A generated title does not move the thread up the list.
            assert_eq!(titled.updated_at, untitled.updated_at);

            let renamed = store
                .create_thread(Some("My name".to_string()), None)
                .await
                .expect("thread");
            let kept = store
                .set_generated_title(
                    renamed.id.clone(),
                    "Generated".to_string(),
                    &RecordScope::anonymous(),
                )
                .await
                .expect("set title")
                .expect("thread exists");
            assert_eq!(kept.title, "My name");

            assert!(store
                .set_generated_title(
                    "missing".to_string(),
                    "Title".to_string(),
                    &RecordScope::anonymous()
                )
                .await
                .expect("set title")
                .is_none());
            clear_env();
        })
        .await;
    }

    #[tokio::test]
    async fn pages_searches_and_summarises_threads() {
        with_env_lock(async {
            let (_temp, store) = setup_store();
            let mut ids = Vec::new();
            for (title, content, parts) in [
                ("Alpha", "**Bold** answer with [a link](https://x.test)", None),
                (
                    "Beta",
                    "Look at this chart",
                    Some(vec![
                        json!({"type": "text", "text": "Look at this chart"}),
                        json!({"type": "input_image", "input_image": {"image_url": "data:image/png;base64,AA"}}),
                    ]),
                ),
                ("Gamma", "Zebra crossings 100% explained", None),
            ] {
                let thread = store
                    .create_thread(Some(title.to_string()), None)
                    .await
                    .expect("thread should create");
                store
                    .append_message(
                        thread.id.clone(),
                        "user".to_string(),
                        content.to_string(),
                        parts,
                        None,
                        None,
                        None,
                        &RecordScope::anonymous(),
                    )
                    .await
                    .expect("message should append");
                ids.push(thread.id);
            }

            let first = store
                .list_threads_page(ChatThreadListQuery {
                    limit: Some(2),
                    ..ChatThreadListQuery::default()
                }, &RecordScope::anonymous())
                .await
                .expect("first page");
            assert_eq!(first.threads.len(), 2);
            assert_eq!(first.total_count, 3);
            let cursor = first.next_cursor.clone().expect("a second page exists");
            let second = store
                .list_threads_page(ChatThreadListQuery {
                    limit: Some(2),
                    after: Some(cursor),
                    ..ChatThreadListQuery::default()
                }, &RecordScope::anonymous())
                .await
                .expect("second page");
            assert_eq!(second.threads.len(), 1);
            assert!(second.next_cursor.is_none());
            let mut seen: Vec<String> = first
                .threads
                .iter()
                .chain(second.threads.iter())
                .map(|thread| thread.id.clone())
                .collect();
            seen.sort();
            let mut expected = ids.clone();
            expected.sort();
            assert_eq!(seen, expected);

            let all = store.list_threads().await.expect("all threads");
            let by_title = |title: &str| all.iter().find(|thread| thread.title == title).unwrap();
            assert_eq!(
                by_title("Alpha").last_message_preview.as_deref(),
                Some("Bold answer with a link")
            );
            assert!(by_title("Beta").has_images);
            assert!(!by_title("Alpha").has_images);

            // Search matches message text and titles, case-insensitively, and
            // treats % as a literal.
            let zebra = store
                .list_threads_page(ChatThreadListQuery {
                    search: Some("zebra".to_string()),
                    ..ChatThreadListQuery::default()
                }, &RecordScope::anonymous())
                .await
                .expect("search");
            assert_eq!(zebra.total_count, 1);
            assert_eq!(zebra.threads[0].title, "Gamma");
            let percent = store
                .list_threads_page(ChatThreadListQuery {
                    search: Some("100%".to_string()),
                    ..ChatThreadListQuery::default()
                }, &RecordScope::anonymous())
                .await
                .expect("literal percent search");
            assert_eq!(percent.total_count, 1);
            let title = store
                .list_threads_page(ChatThreadListQuery {
                    search: Some("BETA".to_string()),
                    ..ChatThreadListQuery::default()
                }, &RecordScope::anonymous())
                .await
                .expect("title search");
            assert_eq!(title.threads.len(), 1);
            clear_env();
        })
        .await;
    }

    #[tokio::test]
    async fn turns_record_the_model_and_finish_reason() {
        with_env_lock(async {
            let (_temp, store) = setup_store();
            let thread = store
                .create_thread(None, None)
                .await
                .expect("thread should create");
            let pending = store
                .prepare_user_message(
                    thread.id.clone(),
                    "Hi".to_string(),
                    None,
                    &RecordScope::anonymous(),
                )
                .await
                .expect("pending user message");
            let (user, assistant) = store
                .append_turn_with_system_prompt(
                    pending,
                    "Hello!".to_string(),
                    "Qwen3.5-4B".to_string(),
                    3,
                    10.0,
                    Some("length".to_string()),
                    None,
                )
                .await
                .expect("turn should persist");
            assert_eq!(user.model_id, None);
            assert_eq!(assistant.model_id.as_deref(), Some("Qwen3.5-4B"));

            let messages = store
                .list_messages(thread.id.clone(), &RecordScope::anonymous())
                .await
                .expect("messages should list");
            assert_eq!(messages[0].model_id, None);
            assert_eq!(messages[1].model_id.as_deref(), Some("Qwen3.5-4B"));
            assert_eq!(messages[1].finish_reason.as_deref(), Some("length"));
            clear_env();
        })
        .await;
    }

    fn retried_turn(user_message: ChatThreadMessage, reply: &str) -> ChatTurn {
        ChatTurn {
            user_message,
            assistant_content: reply.to_string(),
            model_id: "LFM2.5-1.2B-Instruct-GGUF".to_string(),
            tokens_generated: Some(2),
            generation_time_ms: Some(5.0),
            reasoning_ms: Some(1_200),
            finish_reason: Some("stop".to_string()),
            system_prompt_update: None,
            placement: TurnPlacement::ReplaceFromUser,
            scope: RecordScope::anonymous(),
        }
    }

    #[tokio::test]
    async fn replacing_from_a_user_message_drops_it_and_everything_after() {
        with_env_lock(async {
            let (_temp, store) = setup_store();
            let thread = store.create_thread(None, None).await.unwrap();
            let mut turns = Vec::new();
            for (question, answer) in [("First?", "One"), ("Second?", "Two")] {
                let pending = store
                    .prepare_user_message(
                        thread.id.clone(),
                        question.into(),
                        None,
                        &RecordScope::anonymous(),
                    )
                    .await
                    .unwrap();
                turns.push(
                    store
                        .append_turn_with_system_prompt(
                            pending,
                            answer.into(),
                            "Qwen3.5-4B".into(),
                            3,
                            10.0,
                            Some("stop".into()),
                            None,
                        )
                        .await
                        .unwrap(),
                );
            }
            let first_user = turns[0].0.clone();

            // Retry: the same prompt keeps its id and time and gets a new reply.
            let (user, reply) = store
                .commit_turn(retried_turn(first_user.clone(), "Uno"))
                .await
                .unwrap();
            assert_eq!(user.id, first_user.id);
            assert_eq!(user.created_at, first_user.created_at);
            let messages = store
                .list_messages(thread.id.clone(), &RecordScope::anonymous())
                .await
                .unwrap();
            let contents = messages
                .iter()
                .map(|message| message.content.as_str())
                .collect::<Vec<_>>();
            assert_eq!(contents, ["First?", "Uno"]);
            assert_eq!(messages[1].id, reply.id);
            assert_eq!(messages[1].reasoning_ms, Some(1_200));
            assert_eq!(
                messages[1].model_id.as_deref(),
                Some("LFM2.5-1.2B-Instruct-GGUF")
            );

            // Edit: new text for the same message.
            let mut edited = first_user.clone();
            edited.content = "First, edited?".into();
            store
                .commit_turn(retried_turn(edited, "Edited answer"))
                .await
                .unwrap();
            let messages = store
                .list_messages(thread.id.clone(), &RecordScope::anonymous())
                .await
                .unwrap();
            let contents = messages
                .iter()
                .map(|message| message.content.as_str())
                .collect::<Vec<_>>();
            assert_eq!(contents, ["First, edited?", "Edited answer"]);
            assert_eq!(messages[0].id, first_user.id);
            clear_env();
        })
        .await;
    }

    #[tokio::test]
    async fn a_stopped_turn_keeps_its_prompt_even_without_reply_text() {
        with_env_lock(async {
            let (_temp, store) = setup_store();
            let thread = store.create_thread(None, None).await.unwrap();
            let pending = store
                .prepare_user_message(
                    thread.id.clone(),
                    "Tell me a story".into(),
                    None,
                    &RecordScope::anonymous(),
                )
                .await
                .unwrap();
            store
                .commit_turn(ChatTurn {
                    user_message: pending,
                    assistant_content: String::new(),
                    model_id: "Qwen3.5-0.8B".into(),
                    tokens_generated: None,
                    generation_time_ms: Some(40.0),
                    reasoning_ms: None,
                    finish_reason: Some(CANCELLED_FINISH_REASON.into()),
                    system_prompt_update: None,
                    placement: TurnPlacement::Append,
                    scope: RecordScope::anonymous(),
                })
                .await
                .expect("a stopped turn persists");
            let messages = store
                .list_messages(thread.id.clone(), &RecordScope::anonymous())
                .await
                .unwrap();
            assert_eq!(messages.len(), 2);
            assert_eq!(messages[0].content, "Tell me a story");
            assert_eq!(messages[1].content, "");
            assert_eq!(
                messages[1].finish_reason.as_deref(),
                Some(CANCELLED_FINISH_REASON)
            );
            assert_eq!(messages[1].tokens_generated, None);
            clear_env();
        })
        .await;
    }

    #[tokio::test]
    async fn deletes_one_message_of_its_own_thread() {
        with_env_lock(async {
            let (_temp, store) = setup_store();
            let thread = store.create_thread(None, None).await.unwrap();
            let other = store.create_thread(None, None).await.unwrap();
            let pending = store
                .prepare_user_message(
                    thread.id.clone(),
                    "Hi".into(),
                    None,
                    &RecordScope::anonymous(),
                )
                .await
                .unwrap();
            let (_, reply) = store
                .append_turn_with_system_prompt(
                    pending,
                    "Hello".into(),
                    "Qwen3.5-0.8B".into(),
                    1,
                    1.0,
                    None,
                    None,
                )
                .await
                .unwrap();

            assert!(!store
                .delete_message(
                    other.id.clone(),
                    reply.id.clone(),
                    &RecordScope::anonymous()
                )
                .await
                .unwrap());
            assert!(store
                .delete_message(
                    thread.id.clone(),
                    reply.id.clone(),
                    &RecordScope::anonymous()
                )
                .await
                .unwrap());
            assert!(!store
                .delete_message(
                    thread.id.clone(),
                    reply.id.clone(),
                    &RecordScope::anonymous()
                )
                .await
                .unwrap());
            let messages = store
                .list_messages(thread.id.clone(), &RecordScope::anonymous())
                .await
                .unwrap();
            assert_eq!(messages.len(), 1);
            assert_eq!(messages[0].content, "Hi");
            clear_env();
        })
        .await;
    }

    #[tokio::test]
    async fn persists_threads_messages_and_content_parts() {
        with_env_lock(async {
            let (_temp, store) = setup_store();
            assert!(store
                .list_threads()
                .await
                .expect("threads should list")
                .is_empty());

            let thread = store
                .create_thread_with_system_prompt(
                    Some("  A   thread title  ".to_string()),
                    Some("qwen".to_string()),
                    Some("  Be concise.  ".to_string()),
                    &TenantScope::anonymous(),
                )
                .await
                .expect("thread should create");
            assert_eq!(thread.title, "A thread title");
            assert_eq!(thread.system_prompt.as_deref(), Some("Be concise."));
            assert_eq!(thread.message_count, 0);

            let content_parts = vec![json!({"type": "text", "text": "hello"})];
            let user_message = store
                .append_message(
                    thread.id.clone(),
                    "user".to_string(),
                    "hello".to_string(),
                    Some(content_parts.clone()),
                    Some("qwen-updated".to_string()),
                    None,
                    None,
                    &RecordScope::anonymous(),
                )
                .await
                .expect("user message should append");
            assert_eq!(user_message.content_parts, Some(content_parts.clone()));

            // Force the predecessor ahead of wall clock so message ordering
            // cannot accidentally rely on UUID tie-breaking or clock progress.
            let forced_user_created_at = i64::try_from(user_message.created_at)
                .expect("message timestamp should fit i64")
                .saturating_add(60_000);
            let db = store
                .db
                .connection()
                .await
                .expect("database should connect");
            chat_messages::Entity::update_many()
                .col_expr(
                    chat_messages::Column::CreatedAt,
                    Expr::value(forced_user_created_at),
                )
                .filter(chat_messages::Column::Id.eq(user_message.id.clone()))
                .exec(db)
                .await
                .expect("message timestamp should update");

            let assistant_message = store
                .append_message(
                    thread.id.clone(),
                    "assistant".to_string(),
                    "world".to_string(),
                    None,
                    Some("qwen-updated".to_string()),
                    Some(42),
                    Some(12.5),
                    &RecordScope::anonymous(),
                )
                .await
                .expect("assistant message should append");
            assert_eq!(assistant_message.tokens_generated, Some(42));
            assert_eq!(
                assistant_message.created_at,
                i64_to_u64(forced_user_created_at.saturating_add(1))
            );

            let messages = store
                .list_messages(thread.id.clone(), &RecordScope::anonymous())
                .await
                .expect("messages should list");
            assert_eq!(messages.len(), 2);
            assert_eq!(messages[0].id, user_message.id);
            assert_eq!(messages[0].content_parts, Some(content_parts));
            assert_eq!(messages[1].id, assistant_message.id);
            assert_eq!(messages[1].generation_time_ms, Some(12.5));

            let summary = store
                .get_thread(thread.id.clone(), &RecordScope::anonymous())
                .await
                .expect("thread should load")
                .expect("thread should exist");
            assert_eq!(summary.model_id.as_deref(), Some("qwen-updated"));
            assert_eq!(summary.last_message_preview.as_deref(), Some("world"));
            assert_eq!(summary.message_count, 2);

            let updated = store
                .update_thread_settings(
                    thread.id.clone(),
                    Some("Renamed".to_string()),
                    Some("".to_string()),
                    &RecordScope::anonymous(),
                )
                .await
                .expect("title should update")
                .expect("thread should exist");
            assert_eq!(updated.title, "Renamed");
            assert!(updated.system_prompt.is_none());

            assert!(store
                .delete_thread(thread.id.clone(), &RecordScope::anonymous())
                .await
                .expect("thread should delete"));
            assert!(store
                .list_messages(thread.id, &RecordScope::anonymous())
                .await
                .expect("messages should list")
                .is_empty());
            clear_env();
        })
        .await;
    }

    #[tokio::test]
    async fn append_message_requires_existing_thread() {
        with_env_lock(async {
            let (_temp, store) = setup_store();
            let err = store
                .append_message(
                    "missing".to_string(),
                    "user".to_string(),
                    "hello".to_string(),
                    None,
                    None,
                    None,
                    None,
                    &RecordScope::anonymous(),
                )
                .await
                .expect_err("missing thread should fail");
            assert!(err.to_string().contains("Thread not found"));
            clear_env();
        })
        .await;
    }

    #[tokio::test]
    async fn empty_assistant_turn_is_not_persisted_but_reasoning_is_preserved() {
        with_env_lock(async {
            let (_temp, store) = setup_store();
            let thread = store.create_thread(None, None).await.unwrap();
            let pending = store
                .prepare_user_message(
                    thread.id.clone(),
                    "hello".into(),
                    None,
                    &RecordScope::anonymous(),
                )
                .await
                .unwrap();
            for text in ["", " \n\t"] {
                let result = store
                    .append_turn_with_system_prompt(
                        pending.clone(),
                        text.into(),
                        "LFM2.5-1.2B-Thinking-GGUF".into(),
                        48,
                        224.0,
                        None,
                        Some("new prompt".into()),
                    )
                    .await;
                assert!(result.is_err());
                assert!(store
                    .list_messages(thread.id.clone(), &RecordScope::anonymous())
                    .await
                    .unwrap()
                    .is_empty());
                assert!(store
                    .get_thread(thread.id.clone(), &RecordScope::anonymous())
                    .await
                    .unwrap()
                    .unwrap()
                    .system_prompt
                    .is_none());
            }
            let reasoning = "<think>unfinished reasoning";
            let (_, assistant) = store
                .append_turn_with_system_prompt(
                    pending,
                    reasoning.into(),
                    "LFM2.5-1.2B-Thinking-GGUF".into(),
                    8,
                    100.0,
                    None,
                    None,
                )
                .await
                .unwrap();
            assert_eq!(assistant.content, reasoning);
            clear_env();
        })
        .await;
    }

    #[tokio::test]
    async fn append_turn_publishes_both_messages_atomically_and_in_order() {
        with_env_lock(async {
            let (_temp, store) = setup_store();
            let thread = store
                .create_thread(None, None)
                .await
                .expect("thread should create");
            let content_parts = vec![json!({"type": "text", "text": "hello"})];
            let pending_user = store
                .prepare_user_message(
                    thread.id.clone(),
                    "hello".to_string(),
                    Some(content_parts.clone()),
                    &RecordScope::anonymous(),
                )
                .await
                .expect("pending user should prepare");

            assert!(store
                .list_messages(thread.id.clone(), &RecordScope::anonymous())
                .await
                .expect("messages should list before commit")
                .is_empty());

            let (user, assistant) = store
                .append_turn_with_system_prompt(
                    pending_user.clone(),
                    "world".to_string(),
                    "Qwen3.5-4B".to_string(),
                    7,
                    12.5,
                    None,
                    None,
                )
                .await
                .expect("turn should append");
            assert_eq!(user.id, pending_user.id);
            assert!(assistant.created_at > user.created_at);

            let messages = store
                .list_messages(thread.id.clone(), &RecordScope::anonymous())
                .await
                .expect("messages should list after commit");
            assert_eq!(messages.len(), 2);
            assert_eq!(messages[0].id, user.id);
            assert_eq!(messages[0].content_parts, Some(content_parts));
            assert_eq!(messages[1].id, assistant.id);
            assert_eq!(messages[1].tokens_generated, Some(7));

            let summary = store
                .get_thread(thread.id, &RecordScope::anonymous())
                .await
                .expect("thread should load")
                .expect("thread should exist");
            assert_eq!(summary.message_count, 2);
            assert_eq!(summary.last_message_preview.as_deref(), Some("world"));
            clear_env();
        })
        .await;
    }

    #[tokio::test]
    async fn consecutive_turns_receive_strictly_monotonic_timestamps() {
        with_env_lock(async {
            let (_temp, store) = setup_store();
            let thread = store
                .create_thread_with_system_prompt(
                    None,
                    None,
                    Some("original prompt".to_string()),
                    &TenantScope::anonymous(),
                )
                .await
                .expect("thread should create");
            let first_pending = store
                .prepare_user_message(
                    thread.id.clone(),
                    "first".to_string(),
                    None,
                    &RecordScope::anonymous(),
                )
                .await
                .expect("first pending user");
            let (_, first_assistant) = store
                .append_turn_with_system_prompt(
                    first_pending,
                    "first answer".to_string(),
                    "Qwen3.5-4B".to_string(),
                    2,
                    1.0,
                    None,
                    Some("updated prompt".to_string()),
                )
                .await
                .expect("first turn");

            // Simulate a wall-clock tie or rollback. Transactional ordering
            // must advance past the already committed assistant timestamp.
            let mut second_pending = store
                .prepare_user_message(
                    thread.id.clone(),
                    "second".to_string(),
                    None,
                    &RecordScope::anonymous(),
                )
                .await
                .expect("second pending user");
            second_pending.created_at = first_assistant.created_at;
            let (second_user, second_assistant) = store
                .append_turn_with_system_prompt(
                    second_pending,
                    "second answer".to_string(),
                    "Qwen3.5-4B".to_string(),
                    2,
                    1.0,
                    None,
                    None,
                )
                .await
                .expect("second turn");

            assert!(second_user.created_at > first_assistant.created_at);
            assert!(second_assistant.created_at > second_user.created_at);
            let messages = store
                .list_messages(thread.id.clone(), &RecordScope::anonymous())
                .await
                .expect("messages");
            assert_eq!(
                messages
                    .windows(2)
                    .map(|pair| pair[0].created_at < pair[1].created_at)
                    .collect::<Vec<_>>(),
                vec![true, true, true]
            );
            let summary = store
                .get_thread(thread.id, &RecordScope::anonymous())
                .await
                .expect("thread lookup")
                .expect("thread exists");
            assert_eq!(summary.system_prompt.as_deref(), Some("updated prompt"));
            clear_env();
        })
        .await;
    }

    #[tokio::test]
    async fn failed_turn_rolls_back_messages_and_system_prompt_update() {
        with_env_lock(async {
            let (_temp, store) = setup_store();
            let thread = store
                .create_thread_with_system_prompt(
                    None,
                    None,
                    Some("original prompt".to_string()),
                    &TenantScope::anonymous(),
                )
                .await
                .expect("thread should create");
            let pending = store
                .prepare_user_message(
                    thread.id.clone(),
                    "hello".to_string(),
                    None,
                    &RecordScope::anonymous(),
                )
                .await
                .expect("pending user");

            store
                .append_turn_with_system_prompt(
                    pending,
                    "answer".to_string(),
                    "Qwen3.5-4B".to_string(),
                    usize::MAX,
                    1.0,
                    None,
                    Some("must not persist".to_string()),
                )
                .await
                .expect_err("overflowing token metadata should fail the transaction");

            assert!(store
                .list_messages(thread.id.clone(), &RecordScope::anonymous())
                .await
                .expect("messages")
                .is_empty());
            let summary = store
                .get_thread(thread.id, &RecordScope::anonymous())
                .await
                .expect("thread lookup")
                .expect("thread exists");
            assert_eq!(summary.system_prompt.as_deref(), Some("original prompt"));
            clear_env();
        })
        .await;
    }

    /// Background workers (batch heartbeats, maintenance) commit to the same
    /// SQLite file continuously. A turn transaction that reads before it
    /// writes must not lose its write upgrade to those commits
    /// (SQLITE_BUSY_SNAPSHOT), which the busy timeout cannot retry.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn turns_persist_while_another_connection_commits_continuously() {
        use std::sync::atomic::{AtomicBool, Ordering};

        with_env_lock(async {
            let (_temp, store) = setup_store();
            let thread = store
                .create_thread_with_system_prompt(None, None, None, &TenantScope::anonymous())
                .await
                .expect("thread should create");

            let stop = Arc::new(AtomicBool::new(false));
            let writer_store = store.clone();
            let writer_stop = stop.clone();
            let writer = tokio::spawn(async move {
                let db = writer_store
                    .db
                    .connection()
                    .await
                    .expect("writer connection");
                let mut commits = 0usize;
                while !writer_stop.load(Ordering::Relaxed) {
                    db.execute_unprepared(
                        "INSERT INTO runtime_admission_locks (id, lock_value) \
                         VALUES ('chat-store-test-writer', 1) \
                         ON CONFLICT(id) DO UPDATE SET lock_value = lock_value + 1",
                    )
                    .await
                    .expect("background commit");
                    commits += 1;
                }
                commits
            });

            const TURNS: usize = 100;
            for turn in 0..TURNS {
                let pending = store
                    .prepare_user_message(
                        thread.id.clone(),
                        format!("question {turn}"),
                        None,
                        &RecordScope::anonymous(),
                    )
                    .await
                    .expect("pending user");
                store
                    .append_turn_with_system_prompt(
                        pending,
                        format!("answer {turn}"),
                        "Qwen3.6-35B-A3B-FP8".to_string(),
                        8,
                        1.0,
                        None,
                        None,
                    )
                    .await
                    .unwrap_or_else(|err| panic!("turn {turn} should persist: {err:#}"));
            }

            stop.store(true, Ordering::Relaxed);
            let commits = writer.await.expect("writer task");
            assert!(
                commits > 0,
                "background writer must have overlapped the turns"
            );
            assert_eq!(
                store
                    .list_messages(thread.id, &RecordScope::anonymous())
                    .await
                    .expect("messages")
                    .len(),
                TURNS * 2
            );
            clear_env();
        })
        .await;
    }

    /// A thread and its messages are its tenant's: another tenant neither
    /// lists, counts, finds nor changes them, while every-tenant access (an
    /// admin's) reaches them, and what it writes stays the owner's.
    #[tokio::test]
    async fn threads_and_messages_stay_in_their_tenants_scope() {
        with_env_lock(async {
            let (_temp, store) = setup_store();
            let (a, b) = (TenantScope::for_tenant("a"), TenantScope::for_tenant("b"));
            let (in_a, in_b) = (RecordScope::Tenant(a.clone()), RecordScope::Tenant(b));
            let thread = store
                .create_thread_with_system_prompt(Some("Secret plans".into()), None, None, &a)
                .await
                .unwrap();
            let pending = store
                .prepare_user_message(thread.id.clone(), "Secret question".into(), None, &in_a)
                .await
                .unwrap();
            let (user, reply) = store
                .commit_turn(ChatTurn {
                    user_message: pending.clone(),
                    assistant_content: "Secret answer".into(),
                    model_id: "Qwen3.5-0.8B".into(),
                    tokens_generated: Some(2),
                    generation_time_ms: Some(1.0),
                    reasoning_ms: None,
                    finish_reason: Some("stop".into()),
                    system_prompt_update: None,
                    placement: TurnPlacement::Append,
                    scope: in_a.clone(),
                })
                .await
                .unwrap();

            for search in [None, Some("Secret".to_string())] {
                let page = store
                    .list_threads_page(
                        ChatThreadListQuery {
                            search,
                            ..ChatThreadListQuery::default()
                        },
                        &in_b,
                    )
                    .await
                    .unwrap();
                assert!(page.threads.is_empty());
                assert_eq!(page.total_count, 0);
            }
            assert!(store
                .get_thread(thread.id.clone(), &in_b)
                .await
                .unwrap()
                .is_none());
            assert!(store
                .list_messages(thread.id.clone(), &in_b)
                .await
                .unwrap()
                .is_empty());
            assert!(store
                .update_thread_settings(thread.id.clone(), Some("Mine".into()), None, &in_b)
                .await
                .unwrap()
                .is_none());
            assert!(store
                .set_generated_title(thread.id.clone(), "Mine".into(), &in_b)
                .await
                .unwrap()
                .is_none());
            assert!(!store
                .delete_message(thread.id.clone(), reply.id.clone(), &in_b)
                .await
                .unwrap());
            assert!(!store.delete_thread(thread.id.clone(), &in_b).await.unwrap());
            let not_found = |err: anyhow::Error| StoreError::find(&err).is_some();
            assert!(store
                .prepare_user_message(thread.id.clone(), "Mine".into(), None, &in_b)
                .await
                .is_err_and(not_found));
            assert!(store
                .append_message(
                    thread.id.clone(),
                    "user".into(),
                    "Mine".into(),
                    None,
                    None,
                    None,
                    None,
                    &in_b,
                )
                .await
                .is_err_and(not_found));
            // A turn whose thread is not in its scope is not stored, even
            // with the owner's prepared message.
            assert!(store
                .commit_turn(ChatTurn {
                    scope: in_b.clone(),
                    ..retried_turn(user.clone(), "Replaced")
                })
                .await
                .is_err_and(not_found));

            let owned = store
                .get_thread(thread.id.clone(), &in_a)
                .await
                .unwrap()
                .unwrap();
            assert_eq!(owned.title, "Secret plans");
            let messages = store.list_messages(thread.id.clone(), &in_a).await.unwrap();
            assert_eq!(
                messages.iter().map(|m| m.id.as_str()).collect::<Vec<_>>(),
                [user.id.as_str(), reply.id.as_str()]
            );

            // Every-tenant access reaches the thread; a message it appends
            // is the thread owner's, not the anonymous scope's.
            assert!(store
                .get_thread(thread.id.clone(), &RecordScope::All)
                .await
                .unwrap()
                .is_some());
            store
                .append_message(
                    thread.id.clone(),
                    "user".into(),
                    "From an admin".into(),
                    None,
                    None,
                    None,
                    None,
                    &RecordScope::All,
                )
                .await
                .unwrap();
            assert_eq!(
                store
                    .list_messages(thread.id.clone(), &in_a)
                    .await
                    .unwrap()
                    .len(),
                3
            );
            assert!(store
                .list_messages(thread.id.clone(), &RecordScope::anonymous())
                .await
                .unwrap()
                .is_empty());
            assert!(store
                .list_threads_page(ChatThreadListQuery::default(), &RecordScope::anonymous())
                .await
                .unwrap()
                .threads
                .is_empty());
            assert!(store.delete_thread(thread.id.clone(), &in_a).await.unwrap());
            clear_env();
        })
        .await;
    }

    /// Deleting a voice session's threads takes only those in scope.
    #[tokio::test]
    async fn voice_threads_are_deleted_only_in_scope() {
        with_env_lock(async {
            let (_temp, store) = setup_store();
            let a = TenantScope::for_tenant("a");
            let thread = store
                .create_voice_thread("voice-session-1".into(), None, &a)
                .await
                .unwrap();
            let in_b = RecordScope::Tenant(TenantScope::for_tenant("b"));
            assert_eq!(
                store
                    .delete_voice_threads("voice-session-1".into(), &in_b)
                    .await
                    .unwrap(),
                0
            );
            assert!(store
                .get_thread(thread.id.clone(), &RecordScope::Tenant(a.clone()))
                .await
                .unwrap()
                .is_some());
            assert_eq!(
                store
                    .delete_voice_threads("voice-session-1".into(), &RecordScope::Tenant(a))
                    .await
                    .unwrap(),
                1
            );
            clear_env();
        })
        .await;
    }

    #[tokio::test]
    async fn turn_lock_serializes_work_for_the_same_thread() {
        with_env_lock(async {
            let (_temp, store) = setup_store();
            let first_guard = store.lock_turn("thread-1").await;
            let waiter_store = store.clone();
            let waiter = tokio::spawn(async move {
                let _guard = waiter_store.lock_turn("thread-1").await;
            });

            assert!(
                tokio::time::timeout(std::time::Duration::from_millis(20), async {
                    while !waiter.is_finished() {
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .is_err()
            );

            drop(first_guard);
            tokio::time::timeout(std::time::Duration::from_secs(1), waiter)
                .await
                .expect("waiter should acquire after release")
                .expect("waiter task should complete");
            clear_env();
        })
        .await;
    }
}

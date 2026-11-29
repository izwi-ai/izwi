//! Persistent first-run onboarding state backed by SQLite.
//!
//! Each tenant goes through first-run setup on its own: its state is one
//! row, `default` for the local anonymous principal (a single-user
//! install's) and the tenant's scope string for any other. The analytics
//! choice is the install's, kept on the `default` row, and only an admin
//! changes it.

use anyhow::Context;
use izwi_hooks::TenantScope;
use sea_orm::sea_query::OnConflict;
use sea_orm::{ColumnTrait, DatabaseConnection, EntityTrait, QueryFilter, Set};
use serde::Serialize;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::db::StoreDatabase;
use crate::entity::onboarding_state;

/// The local anonymous principal's row, which also holds the install's
/// analytics choice.
const ONBOARDING_STATE_ID: &str = "default";

/// The row of `owner`'s onboarding state.
fn state_id(owner: &TenantScope) -> String {
    if owner.is_anonymous() {
        ONBOARDING_STATE_ID.to_string()
    } else {
        owner.as_str().to_string()
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct OnboardingState {
    pub completed: bool,
    pub completed_at: Option<u64>,
    pub analytics_opt_in: bool,
}

#[derive(Clone)]
pub struct OnboardingStore {
    db: StoreDatabase,
}

impl OnboardingStore {
    pub fn initialize() -> anyhow::Result<Self> {
        Ok(Self {
            db: StoreDatabase::from_default_path()?,
        })
    }

    pub fn initialize_with_database(db: StoreDatabase) -> Self {
        Self { db }
    }

    /// `owner`'s onboarding state, with the install's analytics choice.
    pub async fn get_state(&self, owner: &TenantScope) -> anyhow::Result<OnboardingState> {
        let db = self.db.connection().await?;
        read_state(db, owner).await
    }

    pub async fn mark_completed(&self, owner: &TenantScope) -> anyhow::Result<OnboardingState> {
        let db = self.db.connection().await?;
        let completed_at = current_timestamp();
        let state = onboarding_state::ActiveModel {
            id: Set(state_id(owner)),
            completed_at: Set(Some(completed_at as i64)),
            tenant_scope: Set(owner.as_str().to_string()),
            ..Default::default()
        };

        onboarding_state::Entity::insert(state)
            .on_conflict(
                OnConflict::column(onboarding_state::Column::Id)
                    .update_column(onboarding_state::Column::CompletedAt)
                    .to_owned(),
            )
            .exec(db)
            .await
            .context("Failed to mark onboarding completed")?;

        read_state(db, owner).await
    }

    /// Show `owner` first-run setup again ("Run setup again"); the
    /// analytics choice stays.
    pub async fn reset(&self, owner: &TenantScope) -> anyhow::Result<OnboardingState> {
        let db = self.db.connection().await?;
        let state = onboarding_state::ActiveModel {
            id: Set(state_id(owner)),
            completed_at: Set(None),
            tenant_scope: Set(owner.as_str().to_string()),
            ..Default::default()
        };

        onboarding_state::Entity::insert(state)
            .on_conflict(
                OnConflict::column(onboarding_state::Column::Id)
                    .update_column(onboarding_state::Column::CompletedAt)
                    .to_owned(),
            )
            .exec(db)
            .await
            .context("Failed to reset onboarding")?;

        read_state(db, owner).await
    }

    /// Set the install's analytics choice (callers check that an admin
    /// asks); returns the local anonymous principal's state.
    pub async fn set_analytics_opt_in(
        &self,
        analytics_opt_in: bool,
    ) -> anyhow::Result<OnboardingState> {
        let db = self.db.connection().await?;
        let state = onboarding_state::ActiveModel {
            id: Set(ONBOARDING_STATE_ID.to_string()),
            analytics_opt_in: Set(bool_to_i64(analytics_opt_in)),
            tenant_scope: Set(TenantScope::anonymous().as_str().to_string()),
            ..Default::default()
        };

        onboarding_state::Entity::insert(state)
            .on_conflict(
                OnConflict::column(onboarding_state::Column::Id)
                    .update_column(onboarding_state::Column::AnalyticsOptIn)
                    .to_owned(),
            )
            .exec(db)
            .await
            .context("Failed to update onboarding analytics preference")?;

        read_state(db, &TenantScope::anonymous()).await
    }
}

async fn read_state(
    db: &DatabaseConnection,
    owner: &TenantScope,
) -> anyhow::Result<OnboardingState> {
    let own = find_state(db, owner).await?;
    let install = if owner.is_anonymous() {
        own.clone()
    } else {
        find_state(db, &TenantScope::anonymous()).await?
    };
    let completed_at = own
        .and_then(|model| model.completed_at)
        .and_then(i64_to_u64);
    Ok(OnboardingState {
        completed: completed_at.is_some(),
        completed_at,
        analytics_opt_in: install.is_some_and(|model| i64_to_bool(model.analytics_opt_in)),
    })
}

async fn find_state(
    db: &DatabaseConnection,
    owner: &TenantScope,
) -> anyhow::Result<Option<onboarding_state::Model>> {
    onboarding_state::Entity::find_by_id(state_id(owner))
        .filter(onboarding_state::Column::TenantScope.eq(owner.as_str()))
        .one(db)
        .await
        .context("Failed to load onboarding state")
}

fn i64_to_u64(value: i64) -> Option<u64> {
    if value > 0 {
        Some(value as u64)
    } else {
        None
    }
}

fn current_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs())
        .unwrap_or(0)
}

fn bool_to_i64(value: bool) -> i64 {
    if value {
        1
    } else {
        0
    }
}

fn i64_to_bool(value: i64) -> bool {
    value > 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::env_lock;
    use std::future::Future;
    use tempfile::TempDir;

    async fn with_env_lock<T>(action: impl Future<Output = T>) -> T {
        let _guard = env_lock();
        action.await
    }

    fn setup_store() -> (TempDir, OnboardingStore) {
        let temp_dir = tempfile::tempdir().expect("temp dir should create");
        let db_path = temp_dir.path().join("izwi.sqlite3");
        let media_root = temp_dir.path().join("media");

        std::env::set_var("IZWI_DB_PATH", &db_path);
        std::env::set_var("IZWI_MEDIA_DIR", &media_root);

        let store = OnboardingStore::initialize().expect("store should init");
        (temp_dir, store)
    }

    fn clear_env() {
        std::env::remove_var("IZWI_DB_PATH");
        std::env::remove_var("IZWI_MEDIA_DIR");
    }

    #[tokio::test]
    async fn onboarding_defaults_to_incomplete() {
        with_env_lock(async {
            let (_temp, store) = setup_store();
            let local = TenantScope::anonymous();
            let state = store.get_state(&local).await.expect("state should load");
            assert!(!state.completed);
            assert!(state.completed_at.is_none());
            assert!(!state.analytics_opt_in);
            clear_env();
        })
        .await;
    }

    #[tokio::test]
    async fn mark_completed_sets_timestamp() {
        with_env_lock(async {
            let (_temp, store) = setup_store();
            let local = TenantScope::anonymous();
            let state = store
                .mark_completed(&local)
                .await
                .expect("state should update");
            assert!(state.completed);
            assert!(state.completed_at.is_some());
            assert!(!state.analytics_opt_in);

            let reload = store.get_state(&local).await.expect("state should reload");
            assert!(reload.completed);
            assert!(reload.completed_at.is_some());
            assert!(!reload.analytics_opt_in);
            clear_env();
        })
        .await;
    }

    #[tokio::test]
    async fn analytics_opt_in_updates_without_losing_completion_state() {
        with_env_lock(async {
            let (_temp, store) = setup_store();
            let local = TenantScope::anonymous();
            let initial = store.get_state(&local).await.expect("state should load");
            assert!(!initial.analytics_opt_in);

            let opted_in = store
                .set_analytics_opt_in(true)
                .await
                .expect("opt-in should persist");
            assert!(opted_in.analytics_opt_in);
            assert!(!opted_in.completed);
            assert!(opted_in.completed_at.is_none());

            let completed = store
                .mark_completed(&local)
                .await
                .expect("state should complete");
            assert!(completed.analytics_opt_in);
            assert!(completed.completed);
            assert!(completed.completed_at.is_some());

            let opted_out = store
                .set_analytics_opt_in(false)
                .await
                .expect("opt-out should persist");
            assert!(!opted_out.analytics_opt_in);
            assert!(opted_out.completed);
            assert!(opted_out.completed_at.is_some());
            clear_env();
        })
        .await;
    }

    #[tokio::test]
    async fn reset_shows_setup_again_and_keeps_the_analytics_choice() {
        with_env_lock(async {
            let (_temp, store) = setup_store();
            let local = TenantScope::anonymous();
            store.set_analytics_opt_in(true).await.expect("opt in");
            store.mark_completed(&local).await.expect("complete");

            let reset = store.reset(&local).await.expect("reset");
            assert!(!reset.completed);
            assert!(reset.completed_at.is_none());
            assert!(reset.analytics_opt_in);
            assert!(!store.get_state(&local).await.expect("reload").completed);
            clear_env();
        })
        .await;
    }

    /// Each tenant completes and resets setup on its own, and sees the
    /// install's analytics choice.
    #[tokio::test]
    async fn each_tenant_has_its_own_setup_state() {
        with_env_lock(async {
            let (_temp, store) = setup_store();
            let local = TenantScope::anonymous();
            let acme = TenantScope::for_tenant("acme");
            let globex = TenantScope::for_tenant("globex");
            store.set_analytics_opt_in(true).await.expect("opt in");

            let completed = store.mark_completed(&acme).await.expect("complete");
            assert!(completed.completed);
            assert!(completed.analytics_opt_in, "the install's choice");
            assert!(!store.get_state(&local).await.expect("local").completed);
            assert!(!store.get_state(&globex).await.expect("globex").completed);

            store.mark_completed(&local).await.expect("complete");
            let reset = store.reset(&acme).await.expect("reset");
            assert!(!reset.completed);
            assert!(reset.analytics_opt_in);
            assert!(store.get_state(&local).await.expect("local").completed);
            clear_env();
        })
        .await;
    }
}

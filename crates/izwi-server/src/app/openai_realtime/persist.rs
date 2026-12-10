//! Optional voice history for OpenAI Realtime sessions (D5). Off by default:
//! OpenAI's sessions are ephemeral, and a client that keeps its own history
//! (LiveKit, Pipecat) should not leave a second copy behind. With
//! `IZWI_REALTIME_PERSIST=1` each session and its default-conversation turns
//! are recorded in the voice store, where the desktop's voice history shows
//! them. Observational memory is never extracted from them.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use izwi_hooks::TenantScope;
use tracing::warn;

use super::profiles::{ProfileMode, RealtimeProfile};
use crate::state::AppState;
use crate::tenancy::RecordScope;
use crate::voice_store::{CreateVoiceSessionRequest, CreateVoiceTurnRequest};

/// Whether `IZWI_REALTIME_PERSIST` turns the history on.
pub(crate) fn enabled() -> bool {
    std::env::var("IZWI_REALTIME_PERSIST").is_ok_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// One session's record in the voice store, created with its first turn
/// on the voice profile of `owner`, the tenant whose caller opened the
/// socket.
pub(crate) struct History {
    state: AppState,
    profile: RealtimeProfile,
    system_prompt: String,
    owner: TenantScope,
    session_id: tokio::sync::Mutex<Option<String>>,
    turns: AtomicU64,
    /// Turns being written in the background; `close` waits for them.
    writes: std::sync::Mutex<tokio::task::JoinSet<()>>,
}

impl History {
    pub(crate) fn new(
        state: AppState,
        profile: RealtimeProfile,
        system_prompt: String,
        owner: TenantScope,
    ) -> Arc<Self> {
        Arc::new(Self {
            state,
            profile,
            system_prompt,
            owner,
            session_id: tokio::sync::Mutex::new(None),
            turns: AtomicU64::new(0),
            writes: std::sync::Mutex::new(tokio::task::JoinSet::new()),
        })
    }

    /// The records this history writes: its owner's.
    fn records(&self) -> RecordScope {
        RecordScope::Tenant(self.owner.clone())
    }

    fn mode(&self) -> &'static str {
        if self.profile.is_unified() {
            "unified"
        } else {
            "modular"
        }
    }

    async fn session(&self) -> anyhow::Result<String> {
        let mut session_id = self.session_id.lock().await;
        if let Some(id) = session_id.as_ref() {
            return Ok(id.clone());
        }
        let profile = self
            .state
            .voice_store
            .get_or_create_profile(&self.owner)
            .await?;
        let session = self
            .state
            .voice_store
            .create_session(
                CreateVoiceSessionRequest {
                    profile_id: profile.id,
                    mode: self.mode().to_string(),
                    system_prompt: self.system_prompt.clone(),
                },
                &self.owner,
            )
            .await?;
        *session_id = Some(session.id.clone());
        Ok(session.id)
    }

    /// Record one turn in the background: what the user said and the reply.
    /// `status` is the response's (`completed`, `cancelled`, `failed`,
    /// `incomplete`).
    pub(crate) fn record_turn(
        self: &Arc<Self>,
        user_text: Option<String>,
        assistant_text: Option<String>,
        status: &'static str,
        speaker: Option<String>,
    ) {
        let history = self.clone();
        let mut writes = self
            .writes
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        // Forget the writes that have finished.
        while writes.try_join_next().is_some() {}
        writes.spawn(async move {
            if let Err(err) = history
                .write_turn(user_text, assistant_text, status, speaker)
                .await
            {
                warn!("realtime turn not recorded: {err:#}");
            }
        });
    }

    async fn write_turn(
        &self,
        user_text: Option<String>,
        assistant_text: Option<String>,
        status: &'static str,
        speaker: Option<String>,
    ) -> anyhow::Result<()> {
        let session_id = self.session().await?;
        let seq = self.turns.fetch_add(1, Ordering::Relaxed) + 1;
        let (asr, text, tts, s2s) = match &self.profile.mode {
            ProfileMode::Modular {
                asr_model_id,
                text_model_id,
                tts_model_id,
                ..
            } => (
                Some(asr_model_id.clone()),
                Some(text_model_id.clone()),
                Some(tts_model_id.clone()),
                None,
            ),
            ProfileMode::Unified { s2s_model_id, .. } => {
                (None, None, None, Some(s2s_model_id.clone()))
            }
        };
        let records = self.records();
        let turn = self
            .state
            .voice_store
            .create_turn(
                CreateVoiceTurnRequest {
                    turn_id: None,
                    session_id,
                    utterance_id: format!("openai-{seq}"),
                    utterance_seq: seq,
                    mode: self.mode().to_string(),
                    vad_end_reason: None,
                    asr_model_id: asr,
                    text_model_id: text,
                    tts_model_id: tts,
                    s2s_model_id: s2s,
                    speaker,
                },
                &records,
            )
            .await?;
        if let Some(user_text) = user_text {
            self.state
                .voice_store
                .update_turn_transcript(turn.id.clone(), user_text, None, None, &records)
                .await?;
        }
        if assistant_text.is_some() {
            self.state
                .voice_store
                .update_turn_assistant(turn.id.clone(), assistant_text, None, &records)
                .await?;
        }
        let (status, error) = match status {
            "completed" | "incomplete" => ("ok", None),
            "cancelled" => ("interrupted", Some("cancelled".to_string())),
            _ => ("error", Some("the response failed".to_string())),
        };
        self.state
            .voice_store
            .complete_turn(turn.id, status, error, &records)
            .await?;
        Ok(())
    }

    /// End the session's record, if it has one, once the turns still being
    /// written are in it: a turn written after the close would open a
    /// session that nothing ends.
    pub(crate) async fn close(&self) {
        let mut writes = std::mem::take(
            &mut *self
                .writes
                .lock()
                .unwrap_or_else(|poison| poison.into_inner()),
        );
        while writes.join_next().await.is_some() {}
        if let Some(session_id) = self.session_id.lock().await.take() {
            if let Err(err) = self
                .state
                .voice_store
                .end_session(session_id, &self.records())
                .await
            {
                warn!("realtime voice session not closed in history: {err:#}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::openai::files::tests::TestServer;

    /// A history keeps its session and turns on the voice profile, and in
    /// the scope, of the tenant whose caller opened the socket.
    #[tokio::test]
    async fn a_history_is_kept_in_its_owners_scope() {
        let server = TestServer::new("realtime-history-scope");
        let state = &server.state;
        let acme = TenantScope::for_tenant("acme");
        let profile = super::super::profiles::resolve_profile(None).expect("default profile");
        let history = History::new(
            state.clone(),
            profile,
            "Acme instructions".to_string(),
            acme.clone(),
        );
        history
            .write_turn(
                Some("Hello".to_string()),
                Some("Hi there.".to_string()),
                "completed",
                None,
            )
            .await
            .expect("turn");
        history.close().await;

        let mine = RecordScope::Tenant(acme.clone());
        let sessions = state
            .voice_store
            .list_sessions(10, &mine)
            .await
            .expect("sessions");
        assert_eq!(sessions.len(), 1);
        let session = &sessions[0];
        assert!(session.ended_at.is_some(), "closed in its owner's scope");
        assert_eq!(session.last_assistant_text.as_deref(), Some("Hi there."));
        assert_eq!(
            session.profile_id,
            state
                .voice_store
                .get_or_create_profile(&acme)
                .await
                .expect("profile")
                .id
        );
        for other in [
            RecordScope::anonymous(),
            RecordScope::Tenant(TenantScope::for_tenant("globex")),
        ] {
            assert!(state
                .voice_store
                .list_sessions(10, &other)
                .await
                .expect("sessions")
                .is_empty());
        }
    }
}

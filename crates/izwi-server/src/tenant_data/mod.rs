//! One tenant's stored data as a whole: an admin purges it, exports it or
//! moves it to another tenant, family by family, through a
//! `tenant_operations` row a worker runs ([`worker`]); a purge fences the
//! tenant's writes while it runs ([`fence`]); and records the data
//! governance hook gives retention days expire ([`retention`]).
//!
//! A family is a stable name for a group of tables (`voices`, `chat`,
//! `jobs`, ...). Child rows (chat messages, voice turns, Studio segments)
//! carry their parent's scope and go with it, in the same transaction.

pub(crate) mod export;
pub(crate) mod fence;
pub(crate) mod retention;
pub(crate) mod worker;

#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use izwi_hooks::{DataGovernanceAction, ResourceDescriptor, ResourceKind};
use serde::{Deserialize, Serialize};

use crate::usage::PrincipalSnapshot;

/// Rows a batch of a purge, export or reassignment takes at most.
pub(crate) const TENANT_DATA_BATCH: usize = 500;

/// A family of a tenant's records. The order of the variants is the order a
/// purge works in: work that writes records is stopped and removed first,
/// records before the media and text they point at, and the counters last.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TenantFamily {
    /// `/v1/batches`, with their finished lines.
    Batches,
    /// `/v1/files`, with their bytes.
    Files,
    /// Durable jobs, with their stages and artifacts.
    Jobs,
    /// `/v1/text-to-speech`, voice designs and voice clones (not Studio's
    /// audio, which is the `studio` family's).
    SpeechHistory,
    Transcriptions,
    Diarizations,
    /// Saved voices, shared ones included.
    Voices,
    /// Voice consent recordings.
    Consents,
    /// Chat threads and their messages.
    Chat,
    /// The voice agent's profile, sessions, turns and observations, and the
    /// chat threads that hold a session's memory.
    Voice,
    /// First-run state.
    Onboarding,
    /// Studio projects with every child, their audio, and folders.
    Studio,
    /// Input text of durable jobs.
    TextAssets,
    /// Every media object of the tenant's still left: uploads, job input
    /// and output, derived audio.
    Media,
    /// Durable idempotency keys.
    Idempotency,
    /// `/v1/responses`, kept in memory on each node.
    Responses,
    /// The tenant's rows of the server's own record counters.
    QuotaUsage,
}

impl TenantFamily {
    pub const ALL: [Self; 17] = [
        Self::Batches,
        Self::Files,
        Self::Jobs,
        Self::SpeechHistory,
        Self::Transcriptions,
        Self::Diarizations,
        Self::Voices,
        Self::Consents,
        Self::Chat,
        Self::Voice,
        Self::Onboarding,
        Self::Studio,
        Self::TextAssets,
        Self::Media,
        Self::Idempotency,
        Self::Responses,
        Self::QuotaUsage,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Batches => "batches",
            Self::Files => "files",
            Self::Jobs => "jobs",
            Self::SpeechHistory => "speech_history",
            Self::Transcriptions => "transcriptions",
            Self::Diarizations => "diarizations",
            Self::Voices => "voices",
            Self::Consents => "consents",
            Self::Chat => "chat",
            Self::Voice => "voice",
            Self::Onboarding => "onboarding",
            Self::Studio => "studio",
            Self::TextAssets => "text_assets",
            Self::Media => "media",
            Self::Idempotency => "idempotency",
            Self::Responses => "responses",
            Self::QuotaUsage => "quota_usage",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|family| family.as_str() == name)
    }

    /// The `record_kind` the data governance hook sees for the family.
    pub fn record_kind(self) -> &'static str {
        match self {
            Self::Batches => "batch",
            Self::Files => "file",
            Self::Jobs => "job",
            Self::SpeechHistory => "speech",
            Self::Transcriptions => "transcription",
            Self::Diarizations => "diarization",
            Self::Voices => "saved_voice",
            Self::Consents => "voice_consent",
            Self::Chat => "chat_thread",
            Self::Voice => "voice_session",
            Self::Onboarding => "onboarding_state",
            Self::Studio => "studio_project",
            Self::TextAssets => "text_asset",
            Self::Media => "media",
            Self::Idempotency => "idempotency_key",
            Self::Responses => "response",
            Self::QuotaUsage => "quota_usage",
        }
    }

    /// The resource kind the data governance hook sees (D5): audio is a
    /// media object, voices and consents are voice profiles, the rest are
    /// data records.
    pub fn resource_kind(self) -> ResourceKind {
        match self {
            Self::Media | Self::Files | Self::SpeechHistory => ResourceKind::MediaObject,
            Self::Voices | Self::Consents => ResourceKind::VoiceProfile,
            _ => ResourceKind::DataRecord,
        }
    }

    /// Whether a reassignment moves the family. First-run state stays with
    /// its tenant: the target has its own.
    pub fn moves(self) -> bool {
        !matches!(self, Self::Onboarding)
    }
}

/// The governance resource for one family of `scope`'s records.
pub(crate) fn family_resource(
    family: TenantFamily,
    scope: &str,
    tenant_id: Option<&str>,
    operation: &str,
) -> ResourceDescriptor {
    ResourceDescriptor {
        kind: family.resource_kind(),
        id: None,
        model_id: None,
        tenant_id: tenant_id.map(str::to_string),
        attributes: [
            ("record_kind", family.record_kind()),
            ("family", family.as_str()),
            ("tenant_scope", scope),
            ("operation", operation),
        ]
        .into_iter()
        .map(|(key, value)| (key.to_string(), value.to_string()))
        .collect(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TenantOperationKind {
    Purge,
    Export,
    Reassign,
}

impl TenantOperationKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Purge => "purge",
            Self::Export => "export",
            Self::Reassign => "reassign",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "purge" => Some(Self::Purge),
            "export" => Some(Self::Export),
            "reassign" => Some(Self::Reassign),
            _ => None,
        }
    }

    /// What the data governance hook is asked before a family is touched:
    /// `Delete` for a purge, `Export` for an export, and `Write` for a
    /// reassignment, which writes the rows under another tenant.
    pub fn governance_action(self) -> DataGovernanceAction {
        match self {
            Self::Purge => DataGovernanceAction::Delete,
            Self::Export => DataGovernanceAction::Export,
            Self::Reassign => DataGovernanceAction::Write,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TenantOperationStatus {
    Queued,
    Running,
    Completed,
    /// Done, but a family was skipped (a governance denial, or work that was
    /// still running when the final pass ended).
    CompletedWithSkips,
    Failed,
    Cancelled,
}

impl TenantOperationStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::CompletedWithSkips => "completed_with_skips",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        [
            Self::Queued,
            Self::Running,
            Self::Completed,
            Self::CompletedWithSkips,
            Self::Failed,
            Self::Cancelled,
        ]
        .into_iter()
        .find(|status| status.as_str() == value)
    }

    pub fn is_terminal(self) -> bool {
        !matches!(self, Self::Queued | Self::Running)
    }
}

/// One family's progress in an operation, saved after every batch.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FamilyProgress {
    /// Rows deleted, exported or moved; what a dry run would touch.
    pub rows: u64,
    /// Media objects deleted or exported; what a dry run would delete.
    pub media: u64,
    /// Rows a reassignment left in place because the target already has a
    /// row they would collide with (a voice of the same name, an
    /// idempotency key).
    #[serde(default, skip_serializing_if = "is_zero")]
    pub conflicts: u64,
    /// Why the family was skipped: a governance denial, or work still
    /// running at the end.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub skipped: Option<String>,
    #[serde(default)]
    pub done: bool,
}

fn is_zero(value: &u64) -> bool {
    *value == 0
}

/// A stored operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TenantOperation {
    pub id: String,
    pub kind: TenantOperationKind,
    pub tenant_scope: String,
    /// A reassignment's target scope.
    pub target_scope: Option<String>,
    /// The tenant id the admin named, passed to the hooks.
    pub tenant_id: Option<String>,
    pub families: Vec<TenantFamily>,
    pub dry_run: bool,
    pub status: TenantOperationStatus,
    pub counts: BTreeMap<TenantFamily, FamilyProgress>,
    /// An export's archive: a media object key.
    pub archive_key: Option<String>,
    pub error: Option<String>,
    pub requested_by: Option<PrincipalSnapshot>,
    pub owner_node_id: Option<String>,
    pub cancel_requested: bool,
    pub created_at: i64,
    pub updated_at: i64,
    pub finished_at: Option<i64>,
    pub expires_at: Option<i64>,
}

/// What an admin asked for.
#[derive(Debug, Clone)]
pub struct NewTenantOperation {
    pub kind: TenantOperationKind,
    pub tenant_scope: String,
    pub target_scope: Option<String>,
    pub tenant_id: Option<String>,
    pub families: Vec<TenantFamily>,
    pub dry_run: bool,
    pub requested_by: Option<PrincipalSnapshot>,
}

//! `POST /v1/admin/tenant-scopes/repair`: give the records a node of an
//! earlier release left in `anonymous` the tenant they already name.

use axum::{
    extract::{Extension, State},
    Json,
};
use serde::Serialize;

use crate::api::request_context::RequestContext;
use crate::db::migrator::RecordTenantScopeRepair;
use crate::error::ApiError;
use crate::state::AppState;

#[derive(Debug, Serialize)]
pub struct TenantScopeRepairResponse {
    /// Rows moved out of `anonymous`, by table; `0` for a table with none.
    pub repaired: RecordTenantScopeRepair,
}

/// Re-run migration 21's backfill for the rows still in `anonymous`: durable
/// jobs take the tenant their request names, artifacts the tenant in their
/// metadata, and the speech records, transcriptions, text and input media a
/// durable job wrote take that job's. Idempotent. Only an admin may run it;
/// anyone else gets `403`.
pub async fn repair_tenant_scopes(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
) -> Result<Json<TenantScopeRepairResponse>, ApiError> {
    if !ctx.is_admin() {
        return Err(ApiError::forbidden(
            "Only an admin can repair record tenant scopes.",
        ));
    }
    let repaired = state
        .batch_runtime_store
        .repair_record_tenant_scopes()
        .await
        .map_err(|err| crate::error::store_api_error(err, "Tenant scope repair failed"))?;
    Ok(Json(TenantScopeRepairResponse { repaired }))
}

#[cfg(test)]
mod tests {
    use axum::http::{Method, StatusCode};
    use izwi_core::audio::{AudioEncoder, AudioFormat};
    use izwi_hooks::TenantScope;
    use serde_json::json;

    use crate::api::jobs::tenancy_tests::{as_an_older_node_wrote_it, execute, stored_scope};
    use crate::api::openai::files::tests::{json as read_json, TestServer};
    use crate::batch_runtime::store::NewRuntimeJob;
    use crate::batch_runtime::types::{RuntimeJobKind, RuntimeJobStatus};
    use crate::speech_history_store::{
        NewSpeechHistoryRecord, SpeechHistoryProcessingStatus, SpeechRouteKind,
    };
    use crate::tenancy::RecordScope;

    const REPAIR: &str = "/v1/admin/tenant-scopes/repair";

    fn wav() -> Vec<u8> {
        AudioEncoder::new(16_000, 1)
            .encode(&[0.0; 1_600], AudioFormat::Wav)
            .expect("wav")
    }

    /// A record and job an older node wrote for tenant a sit in
    /// `anonymous`, so a lists neither. The repair (admin only) moves both
    /// to a, says how many rows it moved, and moves nothing the second time.
    #[tokio::test]
    async fn the_repair_route_places_what_an_older_node_wrote() {
        let server = TestServer::new("tenant-scope-repair");
        let a = TenantScope::for_tenant("a");
        let record = server
            .state
            .speech_history_store
            .create_record(
                NewSpeechHistoryRecord {
                    stop_reason: None,
                    route_kind: SpeechRouteKind::TextToSpeech,
                    processing_status: SpeechHistoryProcessingStatus::Ready,
                    processing_error: None,
                    model_id: Some("Kokoro-82M".to_string()),
                    speaker: None,
                    language: None,
                    saved_voice_id: None,
                    speed: None,
                    input_text: "a's words".to_string(),
                    voice_description: None,
                    reference_text: None,
                    generation_time_ms: 10.0,
                    audio_duration_secs: Some(0.1),
                    rtf: Some(0.1),
                    tokens_generated: Some(3),
                    audio_mime_type: "audio/wav".to_string(),
                    audio_filename: None,
                    audio_bytes: wav(),
                    take: Default::default(),
                },
                &TenantScope::anonymous(),
            )
            .await
            .expect("speech record");
        let job = server
            .state
            .batch_runtime_store
            .create_job(NewRuntimeJob {
                job_kind: RuntimeJobKind::TtsSpeech,
                status: RuntimeJobStatus::Completed,
                priority: 0,
                model_id: Some("Kokoro-82M".to_string()),
                capability: Some("tts".to_string()),
                route_record_kind: Some("text_to_speech".to_string()),
                route_record_id: Some(record.id.clone()),
                input_media_asset_id: None,
                input_text_asset_id: None,
                request_json: json!({"tenant_key": a.key()}),
                model_snapshot_json: json!({}),
                retry_policy_json: json!({}),
                max_attempts: 1,
                idempotency_key: None,
                correlation_id: None,
            })
            .await
            .expect("runtime job");
        as_an_older_node_wrote_it(&server, &job.id).await;
        let record_path = format!("/v1/text-to-speech/{}", record.id);
        assert_eq!(
            server.call(Method::GET, &record_path, "a").await.status(),
            StatusCode::NOT_FOUND,
            "the older node left a's record with the local principal"
        );

        for tenant in ["a", "b"] {
            let response = server.call(Method::POST, REPAIR, tenant).await;
            assert_eq!(response.status(), StatusCode::FORBIDDEN, "{tenant}");
        }
        assert_eq!(stored_scope(&server, &job.id).await, "anonymous");

        let response = server.call(Method::POST, REPAIR, "anonymous").await;
        assert_eq!(response.status(), StatusCode::OK);
        let repaired = read_json(response).await["repaired"].clone();
        assert_eq!(repaired["runtime_jobs"], 1, "{repaired}");
        assert_eq!(repaired["speech_history_records"], 1, "{repaired}");
        assert_eq!(repaired["transcription_records"], 0, "{repaired}");
        assert_eq!(stored_scope(&server, &job.id).await, a.as_str());
        let stored = server
            .state
            .speech_history_store
            .get_record(
                SpeechRouteKind::TextToSpeech,
                record.id.clone(),
                &RecordScope::Tenant(a.clone()),
            )
            .await
            .unwrap();
        assert!(stored.is_some(), "the record is a's now");
        assert_eq!(
            server.call(Method::GET, &record_path, "a").await.status(),
            StatusCode::OK
        );

        let response = server.call(Method::POST, REPAIR, "anonymous").await;
        assert_eq!(response.status(), StatusCode::OK);
        let again = read_json(response).await["repaired"].clone();
        assert!(
            again.as_object().unwrap().values().all(|moved| moved == 0),
            "{again}"
        );

        // A row that names no tenant stays the local principal's.
        execute(
            &server,
            "UPDATE runtime_jobs SET request_json = '{}', admission_tenant = NULL, \
             tenant_scope = 'anonymous' WHERE id = ?1",
            vec![job.id.clone().into()],
        )
        .await;
        server.call(Method::POST, REPAIR, "anonymous").await;
        assert_eq!(stored_scope(&server, &job.id).await, "anonymous");
    }
}

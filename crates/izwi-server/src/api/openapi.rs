//! OpenAPI document served by the local API server.

use axum::Json;
use serde::Serialize;
use serde_json::{json, Map, Value};
use utoipa::{OpenApi, ToSchema};

use crate::api::admin::models::{
    AdminModelActionResponse, AdminModelBatchCapabilities, AdminModelDownloadProgressEvent,
    AdminModelInfo, AdminModelRouteCapabilities, AdminModelsResponse, AdminRemovedModelInfo,
    AdminSpeechModelCapabilities, AdminStorageResponse,
};
use crate::api::openai::audio::align::{
    AlignmentJsonRequest, AlignmentMultipartRequest, AlignmentResponse, AlignmentWord,
    VerboseAlignmentResponse,
};

#[derive(OpenApi)]
#[openapi(
    info(
        title = "Izwi API",
        version = env!("CARGO_PKG_VERSION"),
        description = "Local HTTP API for the Izwi runtime, OpenAI-compatible endpoints, and first-party workflow surfaces."
    ),
    servers(
        (url = "/", description = "Local Izwi server")
    ),
    paths(
        livez,
        readyz,
        list_models,
        get_model,
        create_chat_completion,
        create_speech,
        create_transcription,
        create_alignment,
        create_response,
        get_response,
        delete_response,
        cancel_response,
        list_response_input_items,
    ),
    components(schemas(
        ApiErrorBody,
        ApiErrorEnvelope,
        AdminModelActionResponse,
        AdminModelBatchCapabilities,
        AdminModelDownloadProgressEvent,
        AdminModelInfo,
        AdminModelRouteCapabilities,
        AdminModelsResponse,
        AdminRemovedModelInfo,
        AdminSpeechModelCapabilities,
        AdminStorageResponse,
        AlignmentJsonRequest,
        AlignmentMultipartRequest,
        AlignmentResponse,
        AlignmentWord,
        ChatCompletionChoice,
        ChatCompletionChunk,
        ChatCompletionDelta,
        ChatCompletionMessage,
        ChatCompletionRequest,
        ChatCompletionResponse,
        ChatTiming,
        ChatCompletionStreamOptions,
        ChatReasoningEffort,
        ChatTemplateKwargs,
        CursorPagination,
        CursorPaginationQuery,
        LiveResponse,
        OpenAiModel,
        OpenAiModelsResponse,
        ProbeCheck,
        ReadyResponse,
        RuntimeQueueClass,
        RuntimeQueueDepth,
        RuntimeQueueHealthSnapshot,
        MediaIngestLaneSnapshot,
        RealtimeSessionAdmissionSnapshot,
        RequestAdmissionClassSnapshot,
        RequestAdmissionSnapshot,
        ResponseDeletedObject,
        ResponseInputItemsList,
        ResponseObject,
        ResponsesCreateRequest,
        ServerSentEvent,
        SpeechRequest,
        SpeechStreamEvent,
        TranscriptionJsonRequest,
        TranscriptionMultipartRequest,
        TranscriptionResponse,
        TranscriptionTimestampSegment,
        TranscriptionTimestampWord,
        Usage,
        VerboseAlignmentResponse,
        VerboseTranscriptionResponse,
    )),
    tags(
        (name = "Runtime", description = "Runtime health, readiness, and operational probes"),
        (name = "OpenAI Compatible", description = "OpenAI-compatible API surface, including preview compatibility routes"),
        (name = "Admin", description = "Local administrative API surface")
    )
)]
pub struct IzwiOpenApi;

pub async fn openapi_json() -> Json<Value> {
    Json(document())
}

pub fn document() -> Value {
    let mut doc = serde_json::to_value(IzwiOpenApi::openapi())
        .expect("generated OpenAPI document should serialize");
    add_scalar_navigation_paths(&mut doc);
    doc
}

fn add_scalar_navigation_paths(doc: &mut Value) {
    // Utoipa owns rich schemas for the stable contract. These lightweight path
    // items keep Scalar navigation in sync with preview routes documented in
    // docs/user/api.md while those contracts continue to mature.
    add_tag(
        doc,
        "Speech to Text",
        "Preview persisted transcription workflows",
    );
    add_tag(doc, "Jobs", "Durable batch runtime job management");
    add_tag(
        doc,
        "Diarization",
        "Preview speaker diarization and speaker-labeling workflows",
    );
    add_tag(
        doc,
        "Text to Speech",
        "Preview persisted speech generation and saved voice workflows",
    );
    add_tag(doc, "Studio", "Preview Studio project workflow APIs");
    add_tag(doc, "Chat", "Preview chat thread and agent session APIs");
    add_tag(
        doc,
        "Voice",
        "Preview voice profile, memory, and session APIs",
    );
    add_tag(doc, "Media", "Preview local media serving APIs");
    add_tag(
        doc,
        "Preferences",
        "Preview onboarding and user preference APIs",
    );
    add_tag(doc, "Realtime", "Preview WebSocket realtime APIs");
    add_tag(
        doc,
        "Reference",
        "Local API reference and OpenAPI document routes",
    );

    let paths = doc
        .get_mut("paths")
        .and_then(Value::as_object_mut)
        .expect("OpenAPI document should contain a paths object");

    add_operation(
        paths,
        "/docs",
        "get",
        "Reference",
        "Get API reference",
        "Open the local Scalar API reference UI.",
        ok_response(),
    );
    add_operation(
        paths,
        "/docs/scalar.js",
        "get",
        "Reference",
        "Get Scalar JavaScript",
        "Fetch the bundled Scalar API reference JavaScript asset.",
        ok_response(),
    );
    add_operation(
        paths,
        "/openapi.json",
        "get",
        "Reference",
        "Get OpenAPI document",
        "Fetch the generated OpenAPI document for the local server.",
        ok_response(),
    );

    add_operation(
        paths,
        "/v1/live",
        "get",
        "Runtime",
        "Check liveness",
        "Server process is alive.",
        ok_response(),
    );
    add_operation(
        paths,
        "/v1/ready",
        "get",
        "Runtime",
        "Check readiness",
        "Server readiness probe under the versioned namespace.",
        response_with_statuses(&[("200", "Ready"), ("503", "Alive but not ready")]),
    );
    add_operation(
        paths,
        "/v1/health",
        "get",
        "Runtime",
        "Get health details",
        "Rich backend, device, dtype, CUDA, and fused-attention status used by izwi status.",
        ok_response(),
    );
    add_operation(
        paths,
        "/v1/metrics",
        "get",
        "Runtime",
        "Get metrics",
        "JSON runtime telemetry snapshot.",
        ok_response(),
    );
    add_operation(
        paths,
        "/v1/metrics/batch-runtime",
        "get",
        "Runtime",
        "Get batch runtime metrics",
        "Batch job status, queue depth, stage status, and local worker health.",
        ok_response(),
    );
    add_operation(
        paths,
        "/v1/metrics/prometheus",
        "get",
        "Runtime",
        "Get Prometheus metrics",
        "Runtime telemetry in Prometheus text format.",
        ok_response(),
    );
    add_operation(
        paths,
        "/v1/jobs/{job_id}",
        "get",
        "Jobs",
        "Get runtime job",
        "Fetch a durable runtime job trace with stages and artifacts.",
        ok_response(),
    );
    add_operation(
        paths,
        "/v1/jobs/{job_id}/cancel",
        "post",
        "Jobs",
        "Cancel runtime job",
        "Cancel a queued or running durable runtime job.",
        response_with_statuses(&[
            ("200", "Runtime job cancelled"),
            ("400", "Job is not cancellable"),
            ("404", "Job not found"),
        ]),
    );
    add_operation(
        paths,
        "/v1/jobs/{job_id}/retry",
        "post",
        "Jobs",
        "Rerun runtime job",
        "Requeue failed, cancelled, or expired runtime job stages.",
        response_with_statuses(&[
            ("200", "Runtime job retried"),
            ("400", "Job is not retryable"),
            ("404", "Job not found"),
        ]),
    );
    add_operation(
        paths,
        "/v1/jobs/{job_id}/artifacts",
        "get",
        "Jobs",
        "List runtime job artifacts",
        "List durable artifacts produced or consumed by a runtime job.",
        ok_response(),
    );
    add_operation(
        paths,
        "/internal/health",
        "get",
        "Runtime",
        "Get internal health details",
        "Compatibility alias for rich runtime health.",
        ok_response(),
    );
    add_operation(
        paths,
        "/internal/live",
        "get",
        "Runtime",
        "Check internal liveness",
        "Compatibility alias for liveness.",
        ok_response(),
    );
    add_operation(
        paths,
        "/internal/ready",
        "get",
        "Runtime",
        "Check internal readiness",
        "Compatibility alias for readiness.",
        response_with_statuses(&[("200", "Ready"), ("503", "Alive but not ready")]),
    );
    add_operation(
        paths,
        "/internal/metrics/batch-runtime",
        "get",
        "Runtime",
        "Get internal batch runtime metrics",
        "Compatibility alias for batch job status, queue depth, stage status, and local worker health.",
        ok_response(),
    );
    add_operation(
        paths,
        "/internal/metrics",
        "get",
        "Runtime",
        "Get internal metrics",
        "Compatibility alias for JSON runtime telemetry.",
        ok_response(),
    );
    add_operation(
        paths,
        "/internal/metrics/prometheus",
        "get",
        "Runtime",
        "Get internal Prometheus metrics",
        "Compatibility alias for Prometheus runtime telemetry.",
        ok_response(),
    );

    add_operation(
        paths,
        "/v1/admin/models",
        "get",
        "Admin",
        "List model variants",
        "List all known enabled model variants, local status, modalities, and route capabilities.",
        json_schema_response(
            "AdminModelsResponse",
            "Model variants with local lifecycle state and voice-app capabilities",
        ),
    );
    add_operation_with_params(
        paths,
        "/v1/admin/models/{variant}",
        "get",
        "Admin",
        "Get model variant",
        "Fetch one model variant's local lifecycle state and voice-app capabilities.",
        &[("variant", "Model variant identifier")],
        json_schema_response(
            "AdminModelInfo",
            "Model lifecycle state and voice-app capabilities",
        ),
    );
    add_operation_with_params(
        paths,
        "/v1/admin/models/{variant}",
        "delete",
        "Admin",
        "Delete model variant",
        "Unload and delete local model files for a variant.",
        &[("variant", "Model variant identifier")],
        json_schema_response("AdminModelActionResponse", "Model delete result"),
    );
    add_operation_with_params(
        paths,
        "/v1/admin/models/{variant}/download",
        "post",
        "Admin",
        "Start model download",
        "Start a model download in the background.",
        &[("variant", "Model variant identifier")],
        json_schema_response("AdminModelActionResponse", "Model download start result"),
    );
    add_operation_with_params(
        paths,
        "/v1/admin/models/{variant}/download/progress",
        "get",
        "Admin",
        "Stream download progress",
        "Server-sent model download progress events.",
        &[("variant", "Model variant identifier")],
        event_stream_schema_response(
            "AdminModelDownloadProgressEvent",
            "Server-sent model download progress events",
        ),
    );
    add_operation_with_params(
        paths,
        "/v1/admin/models/{variant}/download/cancel",
        "post",
        "Admin",
        "Cancel model download",
        "Cancel an active model download.",
        &[("variant", "Model variant identifier")],
        json_schema_response("AdminModelActionResponse", "Model download cancel result"),
    );
    add_operation_with_params(
        paths,
        "/v1/admin/models/{variant}/load",
        "post",
        "Admin",
        "Load model",
        "Load model weights into runtime memory. The model stays loaded until it is unloaded; with `?pin=false` it stays loaded while idle, but a load that needs its room evicts it.",
        &[("variant", "Model variant identifier")],
        json_schema_response("AdminModelActionResponse", "Model load result"),
    );
    add_operation_with_params(
        paths,
        "/v1/admin/models/{variant}/unload",
        "post",
        "Admin",
        "Unload model",
        "Unload model weights from runtime memory.",
        &[("variant", "Model variant identifier")],
        json_schema_response("AdminModelActionResponse", "Model unload result"),
    );
    add_operation_with_params(
        paths,
        "/v1/admin/models/{variant}/pin",
        "post",
        "Admin",
        "Pin model",
        "Keep a loaded model loaded until it is unloaded: other loads cannot evict it. 409 when it is not loaded.",
        &[("variant", "Model variant identifier")],
        json_schema_response("AdminModelActionResponse", "Model pin result"),
    );
    add_operation_with_params(
        paths,
        "/v1/admin/models/{variant}/unpin",
        "post",
        "Admin",
        "Unpin model",
        "Let other loads evict a loaded model when they need its room. 409 when it is not loaded.",
        &[("variant", "Model variant identifier")],
        json_schema_response("AdminModelActionResponse", "Model unpin result"),
    );
    add_operation(
        paths,
        "/v1/admin/storage",
        "get",
        "Admin",
        "Get model storage",
        "Where models are stored, the free and total space of that volume, and the disk downloaded models use.",
        json_schema_response("AdminStorageResponse", "Model storage"),
    );
    add_operation(
        paths,
        "/v1/admin/tenant-scopes/repair",
        "post",
        "Admin",
        "Repair record tenant scopes",
        "Give the records still in the `anonymous` scope the tenant they already name, as migration 21 did: durable jobs take the tenant their request names, artifacts the tenant in their metadata, and the speech records, transcriptions, text and input media a durable job wrote take that job's. For rows a node of an earlier release wrote to a shared database. Idempotent; answers `{\"repaired\": {table: rows}}`. Admin only (`403` otherwise).",
        response_with_statuses(&[
            ("200", "Rows moved out of `anonymous`, by table"),
            ("403", "The caller is not an admin"),
            ("500", "Server error"),
        ]),
    );
    for (action, summary, description) in [
        (
            "purge",
            "Delete tenant data",
            "Queue a purge of the tenant's records, family by family: its running work is cancelled, media goes before the records that name it, and a final pass catches late writes. While it runs the tenant's writes answer `409`. Body (optional): `{dry_run, families, tenant_id}`. Answers `202` with the operation. Admin only (`403` otherwise).",
        ),
        (
            "export",
            "Create tenant export",
            "Queue an export of the tenant's records and media to a `tar.gz` archive (`manifest.json`, `<family>.jsonl`, `media/<key>`), kept for `IZWI_TENANT_EXPORT_RETENTION_HOURS`. Body (optional): `{families, tenant_id}`. Answers `202` with the operation. Admin only (`403` otherwise).",
        ),
        (
            "reassign",
            "Start tenant reassignment",
            "Queue a move of the tenant's records to `to_tenant_scope` (records stored before tenants, in `anonymous`, to their tenant); records that would collide with the target's stay and count as conflicts. Body: `{to_tenant_scope, families, dry_run}`. Answers `202` with the operation. Admin only (`403` otherwise).",
        ),
    ] {
        add_operation_with_params(
            paths,
            &format!("/v1/admin/tenants/{{tenant_scope}}/{action}"),
            "post",
            "Admin",
            summary,
            description,
            &[("tenant_scope", "The tenant's stored scope: `anonymous` or a 64-character hex digest")],
            response_with_statuses(&[
                ("202", "The queued operation"),
                ("400", "Not a scope, an unknown family, or a tenant id that names another scope"),
                ("403", "The caller is not an admin"),
            ]),
        );
    }
    add_operation_with_params(
        paths,
        "/v1/admin/tenant-operations/{id}",
        "get",
        "Admin",
        "Get tenant operation",
        "A purge, export or reassignment and each family's progress: rows and media deleted, exported or moved, conflicts, and why a family was skipped. Admin only (`403` otherwise).",
        &[("id", "Tenant operation identifier")],
        response_with_statuses(&[
            ("200", "The operation"),
            ("403", "The caller is not an admin"),
            ("404", "No such operation"),
        ]),
    );
    add_operation_with_params(
        paths,
        "/v1/admin/tenant-operations/{id}/archive",
        "get",
        "Admin",
        "Download tenant export",
        "A finished export's archive (`application/gzip`). Admin only (`403` otherwise).",
        &[("id", "Tenant operation identifier")],
        response_with_statuses(&[
            ("200", "The archive"),
            ("403", "The caller is not an admin"),
            ("404", "No such operation, or it has no archive"),
            ("409", "The export is not finished yet"),
        ]),
    );
    add_operation_with_params(
        paths,
        "/v1/admin/tenant-operations/{id}/cancel",
        "post",
        "Admin",
        "Cancel tenant operation",
        "A queued operation ends at once; a running one stops after its current batch. Admin only (`403` otherwise).",
        &[("id", "Tenant operation identifier")],
        response_with_statuses(&[
            ("200", "The operation"),
            ("403", "The caller is not an admin"),
            ("404", "No such operation"),
        ]),
    );

    add_collection(
        paths,
        "/v1/speech-to-text/jobs",
        "Speech to Text",
        "speech-to-text jobs",
        "speech-to-text job",
        "List or create canonical saved transcription and diarization jobs.",
    );
    add_speech_text_jobs_create_request_body(paths);
    add_get_patch_put_delete_member(
        paths,
        "/v1/speech-to-text/jobs/{record_id}",
        "Speech to Text",
        "speech-to-text job",
        "Fetch, update, or delete a canonical saved speech-text job.",
        &[("record_id", "Speech-text job identifier")],
    );
    add_operation_with_params(
        paths,
        "/v1/speech-to-text/jobs/{record_id}/audio",
        "get",
        "Speech to Text",
        "Download speech-to-text job audio",
        "Fetch stored source audio for a speech-text job.",
        &[("record_id", "Speech-text job identifier")],
        binary_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/speech-to-text/jobs/{record_id}/reruns",
        "post",
        "Speech to Text",
        "Rerun speech-to-text job",
        "Re-run diarization from stored source audio.",
        &[("record_id", "Speech-text job identifier")],
        preview_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/speech-to-text/jobs/{record_id}/cancel",
        "post",
        "Speech to Text",
        "Cancel speech-to-text job",
        "Cancel an in-flight diarization job.",
        &[("record_id", "Speech-text job identifier")],
        preview_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/speech-to-text/jobs/{record_id}/summary/regenerate",
        "post",
        "Speech to Text",
        "Regenerate speech-to-text summary",
        "Regenerate a transcription or diarization summary.",
        &[("record_id", "Speech-text job identifier")],
        preview_response(),
    );

    add_collection(
        paths,
        "/v1/diarizations",
        "Diarization",
        "diarization records",
        "diarization record",
        "List or create saved diarization records.",
    );
    add_get_patch_put_delete_member(
        paths,
        "/v1/diarizations/{record_id}",
        "Diarization",
        "diarization record",
        "Fetch, update, or delete a saved diarization record. A record's `warnings` list the degraded pipeline steps behind it (an aligner that could not be used, word timings repaired from speaker turns, a truncated ASR decode).",
        &[("record_id", "Diarization record identifier")],
    );
    add_operation_with_params(
        paths,
        "/v1/diarizations/{record_id}/audio",
        "get",
        "Diarization",
        "Download diarization audio",
        "Fetch stored diarization source audio.",
        &[("record_id", "Diarization record identifier")],
        binary_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/diarizations/{record_id}/reruns",
        "post",
        "Diarization",
        "Rerun diarization record",
        "Re-run diarization from a saved record.",
        &[("record_id", "Diarization record identifier")],
        preview_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/diarizations/{record_id}/cancel",
        "post",
        "Diarization",
        "Cancel diarization record",
        "Cancel an in-flight diarization record.",
        &[("record_id", "Diarization record identifier")],
        preview_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/diarizations/{record_id}/summary/regenerate",
        "post",
        "Diarization",
        "Regenerate diarization summary",
        "Regenerate a diarization summary.",
        &[("record_id", "Diarization record identifier")],
        preview_response(),
    );

    add_speech_history_family(paths, "/v1/text-to-speech", "text-to-speech records");
    add_speech_history_family(paths, "/v1/voice-designs", "voice design records");
    add_speech_history_family(paths, "/v1/voice-clones", "voice clone records");
    add_collection(
        paths,
        "/v1/voices",
        "Text to Speech",
        "saved voices",
        "saved voice",
        "List or create reusable saved voice references.",
    );
    add_get_delete_member(
        paths,
        "/v1/voices/{voice_id}",
        "Text to Speech",
        "saved voice",
        "Fetch or delete saved voice metadata.",
        &[("voice_id", "Saved voice identifier")],
    );
    add_operation_with_params(
        paths,
        "/v1/voices/{voice_id}/audio",
        "get",
        "Text to Speech",
        "Download saved voice audio",
        "Fetch saved voice reference audio.",
        &[("voice_id", "Saved voice identifier")],
        binary_response(),
    );

    add_collection(
        paths,
        "/v1/studio/folders",
        "Studio",
        "Studio folders",
        "Studio folder",
        "List or create Studio project folders.",
    );
    add_collection(
        paths,
        "/v1/studio/projects",
        "Studio",
        "Studio projects",
        "Studio project",
        "List or create Studio projects.",
    );
    add_get_patch_delete_member(
        paths,
        "/v1/studio/projects/{project_id}",
        "Studio",
        "Studio project",
        "Fetch, update, or delete a Studio project.",
        &[("project_id", "Studio project identifier")],
    );
    add_operation_with_params(
        paths,
        "/v1/studio/projects/{project_id}/audio",
        "get",
        "Studio",
        "Download Studio project audio",
        "Fetch combined or selected Studio project audio.",
        &[("project_id", "Studio project identifier")],
        binary_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/studio/projects/{project_id}/meta",
        "get",
        "Studio",
        "Get Studio project metadata",
        "Fetch Studio project metadata.",
        &[("project_id", "Studio project identifier")],
        preview_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/studio/projects/{project_id}/meta",
        "patch",
        "Studio",
        "Update Studio project metadata",
        "Create or update Studio project metadata.",
        &[("project_id", "Studio project identifier")],
        preview_response(),
    );
    add_collection_with_params(
        paths,
        "/v1/studio/projects/{project_id}/pronunciations",
        "Studio",
        "Studio pronunciations",
        "Studio pronunciation",
        "List or create pronunciation overrides.",
        &[("project_id", "Studio project identifier")],
    );
    add_operation_with_params(
        paths,
        "/v1/studio/projects/{project_id}/pronunciations/{pronunciation_id}",
        "delete",
        "Studio",
        "Delete Studio pronunciation",
        "Delete a pronunciation override.",
        &[
            ("project_id", "Studio project identifier"),
            ("pronunciation_id", "Pronunciation identifier"),
        ],
        preview_response(),
    );
    add_collection_with_params(
        paths,
        "/v1/studio/projects/{project_id}/snapshots",
        "Studio",
        "Studio snapshots",
        "Studio snapshot",
        "List or create project snapshots.",
        &[("project_id", "Studio project identifier")],
    );
    add_operation_with_params(
        paths,
        "/v1/studio/projects/{project_id}/snapshots/{snapshot_id}/restore",
        "post",
        "Studio",
        "Restore Studio snapshot",
        "Restore a project from a snapshot.",
        &[
            ("project_id", "Studio project identifier"),
            ("snapshot_id", "Snapshot identifier"),
        ],
        preview_response(),
    );
    add_collection_with_params(
        paths,
        "/v1/studio/projects/{project_id}/render-jobs",
        "Studio",
        "Studio render jobs",
        "Studio render job",
        "List render jobs, or queue segments for the render worker (all that need it by default).",
        &[("project_id", "Studio project identifier")],
    );
    add_operation_with_params(
        paths,
        "/v1/studio/projects/{project_id}/render-jobs/{job_id}",
        "patch",
        "Studio",
        "Cancel Studio render job",
        "Cancel a queued or running render job; the server sets every other status.",
        &[
            ("project_id", "Studio project identifier"),
            ("job_id", "Render job identifier"),
        ],
        preview_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/studio/projects/{project_id}/segments",
        "post",
        "Studio",
        "Create Studio segment",
        "Create a Studio project segment.",
        &[("project_id", "Studio project identifier")],
        preview_response(),
    );
    add_get_patch_delete_member(
        paths,
        "/v1/studio/projects/{project_id}/segments/{segment_id}",
        "Studio",
        "Studio segment",
        "Fetch, update, or delete a Studio project segment.",
        &[
            ("project_id", "Studio project identifier"),
            ("segment_id", "Segment identifier"),
        ],
    );
    add_operation_with_params(
        paths,
        "/v1/studio/projects/{project_id}/segments/{segment_id}/split",
        "post",
        "Studio",
        "Split Studio segment",
        "Split a Studio project segment.",
        &[
            ("project_id", "Studio project identifier"),
            ("segment_id", "Segment identifier"),
        ],
        preview_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/studio/projects/{project_id}/segments/{segment_id}/merge-next",
        "post",
        "Studio",
        "Merge Studio segment",
        "Merge a Studio project segment with the next segment.",
        &[
            ("project_id", "Studio project identifier"),
            ("segment_id", "Segment identifier"),
        ],
        preview_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/studio/projects/{project_id}/segments/reorder",
        "patch",
        "Studio",
        "Reorder Studio segments",
        "Reorder Studio project segments.",
        &[("project_id", "Studio project identifier")],
        preview_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/studio/projects/{project_id}/segments/bulk-delete",
        "post",
        "Studio",
        "Delete Studio segments in bulk",
        "Bulk delete Studio project segments.",
        &[("project_id", "Studio project identifier")],
        preview_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/studio/projects/{project_id}/segments/{segment_id}/render",
        "post",
        "Studio",
        "Render Studio segment",
        "Queue a Studio project segment for the render worker, rendered or not.",
        &[
            ("project_id", "Studio project identifier"),
            ("segment_id", "Segment identifier"),
        ],
        preview_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/studio/projects/{project_id}/segments/{segment_id}/audio",
        "get",
        "Studio",
        "Download Studio segment audio",
        "Fetch the audio of one rendered Studio segment.",
        &[
            ("project_id", "Studio project identifier"),
            ("segment_id", "Segment identifier"),
        ],
        binary_response(),
    );

    add_collection(
        paths,
        "/v1/chat/threads",
        "Chat",
        "chat threads",
        "chat thread",
        "List or create durable local chat threads.",
    );
    add_get_patch_delete_member(
        paths,
        "/v1/chat/threads/{thread_id}",
        "Chat",
        "chat thread",
        "Fetch, update, or delete a chat thread.",
        &[("thread_id", "Chat thread identifier")],
    );
    add_operation_with_params(
        paths,
        "/v1/chat/threads/{thread_id}/title",
        "post",
        "Chat",
        "Create chat thread title",
        "Title a thread still called \"New chat\" from its first exchange, with thinking off, and return the thread. A thread with a title keeps it. Body: optional `model`, the model that answered.",
        &[("thread_id", "Chat thread identifier")],
        preview_response(),
    );
    add_collection_with_params(
        paths,
        "/v1/chat/threads/{thread_id}/messages",
        "Chat",
        "chat messages",
        "chat message",
        "List messages or send a new user message.",
        &[("thread_id", "Chat thread identifier")],
    );
    let chat_message_params = [
        ("thread_id", "Chat thread identifier"),
        ("message_id", "Chat message identifier"),
    ];
    add_operation_with_params(
        paths,
        "/v1/chat/threads/{thread_id}/messages/{message_id}",
        "patch",
        "Chat",
        "Update chat message",
        "Replace one of your messages and every message after it, then generate a new reply.",
        &chat_message_params,
        preview_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/chat/threads/{thread_id}/messages/{message_id}",
        "delete",
        "Chat",
        "Delete chat message",
        "Delete one message from a chat thread.",
        &chat_message_params,
        preview_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/chat/threads/{thread_id}/messages/{message_id}/regenerate",
        "post",
        "Chat",
        "Regenerate chat reply",
        "Replace a reply with a new one generated from the history before it, optionally with another model.",
        &chat_message_params,
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/voice/profile",
        "get",
        "Voice",
        "Get voice profile",
        "Fetch the caller's voice profile settings (each tenant has its own profile).",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/voice/profile",
        "patch",
        "Voice",
        "Update voice profile",
        "Update the caller's voice profile settings.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/voice/tool-servers",
        "get",
        "Voice",
        "List configured tool servers",
        "List the MCP servers set up in this server's MCP servers file: each one's label and transport. A voice or Realtime session uses one by naming its label.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/voice/observations",
        "get",
        "Voice",
        "List voice observations",
        "List what the caller's voice profile remembers.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/voice/observations",
        "delete",
        "Voice",
        "Clear voice observations",
        "Clear what the caller's voice profile remembers.",
        preview_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/voice/observations/{observation_id}",
        "delete",
        "Voice",
        "Delete voice observation",
        "Delete one voice memory observation.",
        &[("observation_id", "Voice observation identifier")],
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/voice/sessions",
        "get",
        "Voice",
        "List voice sessions",
        "List the caller's own persisted voice sessions. Another tenant's session id answers 404 on every session route; an admin reaches any by id.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/voice/sessions",
        "post",
        "Voice",
        "Create voice session",
        "Create a persisted voice session shell for external applications.",
        preview_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/voice/sessions/{session_id}",
        "get",
        "Voice",
        "Get voice session",
        "Fetch one persisted voice session.",
        &[("session_id", "Voice session identifier")],
        preview_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/voice/sessions/{session_id}",
        "patch",
        "Voice",
        "Update voice session",
        "Update voice session metadata such as the prompt or ended state.",
        &[("session_id", "Voice session identifier")],
        preview_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/voice/sessions/{session_id}",
        "delete",
        "Voice",
        "Delete voice session",
        "Delete a persisted voice session and its turns.",
        &[("session_id", "Voice session identifier")],
        preview_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/voice/sessions/{session_id}/turns",
        "get",
        "Voice",
        "List voice session turns",
        "List turns for one persisted voice session.",
        &[("session_id", "Voice session identifier")],
        preview_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/voice/sessions/{session_id}/end",
        "post",
        "Voice",
        "Update voice session end state",
        "Mark a persisted voice session ended.",
        &[("session_id", "Voice session identifier")],
        preview_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/voice/sessions/{session_id}/export",
        "get",
        "Voice",
        "Download voice session export",
        "Export a persisted voice session as JSON or text transcript.",
        &[("session_id", "Voice session identifier")],
        preview_response(),
    );

    add_operation(
        paths,
        "/v1/media",
        "get",
        "Media",
        "List media",
        "List the caller's own media uploads. An admin lists every object under the local media root instead; provider-backed storage returns 501 to an admin.",
        media_list_response(),
    );
    add_operation(
        paths,
        "/v1/media",
        "post",
        "Media",
        "Create media",
        "Upload a base64 media object for local app workflows.",
        preview_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/media/{path}",
        "get",
        "Media",
        "Download media",
        "Fetch persisted media by catch-all relative path. The path may contain slashes. A caller reaches only its own uploads (404 otherwise); an admin reaches any path.",
        &[(
            "path",
            "Catch-all relative media path, including nested segments",
        )],
        binary_response(),
    );
    add_operation_with_params(
        paths,
        "/v1/media/{path}",
        "delete",
        "Media",
        "Delete media",
        "Delete a persisted media object by catch-all relative path. A caller deletes only its own uploads (404 otherwise); an admin deletes any path.",
        &[(
            "path",
            "Catch-all relative media path, including nested segments",
        )],
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/onboarding",
        "get",
        "Preferences",
        "Get onboarding state",
        "Fetch the caller's first-run onboarding state, with the install's analytics choice.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/onboarding/complete",
        "post",
        "Preferences",
        "Complete onboarding",
        "Mark the caller's first-run onboarding complete.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/onboarding/reset",
        "post",
        "Preferences",
        "Reset onboarding",
        "Show first-run setup again; the analytics choice stays.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/preferences",
        "get",
        "Preferences",
        "Get preferences",
        "Fetch the install's preferences.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/preferences/analytics",
        "put",
        "Preferences",
        "Update analytics preference",
        "Update the install's analytics opt-in preference. Admin only: anyone else gets 403.",
        preview_response(),
    );

    add_operation(
        paths,
        "/v1/speech-to-text/realtime/ws",
        "get",
        "Realtime",
        "Open transcription realtime WebSocket",
        "Upgrade to the preview transcription realtime WebSocket protocol.",
        websocket_response(),
    );
    add_operation(
        paths,
        "/v1/voice/realtime/ws",
        "get",
        "Realtime",
        "Open voice realtime WebSocket",
        "Upgrade to the preview voice realtime WebSocket protocol.",
        websocket_response(),
    );
    add_operation(
        paths,
        "/v1/realtime",
        "get",
        "Realtime",
        "Open OpenAI Realtime WebSocket",
        "Upgrade to an OpenAI Realtime (GA) session: JSON events with base64 24 kHz PCM16 or G.711 \
         audio. `?model=` selects a realtime profile (a modular ASR, chat and TTS stack, or a \
         speech-to-speech model); OpenAI model names select the default profile. \
         `?intent=transcription` opens a transcription session.",
        websocket_response(),
    );
    add_operation(
        paths,
        "/v1/realtime/media-stream",
        "get",
        "Realtime",
        "Open a telephony media-stream WebSocket",
        "Upgrade to a phone call in the media-stream framing of call-centre platforms and \
         carrier APIs: JSON text frames (`connected`, `start`, `media`, `mark`, `dtmf`, `stop`) \
         with base64 8 kHz μ-law audio. The call runs as a `/v1/realtime` session. `?model=` and \
         `?intent=transcription` select it as on `/v1/realtime`; `voice`, `instructions`, \
         `language`, `transcription_model` and `transcripts` configure it, in the query string or \
         the `start` frame's `customParameters`.",
        websocket_response(),
    );
    add_operation(
        paths,
        "/v1/realtime/client_secrets",
        "post",
        "Realtime",
        "Create a realtime client secret",
        "Mint an ephemeral `ek_` key, bound to a session config, that admits `/v1/realtime` for \
         10 seconds to 2 hours (default 10 minutes). Browsers present it as the \
         `openai-insecure-api-key.<key>` WebSocket subprotocol.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/realtime/capabilities",
        "get",
        "Realtime",
        "List realtime capabilities",
        "The realtime profiles `model` may name, the transcription models and whether each \
         transcribes a turn while it is spoken (`transcription_mode`: `live` or `turn`), the \
         voices, audio formats and turn detection types, and the session limits.",
        preview_response(),
    );
    add_speech_api_paths(paths);
    add_files_paths(paths);
    add_batches_paths(paths);
}

/// OpenAI's Batch API over the audio routes.
fn add_batches_paths(paths: &mut Map<String, Value>) {
    add_operation(
        paths,
        "/v1/batches",
        "post",
        "OpenAI Compatible",
        "Create batch",
        "JSON `input_file_id` (a JSONL file of purpose `batch`), `endpoint` \
         (/v1/audio/transcriptions, /v1/audio/translations or /v1/audio/speech), \
         `completion_window` (`24h`) and optional `metadata`. Each line is OpenAI's \
         `{custom_id, method, url, body}`; a transcription or translation body names its audio \
         by `file_id` or `audio_base64`. Lines run as batch work; at most \
         IZWI_BATCH_MAX_REQUESTS (50000) per file. With `metadata.webhook_url`, a signed \
         `batch.completed`, `batch.failed`, `batch.cancelled` or `batch.expired` event is \
         posted there when the batch ends; refused with 400 unless the operator set \
         IZWI_BATCH_WEBHOOK_SECRET.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/batches",
        "get",
        "OpenAI Compatible",
        "List batches",
        "The caller's batches, newest first; `after` and `limit` (1 to 100) page them.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/batches/{batch_id}",
        "get",
        "OpenAI Compatible",
        "Get batch",
        "The batch: status, `request_counts`, and `output_file_id` and `error_file_id` once it \
         has ended. A speech line's response body is `{audio_file_id, format, bytes}`.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/batches/{batch_id}/cancel",
        "post",
        "OpenAI Compatible",
        "Cancel batch",
        "Stops a batch that is validating or in progress: `cancelling`, then `cancelled` with \
         the results of the lines that finished. A batch that has ended is a 409.",
        preview_response(),
    );
}

/// OpenAI's Files API, for the Batch API's input, audio and output.
fn add_files_paths(paths: &mut Map<String, Value>) {
    add_operation(
        paths,
        "/v1/files",
        "post",
        "OpenAI Compatible",
        "Create file",
        "Multipart `file` and `purpose`: `batch` (a batch's JSONL input) or `user_data` (audio a \
         batch line names by `file_id`). At most IZWI_FILES_MAX_BYTES (200 MB); larger is 413.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/files",
        "get",
        "OpenAI Compatible",
        "List files",
        "The caller's files, newest first; `purpose`, `limit` (1 to 10000), `after` and `order` \
         (`asc` or `desc`) filter and page them.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/files/{file_id}",
        "get",
        "OpenAI Compatible",
        "Get file",
        "A file's metadata. `batch_output` files carry `expires_at`, 30 days after creation.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/files/{file_id}",
        "delete",
        "OpenAI Compatible",
        "Delete file",
        "Deletes the file and its content.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/files/{file_id}/content",
        "get",
        "OpenAI Compatible",
        "Download file content",
        "The file's bytes.",
        preview_response(),
    );
}

/// The speech API beyond `/v1/audio/speech` and `/transcriptions`:
/// translations, batch, lookup, the text-in socket, voices and consents.
fn add_speech_api_paths(paths: &mut Map<String, Value>) {
    add_operation(
        paths,
        "/v1/audio/translations",
        "post",
        "OpenAI Compatible",
        "Create translation",
        "OpenAI's translation route: multipart `file`, `model` (a model that translates speech: \
         Granite Speech 5.0, Nemotron 3.5 Transcribe), `prompt`, `response_format` (json, text, \
         srt, verbose_json, vtt), `temperature`. The target is English unless `to_language` / \
         `target_language` names another; `language` hints the source; `stream` gives \
         `transcript.text.*` events. `service_tier` (or the X-Izwi-Service-Tier header) works \
         as on transcriptions.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/audio/speech/batch",
        "post",
        "OpenAI Compatible",
        "Create speech in a batch",
        "Up to IZWI_TTS_BATCH_MAX_ITEMS speech requests: top-level fields are defaults each of \
         `items` overrides. Returns `{id, object, results[], total, succeeded, failed}`; each \
         result carries base64 `audio_data` or an OpenAI `error` object, and an `id` for \
         `GET /v1/audio/speech/{speech_id}`. A top-level `service_tier` (or the \
         X-Izwi-Service-Tier header) applies to every item: they run as batch work (`flex`) \
         unless it is `default`, `auto` or `priority`. The \
         response names the tier served in X-Izwi-Service-Tier, and in `service_tier` when the \
         request named one.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/audio/speech/{speech_id}",
        "get",
        "OpenAI Compatible",
        "Get a speech request's outcome",
        "Status, finish reason, usage, audio duration and timings of a /v1/audio/speech request \
         (any delivery), by its `X-Izwi-Speech-Id`. Process-local and bounded \
         (IZWI_SPEECH_OUTCOME_CAPACITY, IZWI_SPEECH_OUTCOME_TTL_SECS); no audio is kept.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/audio/speech/stream",
        "get",
        "Realtime",
        "Open the text-in speech WebSocket",
        "Text in, audio out: `session.config`, then `input.text` as text arrives, \
         `input.commit` to speak what is buffered, `input.done` to end the utterance, \
         `input.cancel`, `session.close`. Audio arrives per segment between `audio.start` and \
         `audio.done`. `?dialect=sglang-omni|vllm-omni` serves those stacks' clients.",
        websocket_response(),
    );
    add_operation(
        paths,
        "/v1/audio/voices",
        "get",
        "OpenAI Compatible",
        "List voices",
        "The caller's saved voices and the shared ones, as OpenAI `audio.voice` objects in \
         `data` and SGLang-Omni's `voices`/`uploaded_voices`.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/audio/voices",
        "post",
        "OpenAI Compatible",
        "Create a voice",
        "Multipart `name`, `audio_sample` (at most 10 MiB) and `consent` (a consent id from \
         /v1/audio/voice_consents, or an attestation, per IZWI_VOICE_CONSENT_MODE); optional \
         `ref_text`, `reference_language`, and `shared` (an admin offers the voice to every \
         tenant). Speak it with `voice: {\"id\": ...}`.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/audio/voices/{voice_id}",
        "get",
        "OpenAI Compatible",
        "Get a voice",
        "A voice by id or by name.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/audio/voices/{voice_id}",
        "delete",
        "OpenAI Compatible",
        "Delete a voice",
        "Deletes a voice by id (OpenAI) or by name (SGLang-Omni, vLLM-Omni).",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/audio/voice_consents",
        "get",
        "OpenAI Compatible",
        "List voice consents",
        "Consent recordings, newest first; `after` and `limit` (1 to 100) page them.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/audio/voice_consents",
        "post",
        "OpenAI Compatible",
        "Create a voice consent",
        "Multipart `name`, `recording` (at most 10 MiB) and `language` (BCP 47). Under \
         IZWI_VOICE_CONSENT_MODE=verified the recording must say a consent phrase \
         (GET /v1/audio/consent_phrases).",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/audio/voice_consents/{consent_id}",
        "get",
        "OpenAI Compatible",
        "Get a voice consent",
        "A consent recording's metadata and verification.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/audio/voice_consents/{consent_id}",
        "post",
        "OpenAI Compatible",
        "Update a voice consent",
        "JSON `{\"name\"}`.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/audio/voice_consents/{consent_id}",
        "delete",
        "OpenAI Compatible",
        "Delete a voice consent",
        "Deletes the recording and revokes every voice made with it.",
        preview_response(),
    );
    add_operation(
        paths,
        "/v1/audio/consent_phrases",
        "get",
        "OpenAI Compatible",
        "List consent phrases",
        "What a verified consent recording says, per language.",
        preview_response(),
    );
}

fn add_speech_history_family(
    paths: &mut Map<String, Value>,
    family_path: &str,
    plural_label: &str,
) {
    let singular_label = plural_label.strip_suffix('s').unwrap_or(plural_label);
    add_collection(
        paths,
        family_path,
        "Text to Speech",
        plural_label,
        singular_label,
        "List or create persisted speech records.",
    );
    let member = format!("{family_path}/{{record_id}}");
    let audio = format!("{family_path}/{{record_id}}/audio");
    add_get_delete_member(
        paths,
        &member,
        "Text to Speech",
        singular_label,
        "Fetch or delete a persisted speech record.",
        &[("record_id", "Speech record identifier")],
    );
    add_operation_with_params(
        paths,
        &audio,
        "get",
        "Text to Speech",
        &format!("Download {singular_label} audio"),
        "Fetch generated speech audio.",
        &[("record_id", "Speech record identifier")],
        binary_response(),
    );
}

fn add_collection(
    paths: &mut Map<String, Value>,
    path: &str,
    tag: &str,
    plural_label: &str,
    singular_label: &str,
    description: &str,
) {
    add_operation(
        paths,
        path,
        "get",
        tag,
        &format!("List {plural_label}"),
        description,
        preview_response(),
    );
    add_operation(
        paths,
        path,
        "post",
        tag,
        &format!("Create {singular_label}"),
        description,
        preview_response(),
    );
}

fn add_speech_text_jobs_create_request_body(paths: &mut Map<String, Value>) {
    let Some(operation) = paths
        .get_mut("/v1/speech-to-text/jobs")
        .and_then(|path| path.get_mut("post"))
    else {
        return;
    };

    operation["requestBody"] = json!({
        "required": true,
        "content": {
            "application/json": {
                "schema": speech_text_job_create_json_schema()
            },
            "multipart/form-data": {
                "schema": speech_text_job_create_multipart_schema()
            }
        }
    });
}

fn speech_text_job_create_json_schema() -> Value {
    json!({
        "type": "object",
        "description": "Preview saved speech-to-text job creation request. Use job_kind=transcription for transcription jobs, job_kind=speaker_attributed_asr for Granite speaker-attributed ASR jobs, or job_kind=diarization for diarization jobs.",
        "properties": speech_text_job_create_properties(false),
    })
}

fn speech_text_job_create_multipart_schema() -> Value {
    let mut properties = speech_text_job_create_properties(true);
    properties.insert(
        "file".to_string(),
        json!({
            "type": "string",
            "format": "binary",
            "description": "Audio file to upload."
        }),
    );
    json!({
        "type": "object",
        "description": "Preview saved speech-to-text job multipart creation request.",
        "properties": properties,
    })
}

fn speech_text_job_create_properties(include_form_aliases: bool) -> Map<String, Value> {
    let mut properties = Map::new();
    properties.insert(
        "audio_base64".to_string(),
        json!({
            "type": "string",
            "description": "Base64 encoded audio payload."
        }),
    );
    properties.insert(
        "model".to_string(),
        json!({
            "type": "string",
            "description": "Transcription ASR model, Granite speaker-attributed ASR model, or diarization model."
        }),
    );
    properties.insert(
        "model_id".to_string(),
        json!({
            "type": "string",
            "description": "Alias for model on transcription jobs."
        }),
    );
    properties.insert(
        "aligner_model".to_string(),
        json!({
            "type": "string",
            "description": "Optional forced aligner model for transcription timestamps or diarization alignment."
        }),
    );
    properties.insert(
        "aligner_model_id".to_string(),
        json!({
            "type": "string",
            "description": "Alias for aligner_model."
        }),
    );
    properties.insert(
        "language".to_string(),
        json!({
            "type": "string",
            "description": "Optional transcription or diarization ASR language hint."
        }),
    );
    properties.insert(
        "target_language".to_string(),
        json!({
            "type": "string",
            "description": "For transcription jobs, translate the speech into this language instead of transcribing it. Only models whose route_capabilities report speech_translation accept it; it cannot be combined with include_timestamps."
        }),
    );
    properties.insert(
        "keywords".to_string(),
        json!({
            "type": "array",
            "items": { "type": "string" },
            "description": "For transcription jobs, terms to bias recognition toward. Multipart repeats the field or separates terms with commas or newlines. Only models whose route_capabilities report keyword_biasing accept it."
        }),
    );
    for (name, description) in [
        (
            "digits",
            "For transcription jobs, write numbers as digits (true, the model's default) or as words. Only models whose route_capabilities report transcript_style accept it.",
        ),
        (
            "filler",
            "For transcription jobs, keep fillers such as \"um\" and \"uh\" (true) or drop them (the model's default). Only models whose route_capabilities report transcript_style accept it.",
        ),
        (
            "verbatim",
            "For transcription jobs, keep repeated words (true, the model's default) or collapse them. Only models whose route_capabilities report transcript_style accept it.",
        ),
    ] {
        properties.insert(
            name.to_string(),
            json!({ "type": "boolean", "description": description }),
        );
    }
    properties.insert(
        "include_timestamps".to_string(),
        json!({
            "type": "boolean",
            "default": false,
            "description": "For transcription jobs, include word and segment timestamps when an aligner is available."
        }),
    );
    properties.insert(
        "generate_summary".to_string(),
        json!({
            "type": "boolean",
            "default": false,
            "description": "For transcription and diarization jobs, generate an AI summary after the transcript is ready (diarization uses llm_model). Defaults to false."
        }),
    );
    properties.insert(
        "stream".to_string(),
        json!({
            "type": "boolean",
            "default": false,
            "description": "For transcription jobs, stream creation progress as server-sent events."
        }),
    );
    properties.insert(
        "asr_model".to_string(),
        json!({
            "type": "string",
            "description": "Optional diarization ASR model override."
        }),
    );
    properties.insert(
        "llm_model".to_string(),
        json!({
            "type": "string",
            "description": "Optional diarization chat model for the summary."
        }),
    );
    properties.insert(
        "enable_llm_refinement".to_string(),
        json!({
            "type": "boolean",
            "deprecated": true,
            "description": "Ignored: LLM transcript refinement was removed in 0.1.0-beta-18."
        }),
    );
    properties.insert(
        "vad_gate".to_string(),
        json!({
            "type": "boolean",
            "description": "For diarization jobs, clip diarizer segments to VAD speech regions (off by default; helps on noisy input)."
        }),
    );
    properties.insert(
        "min_speakers".to_string(),
        json!({
            "type": "integer",
            "description": "Optional diarization minimum speaker count, or expected minimum speaker labels for speaker-attributed ASR warnings."
        }),
    );
    properties.insert(
        "max_speakers".to_string(),
        json!({
            "type": "integer",
            "description": "Optional diarization maximum speaker count, or expected maximum speaker labels for speaker-attributed ASR warnings."
        }),
    );
    properties.insert(
        "min_speech_duration_ms".to_string(),
        json!({
            "type": "number",
            "description": "Optional diarization VAD minimum speech-duration tuning."
        }),
    );
    properties.insert(
        "min_silence_duration_ms".to_string(),
        json!({
            "type": "number",
            "description": "Optional diarization VAD minimum silence-duration tuning."
        }),
    );
    if include_form_aliases {
        properties.insert(
            "word_timestamps".to_string(),
            json!({
                "type": "boolean",
                "default": false,
                "description": "Alias for include_timestamps."
            }),
        );
    }
    properties
}

fn add_collection_with_params(
    paths: &mut Map<String, Value>,
    path: &str,
    tag: &str,
    plural_label: &str,
    singular_label: &str,
    description: &str,
    params: &[(&str, &str)],
) {
    add_operation_with_params(
        paths,
        path,
        "get",
        tag,
        &format!("List {plural_label}"),
        description,
        params,
        preview_response(),
    );
    add_operation_with_params(
        paths,
        path,
        "post",
        tag,
        &format!("Create {singular_label}"),
        description,
        params,
        preview_response(),
    );
}

fn add_get_delete_member(
    paths: &mut Map<String, Value>,
    path: &str,
    tag: &str,
    label: &str,
    description: &str,
    params: &[(&str, &str)],
) {
    add_operation_with_params(
        paths,
        path,
        "get",
        tag,
        &format!("Get {label}"),
        description,
        params,
        preview_response(),
    );
    add_operation_with_params(
        paths,
        path,
        "delete",
        tag,
        &format!("Delete {label}"),
        description,
        params,
        preview_response(),
    );
}

fn add_get_patch_delete_member(
    paths: &mut Map<String, Value>,
    path: &str,
    tag: &str,
    label: &str,
    description: &str,
    params: &[(&str, &str)],
) {
    add_operation_with_params(
        paths,
        path,
        "get",
        tag,
        &format!("Get {label}"),
        description,
        params,
        preview_response(),
    );
    add_operation_with_params(
        paths,
        path,
        "patch",
        tag,
        &format!("Update {label}"),
        description,
        params,
        preview_response(),
    );
    add_operation_with_params(
        paths,
        path,
        "delete",
        tag,
        &format!("Delete {label}"),
        description,
        params,
        preview_response(),
    );
}

fn add_get_patch_put_delete_member(
    paths: &mut Map<String, Value>,
    path: &str,
    tag: &str,
    label: &str,
    description: &str,
    params: &[(&str, &str)],
) {
    add_operation_with_params(
        paths,
        path,
        "get",
        tag,
        &format!("Get {label}"),
        description,
        params,
        preview_response(),
    );
    add_operation_with_params(
        paths,
        path,
        "patch",
        tag,
        &format!("Update {label}"),
        description,
        params,
        preview_response(),
    );
    add_operation_with_params(
        paths,
        path,
        "put",
        tag,
        &format!("Replace {label}"),
        description,
        params,
        preview_response(),
    );
    add_operation_with_params(
        paths,
        path,
        "delete",
        tag,
        &format!("Delete {label}"),
        description,
        params,
        preview_response(),
    );
}

fn add_operation(
    paths: &mut Map<String, Value>,
    path: &str,
    method: &str,
    tag: &str,
    summary: &str,
    description: &str,
    responses: Value,
) {
    add_operation_with_params(
        paths,
        path,
        method,
        tag,
        summary,
        description,
        &[],
        responses,
    );
}

fn add_operation_with_params(
    paths: &mut Map<String, Value>,
    path: &str,
    method: &str,
    tag: &str,
    summary: &str,
    description: &str,
    params: &[(&str, &str)],
    responses: Value,
) {
    let path_item = paths.entry(path.to_string()).or_insert_with(|| json!({}));
    let path_obj = path_item
        .as_object_mut()
        .expect("OpenAPI path item should be an object");
    let mut operation = json!({
        "tags": [tag],
        "summary": summary,
        "description": description,
        "responses": responses,
    });
    if !params.is_empty() {
        operation["parameters"] = Value::Array(
            params
                .iter()
                .map(|(name, description)| {
                    json!({
                        "name": name,
                        "in": "path",
                        "required": true,
                        "description": description,
                        "schema": { "type": "string" }
                    })
                })
                .collect(),
        );
    }
    path_obj.insert(method.to_string(), operation);
}

fn add_tag(doc: &mut Value, name: &str, description: &str) {
    let tags = doc
        .get_mut("tags")
        .and_then(Value::as_array_mut)
        .expect("OpenAPI document should contain tags array");
    if tags
        .iter()
        .any(|tag| tag.get("name").and_then(Value::as_str) == Some(name))
    {
        return;
    }
    tags.push(json!({
        "name": name,
        "description": description,
    }));
}

fn ok_response() -> Value {
    response_with_statuses(&[("200", "OK")])
}

fn preview_response() -> Value {
    response_with_statuses(&[
        ("200", "OK"),
        ("400", "Invalid request"),
        ("404", "Not found"),
        ("500", "Server error"),
    ])
}

fn media_list_response() -> Value {
    response_with_statuses(&[
        ("200", "OK"),
        ("400", "Invalid request"),
        ("404", "Not found"),
        ("501", "Media listing unavailable for configured provider"),
        ("500", "Server error"),
    ])
}

fn binary_response() -> Value {
    response_with_statuses(&[
        ("200", "Binary media response"),
        ("404", "Not found"),
        ("500", "Server error"),
    ])
}

fn json_schema_response(schema: &str, description: &str) -> Value {
    let mut responses = response_with_statuses(&[
        ("400", "Invalid request"),
        ("404", "Not found"),
        ("500", "Server error"),
    ]);
    responses
        .as_object_mut()
        .expect("OpenAPI responses should be an object")
        .insert(
            "200".to_string(),
            json!({
                "description": description,
                "content": {
                    "application/json": {
                        "schema": schema_ref(schema)
                    }
                }
            }),
        );
    responses
}

fn event_stream_schema_response(schema: &str, description: &str) -> Value {
    let mut responses = response_with_statuses(&[("404", "Not found"), ("500", "Server error")]);
    responses
        .as_object_mut()
        .expect("OpenAPI responses should be an object")
        .insert(
            "200".to_string(),
            json!({
                "description": description,
                "content": {
                    "text/event-stream": {
                        "schema": schema_ref(schema)
                    }
                }
            }),
        );
    responses
}

fn schema_ref(schema: &str) -> Value {
    json!({ "$ref": format!("#/components/schemas/{schema}") })
}

fn websocket_response() -> Value {
    response_with_statuses(&[
        ("101", "WebSocket upgrade"),
        ("400", "Invalid WebSocket request"),
    ])
}

fn response_with_statuses(statuses: &[(&str, &str)]) -> Value {
    let mut responses = Map::new();
    for (status, description) in statuses {
        responses.insert(
            (*status).to_string(),
            json!({
                "description": description,
            }),
        );
    }
    Value::Object(responses)
}

// Route stubs for `#[utoipa::path]`: only the OpenAPI derive reads them, so
// each one carries a dead-code allow.
#[allow(dead_code)]
#[utoipa::path(
    get,
    path = "/livez",
    tag = "Runtime",
    summary = "Check liveness",
    responses(
        (status = 200, description = "Server process is alive", body = LiveResponse),
        (status = 503, description = "Inference runtime failed permanently; restart the process", body = LiveResponse)
    )
)]
fn livez() {}

#[allow(dead_code)]
#[utoipa::path(
    get,
    path = "/readyz",
    tag = "Runtime",
    summary = "Check readiness",
    responses(
        (status = 200, description = "Server is ready to serve requests", body = ReadyResponse),
        (status = 503, description = "Server is alive but not ready", body = ReadyResponse)
    )
)]
fn readyz() {}

#[allow(dead_code)]
#[utoipa::path(
    get,
    path = "/v1/models",
    tag = "OpenAI Compatible",
    summary = "List models",
    responses(
        (status = 200, description = "List locally available OpenAI-compatible models", body = OpenAiModelsResponse),
        (status = 500, description = "Server error", body = ApiErrorEnvelope)
    )
)]
fn list_models() {}

#[allow(dead_code)]
#[utoipa::path(
    get,
    path = "/v1/models/{model}",
    tag = "OpenAI Compatible",
    summary = "Get model",
    params(
        ("model" = String, Path, description = "Model identifier")
    ),
    responses(
        (status = 200, description = "Retrieve a locally available OpenAI-compatible model", body = OpenAiModel),
        (status = 404, description = "Unknown or unavailable model (`model_not_found`)", body = ApiErrorEnvelope)
    )
)]
fn get_model() {}

#[allow(dead_code)]
#[utoipa::path(
    post,
    path = "/v1/chat/completions",
    tag = "OpenAI Compatible",
    summary = "Create chat completion",
    request_body = ChatCompletionRequest,
    responses(
        (status = 200, description = "Chat completion JSON when stream is false; server-sent events when stream is true", body = ChatCompletionResponse),
        (status = 400, description = "Invalid request", body = ApiErrorEnvelope),
        (status = 500, description = "Server error", body = ApiErrorEnvelope)
    )
)]
fn create_chat_completion() {}

#[allow(dead_code)]
#[utoipa::path(
    post,
    path = "/v1/audio/speech",
    tag = "OpenAI Compatible",
    summary = "Create speech",
    request_body = SpeechRequest,
    responses(
        (status = 200, description = "Encoded audio (Content-Type per response_format; a chunked body for stream_format audio), or server-sent audio events for stream_format sse. X-Izwi-Speech-Id names the request for GET /v1/audio/speech/{speech_id}; X-Izwi-Service-Tier names the tier that served it."),
        (status = 400, description = "Invalid request", body = ApiErrorEnvelope),
        (status = 429, description = "No admission slot became free within IZWI_ADMISSION_QUEUE_TIMEOUT_SECS (Retry-After says when to retry): code rate_limit_exceeded, or resource_unavailable for a flex request.", body = ApiErrorEnvelope),
        (status = 500, description = "Server error", body = ApiErrorEnvelope)
    )
)]
fn create_speech() {}

#[allow(dead_code)]
#[utoipa::path(
    post,
    path = "/v1/audio/transcriptions",
    tag = "OpenAI Compatible",
    summary = "Create transcription",
    request_body(
        description = "Transcription input. Send application/json with audio_base64, or multipart/form-data with an audio file or audio_base64 field.",
        content(
            (TranscriptionJsonRequest = "application/json"),
            (TranscriptionMultipartRequest = "multipart/form-data")
        )
    ),
    responses(
        (status = 200, description = "Transcription result as JSON, verbose JSON, text, SRT, VTT, or server-sent events. X-Izwi-Service-Tier names the tier that served it.", body = TranscriptionResponse),
        (status = 400, description = "Invalid request", body = ApiErrorEnvelope),
        (status = 429, description = "No admission slot became free within IZWI_ADMISSION_QUEUE_TIMEOUT_SECS (Retry-After says when to retry): code rate_limit_exceeded, or resource_unavailable for a flex request.", body = ApiErrorEnvelope),
        (status = 500, description = "Server error", body = ApiErrorEnvelope)
    )
)]
fn create_transcription() {}

#[allow(dead_code)]
#[utoipa::path(
    post,
    path = "/v1/audio/align",
    tag = "OpenAI Compatible",
    summary = "Create forced alignment",
    request_body(
        description = "Forced alignment input. Send application/json with audio_base64, or multipart/form-data with an audio file and text.",
        content(
            (AlignmentJsonRequest = "application/json"),
            (AlignmentMultipartRequest = "multipart/form-data")
        )
    ),
    responses(
        (status = 200, description = "Word-level alignment as JSON, verbose JSON, or text. Audio longer than the aligner's 180 s window (the same on every backend) is aligned in sub-windows cut at quiet points; alignment_source and warnings report windows timed by interval fallback.", body = AlignmentResponse),
        (status = 400, description = "Invalid request", body = ApiErrorEnvelope),
        (status = 415, description = "Unsupported media type", body = ApiErrorEnvelope),
        (status = 500, description = "Server error", body = ApiErrorEnvelope)
    )
)]
fn create_alignment() {}

#[allow(dead_code)]
#[utoipa::path(
    post,
    path = "/v1/responses",
    tag = "OpenAI Compatible",
    summary = "Create response",
    request_body = ResponsesCreateRequest,
    responses(
        (status = 200, description = "Preview process-local response object, or server-sent events when stream is true", body = ResponseObject),
        (status = 400, description = "Invalid request", body = ApiErrorEnvelope),
        (status = 500, description = "Server error", body = ApiErrorEnvelope)
    )
)]
fn create_response() {}

#[allow(dead_code)]
#[utoipa::path(
    get,
    path = "/v1/responses/{response_id}",
    tag = "OpenAI Compatible",
    summary = "Get response",
    params(
        ("response_id" = String, Path, description = "Process-local response identifier")
    ),
    responses(
        (status = 200, description = "Preview process-local stored response record", body = ResponseObject),
        (status = 404, description = "Response not found or evicted", body = ApiErrorEnvelope)
    )
)]
fn get_response() {}

#[allow(dead_code)]
#[utoipa::path(
    delete,
    path = "/v1/responses/{response_id}",
    tag = "OpenAI Compatible",
    summary = "Delete response",
    params(
        ("response_id" = String, Path, description = "Process-local response identifier")
    ),
    responses(
        (status = 200, description = "Preview deletion result for a process-local response record", body = ResponseDeletedObject),
        (status = 404, description = "Response not found or evicted", body = ApiErrorEnvelope)
    )
)]
fn delete_response() {}

#[allow(dead_code)]
#[utoipa::path(
    post,
    path = "/v1/responses/{response_id}/cancel",
    tag = "OpenAI Compatible",
    summary = "Cancel response",
    params(
        ("response_id" = String, Path, description = "Process-local response identifier")
    ),
    responses(
        (status = 200, description = "Preview cancellation result for a process-local response record", body = ResponseObject),
        (status = 404, description = "Response not found or evicted", body = ApiErrorEnvelope)
    )
)]
fn cancel_response() {}

#[allow(dead_code)]
#[utoipa::path(
    get,
    path = "/v1/responses/{response_id}/input_items",
    tag = "OpenAI Compatible",
    summary = "List response input items",
    params(
        ("response_id" = String, Path, description = "Process-local response identifier")
    ),
    responses(
        (status = 200, description = "Preview input items captured for a process-local response record", body = ResponseInputItemsList),
        (status = 404, description = "Response not found or evicted", body = ApiErrorEnvelope)
    )
)]
fn list_response_input_items() {}

#[derive(Debug, Serialize, ToSchema)]
pub struct ApiErrorEnvelope {
    pub error: ApiErrorBody,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ApiErrorBody {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    pub param: Option<String>,
    pub code: String,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ProbeCheck {
    pub name: String,
    pub ok: bool,
    pub message: Option<String>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct LiveResponse {
    pub status: String,
    pub version: String,
    pub uptime_secs: u64,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub runtime_poisoned: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runtime_failure: Option<String>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ReadyResponse {
    pub status: String,
    pub version: String,
    pub ready: bool,
    pub phase: String,
    pub draining: bool,
    pub uptime_secs: u64,
    pub request_admission: RequestAdmissionSnapshot,
    pub realtime_session_admission: RealtimeSessionAdmissionSnapshot,
    pub media_ingest: MediaIngestLaneSnapshot,
    pub batch_runtime: Option<RuntimeQueueHealthSnapshot>,
    pub checks: Vec<ProbeCheck>,
    pub startup_warnings: Vec<String>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct RequestAdmissionClassSnapshot {
    pub capacity: usize,
    pub available: usize,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct RealtimeSessionAdmissionSnapshot {
    pub capacity: usize,
    pub active: usize,
    pub available: usize,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct MediaIngestLaneSnapshot {
    pub capacity: usize,
    pub active: usize,
    pub available: usize,
    pub queued: usize,
}

#[allow(dead_code)]
#[derive(Debug, Serialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeQueueClass {
    InteractiveAsr,
    BatchAsr,
    LongFormAsr,
    BatchTts,
    StreamingTts,
    Diarization,
    Export,
    Evaluation,
    Batch,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct RuntimeQueueDepth {
    pub queue_class: RuntimeQueueClass,
    pub count: u64,
    pub oldest_age_ms: u64,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct RuntimeQueueHealthSnapshot {
    pub heartbeat_stale_after_ms: u64,
    pub active_workers: u64,
    pub healthy_workers: u64,
    pub stale_workers: u64,
    pub queues: Vec<RuntimeQueueDepth>,
    pub uncovered_queue_classes: Vec<RuntimeQueueClass>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct RequestAdmissionSnapshot {
    pub global: RequestAdmissionClassSnapshot,
    pub realtime: RequestAdmissionClassSnapshot,
    pub interactive: RequestAdmissionClassSnapshot,
    pub streaming: RequestAdmissionClassSnapshot,
    pub online: RequestAdmissionClassSnapshot,
    pub batch: RequestAdmissionClassSnapshot,
    pub background: RequestAdmissionClassSnapshot,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct OpenAiModelsResponse {
    pub object: String,
    pub data: Vec<OpenAiModel>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct OpenAiModel {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct CursorPaginationQuery {
    pub limit: Option<usize>,
    pub cursor: Option<String>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct CursorPagination {
    pub next_cursor: Option<String>,
    pub has_more: bool,
    pub limit: usize,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatCompletionMessage>,
    pub max_tokens: Option<usize>,
    pub max_completion_tokens: Option<usize>,
    pub stream: Option<bool>,
    pub stream_options: Option<ChatCompletionStreamOptions>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i64>,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub seed: Option<i64>,
    pub stop: Option<serde_json::Value>,
    /// `"disabled"` (default) or `"auto"`.
    pub truncation: Option<String>,
    /// vLLM extension: `false` keeps special tokens in the reply text.
    pub skip_special_tokens: Option<bool>,
    /// OpenAI function tools. `strict: true` on a function holds its calls
    /// to the declared names and parameter schema.
    pub tools: Option<Vec<serde_json::Value>>,
    /// `"auto"` (default), `"none"`, `"required"`, or a named function.
    pub tool_choice: Option<serde_json::Value>,
    /// `false` keeps the answer to one tool call.
    pub parallel_tool_calls: Option<bool>,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ChatReasoningEffort>,
    pub preserve_thinking: Option<bool>,
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    /// Replies are text: only `["text"]` is accepted.
    pub modalities: Option<Vec<String>>,
    /// Spoken replies are not offered here (the voice realtime API speaks);
    /// any value is a `400`.
    pub audio: Option<serde_json::Value>,
}

#[allow(dead_code)]
#[derive(Debug, Serialize, ToSchema)]
#[serde(rename_all = "lowercase")]
pub enum ChatReasoningEffort {
    Xhigh,
    High,
    Medium,
    Low,
    Off,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ChatTemplateKwargs {
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ChatReasoningEffort>,
    pub preserve_thinking: Option<bool>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ChatCompletionStreamOptions {
    pub include_usage: Option<bool>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ChatCompletionMessage {
    pub role: String,
    /// Text, or content parts: `text`, and images for Qwen3.5.
    pub content: Option<serde_json::Value>,
    /// On an assistant message: the calls it made.
    pub tool_calls: Option<Vec<serde_json::Value>>,
    /// On a tool message: the id of the call it answers.
    pub tool_call_id: Option<String>,
    /// On an assistant message: the reasoning a previous answer returned.
    pub reasoning_content: Option<String>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatCompletionChoice>,
    pub usage: Usage,
    pub izwi_generation_time_ms: Option<f64>,
    /// Engine request phases; absent under strict OpenAI compatibility.
    pub izwi_timing: Option<ChatTiming>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ChatCompletionChoice {
    pub index: usize,
    pub message: ChatCompletionMessage,
    pub finish_reason: String,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatCompletionDelta>,
    pub usage: Option<Usage>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ChatCompletionDelta {
    pub index: usize,
    pub delta: ChatCompletionMessage,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub prompt_tokens_details: PromptTokensDetails,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct PromptTokensDetails {
    pub cached_tokens: u64,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct SpeechRequest {
    pub model: String,
    /// The text to speak. Fish S2 and Fish Audio Drama 3 refuse text holding
    /// their prompt's control tokens (`<|im_start|>`, `<|im_end|>`,
    /// `<|voice|>`, `<|text|>`, `<|interleave|>`, `<|semantic:N|>`);
    /// performance tags such as `[sighs]` and `<whisper>…</whisper>` pass
    /// through. Long text is split into chunks the model speaks one after
    /// another. Fish Audio Drama 3 voices `<|speaker:0|>` to
    /// `<|speaker:15|>` tags in it as a dialogue. Required unless a
    /// `script` gives the text.
    pub input: Option<String>,
    /// A voice name, or OpenAI's custom-voice object `{"id": "..."}` naming
    /// a saved voice (`/v1/audio/voices`). A model that clones and has no
    /// built-in voices reads a name as an uploaded voice's.
    #[schema(value_type = Option<Object>)]
    pub voice: Option<serde_json::Value>,
    /// `mp3`, `opus` (Ogg), `flac`, `wav`, `pcm` (OpenAI's: 24 kHz PCM16),
    /// `pcm_i16` / `pcm_f32` (the model's rate), `g711_ulaw`, `g711_alaw`.
    /// `aac` is refused: AAC encoders need a patent licence. The default is
    /// IZWI_SPEECH_DEFAULT_FORMAT (`wav`).
    pub response_format: Option<String>,
    /// Return WAV for a recognized format this build cannot encode (`aac`).
    pub allow_format_fallback: Option<bool>,
    /// The rate to encode at (resampled when the model's differs); opus
    /// takes 8000/12000/16000/24000/48000, mp3 its MPEG rates.
    pub sample_rate: Option<u32>,
    /// Target bitrate in bit/s for mp3 and opus.
    pub bitrate: Option<u32>,
    pub speed: Option<f32>,
    /// A language hint. Fish Audio Drama 3 reads the language from the text
    /// and is not given this; a `[language: xx]` tag in the text steers it.
    pub language: Option<String>,
    pub temperature: Option<f32>,
    /// The output budget in model frames. Fish S2 bounds the whole request
    /// with it; Fish Audio Drama 3 bounds each chunk (1 to 4,096; unset, a
    /// chunk gets about 2.5 times its speaking estimate, at most 1,024).
    pub max_tokens: Option<usize>,
    pub max_output_tokens: Option<usize>,
    /// Top-k sampling. Fish Audio Drama 3 reads 0 as no cap.
    pub top_k: Option<usize>,
    /// `true` streams server-sent events (as `stream_format: "sse"`).
    pub stream: Option<bool>,
    /// `audio`: the encoded file as a chunked body while it is generated;
    /// `sse`: base64 deltas of the same bytes (`speech.audio.delta`).
    pub stream_format: Option<String>,
    /// At most 4096 characters.
    pub instructions: Option<String>,
    /// A reference clip to clone: base64 audio, a data URL, or an http(s)
    /// URL on IZWI_ALLOWED_MEDIA_DOMAINS (`ref_audio` elsewhere). Fish Audio Drama 3 takes one
    /// up to 60 s (saved voices hold 30 s) and speaks in a voice its `seed`
    /// sets when given none.
    pub reference_audio: Option<String>,
    /// The reference clip's transcript, required with `reference_audio` by
    /// every model that conditions on its words (all but Chatterbox).
    pub reference_text: Option<String>,
    /// The language the reference audio is spoken in (Maya 2 Native, which
    /// clones across languages); absent, read from the transcript's script.
    pub reference_language: Option<String>,
    pub saved_voice_id: Option<String>,
    /// Reference voices per speaker, for a model that voices several
    /// (`supports_speaker_dialogue`: Fish Audio Drama 3, at most 8, speakers
    /// 0 to 15; several may voice one speaker). Each is a clip (`audio` and
    /// its `text`) or a `saved_voice_id`. Replaces `reference_audio`,
    /// `reference_text` and `saved_voice_id` (giving both is a 400); a
    /// speaker without a reference speaks in a voice its `seed` sets. Inline
    /// clips total at most 16 MiB; use saved voices beyond that.
    pub references: Option<Vec<crate::api::speech_dialogue::SpeechDialogueReference>>,
    /// A dialogue as lines, each spoken as `<|speaker:N|> text`, the lines
    /// joined by newlines; replaces `input` (giving both is a 400). Models
    /// with `supports_speaker_dialogue` only.
    pub script: Option<Vec<crate::api::speech_dialogue::SpeechScriptLine>>,
    /// Izwi extension of OpenAI's field: `flex` runs the request as batch
    /// work behind interactive and streaming requests; `default`, `auto` or
    /// absent keeps the route's own class; `priority` is served as
    /// `default`. The `X-Izwi-Service-Tier` request header is read when the
    /// body names none.
    pub service_tier: Option<String>,
    /// Model-specific sampling and controls (`top_p`, `seed`, `cfg_weight`,
    /// `exaggeration`, `min_p`, ...); a control the model does not take is
    /// refused.
    #[serde(flatten)]
    pub sampling: crate::api::tts_policy::SpeechSamplingRequest,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct SpeechStreamEvent {
    pub event: String,
    pub request_id: Option<String>,
    pub sequence: Option<usize>,
    pub audio_base64: Option<String>,
    pub sample_count: Option<usize>,
    pub is_final: Option<bool>,
    pub sample_rate: Option<u32>,
    pub audio_format: Option<String>,
    pub tokens_generated: Option<usize>,
    pub generation_time_ms: Option<f32>,
    pub audio_duration_secs: Option<f32>,
    pub rtf: Option<f32>,
    pub error: Option<String>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct TranscriptionMultipartRequest {
    #[schema(value_type = String, format = Binary)]
    pub file: Option<String>,
    pub audio_base64: Option<String>,
    pub model: Option<String>,
    pub aligner_model: Option<String>,
    pub language: Option<String>,
    /// One of json, verbose_json, text, srt, vtt; anything else (including
    /// diarized_json) is rejected with 400 before transcription runs.
    pub response_format: Option<String>,
    pub stream: Option<bool>,
    pub prompt: Option<String>,
    /// Izwi extension: translate the speech into this language instead of
    /// transcribing it. Models without speech translation reject it (400);
    /// word timestamps are not available for a translation.
    pub target_language: Option<String>,
    /// Izwi extension: terms to bias recognition toward. Repeat the field or
    /// separate terms with commas or newlines. Models without keyword
    /// biasing reject it (400).
    pub keywords: Option<Vec<String>>,
    /// Izwi extension: tag speakers in the transcript (models that do, such
    /// as Nemotron-3.5-Transcribe-30B-A4B-FP8; others reject it with 400).
    /// verbose_json then carries `speaker_turns`.
    pub speaker_labels: Option<bool>,
    /// Izwi extension, for models whose route_capabilities report
    /// `transcript_style` (Rumble-2-Flash; others reject it with 400):
    /// write numbers as digits (`true`, the default) or as words.
    pub digits: Option<bool>,
    /// Izwi extension (models with `transcript_style`): keep fillers such as
    /// "um" and "uh" (`true`) or drop them (the default).
    pub filler: Option<bool>,
    /// Izwi extension (models with `transcript_style`): keep repeated words
    /// (`true`, the default) or collapse them.
    pub verbatim: Option<bool>,
    pub max_tokens: Option<usize>,
    /// 0 to 1, checked and without effect: every ASR model decodes
    /// greedily (Whisper with its fallback ladder from 0).
    pub temperature: Option<f32>,
    /// `"auto"`, the server's own splitting of long audio at pauses, or
    /// omitted. A `server_vad` object is refused with 400.
    pub chunking_strategy: Option<serde_json::Value>,
    /// OpenAI's `include[]`. `logprobs` is refused with 400: no model
    /// returns token log-probabilities.
    pub include: Option<Vec<String>>,
    pub timestamp_granularities: Option<Vec<String>>,
    /// Izwi extension of OpenAI's field: `flex` runs the request as batch
    /// work behind interactive and streaming requests; `default`, `auto` or
    /// absent keeps the route's own class; `priority` is served as
    /// `default`. The `X-Izwi-Service-Tier` request header is read when the
    /// body names none.
    pub service_tier: Option<String>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct TranscriptionJsonRequest {
    pub audio_base64: String,
    pub model: Option<String>,
    pub aligner_model: Option<String>,
    pub language: Option<String>,
    /// One of json, verbose_json, text, srt, vtt; anything else (including
    /// diarized_json) is rejected with 400 before transcription runs.
    pub response_format: Option<String>,
    pub stream: Option<bool>,
    pub prompt: Option<String>,
    /// Izwi extension: translate the speech into this language instead of
    /// transcribing it. Models without speech translation reject it (400);
    /// word timestamps are not available for a translation.
    pub target_language: Option<String>,
    /// Izwi extension: terms to bias recognition toward, as an array (or
    /// one comma- or newline-separated string). Models without keyword
    /// biasing reject it (400).
    pub keywords: Option<Vec<String>>,
    /// Izwi extension: tag speakers in the transcript (models that do, such
    /// as Nemotron-3.5-Transcribe-30B-A4B-FP8; others reject it with 400).
    /// verbose_json then carries `speaker_turns`.
    pub speaker_labels: Option<bool>,
    /// Izwi extension, for models whose route_capabilities report
    /// `transcript_style` (Rumble-2-Flash; others reject it with 400):
    /// write numbers as digits (`true`, the default) or as words.
    pub digits: Option<bool>,
    /// Izwi extension (models with `transcript_style`): keep fillers such as
    /// "um" and "uh" (`true`) or drop them (the default).
    pub filler: Option<bool>,
    /// Izwi extension (models with `transcript_style`): keep repeated words
    /// (`true`, the default) or collapse them.
    pub verbatim: Option<bool>,
    pub max_tokens: Option<usize>,
    /// 0 to 1, checked and without effect: every ASR model decodes
    /// greedily (Whisper with its fallback ladder from 0).
    pub temperature: Option<f32>,
    /// `"auto"`, the server's own splitting of long audio at pauses, or
    /// omitted. A `server_vad` object is refused with 400.
    pub chunking_strategy: Option<serde_json::Value>,
    /// OpenAI's `include[]`. `logprobs` is refused with 400: no model
    /// returns token log-probabilities.
    pub include: Option<Vec<String>>,
    pub timestamp_granularities: Option<Vec<String>>,
    /// Izwi extension of OpenAI's field: `flex` runs the request as batch
    /// work behind interactive and streaming requests; `default`, `auto` or
    /// absent keeps the route's own class; `priority` is served as
    /// `default`. The `X-Izwi-Service-Tier` request header is read when the
    /// body names none.
    pub service_tier: Option<String>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct TranscriptionResponse {
    pub text: String,
    /// The tier that served the request (`flex` or `default`), when the
    /// request named one.
    pub service_tier: Option<String>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct VerboseTranscriptionResponse {
    pub text: String,
    pub language: Option<String>,
    pub duration: f32,
    pub words: Option<Vec<TranscriptionTimestampWord>>,
    pub segments: Option<Vec<TranscriptionTimestampSegment>>,
    /// With `speaker_labels`: the model's speaker turns (`speaker` is its
    /// tag, null before the first; `start` and `end` when it timed them).
    pub speaker_turns: Option<Vec<serde_json::Value>>,
    pub processing_time_ms: f64,
    pub rtf: Option<f64>,
    /// ASR diagnostics. With word or segment timestamps it also carries
    /// `alignment_source` (model, heuristic or failed), `alignment_warnings`
    /// for windows timed by interval fallback, or `alignment_error`.
    pub izwi_asr_diagnostics: Option<serde_json::Value>,
    /// The tier that served the request (`flex` or `default`), when the
    /// request named one.
    pub service_tier: Option<String>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct TranscriptionTimestampWord {
    pub word: String,
    pub start: f32,
    pub end: f32,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct TranscriptionTimestampSegment {
    pub id: usize,
    pub start: f32,
    pub end: f32,
    pub text: String,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ResponsesCreateRequest {
    pub model: String,
    pub input: Option<serde_json::Value>,
    pub instructions: Option<String>,
    pub max_output_tokens: Option<usize>,
    pub stream: Option<bool>,
    pub metadata: Option<serde_json::Value>,
    pub user: Option<String>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub repetition_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub store: Option<bool>,
    pub tools: Option<Vec<serde_json::Value>>,
    pub tool_choice: Option<serde_json::Value>,
    /// `false` keeps the answer to one function call.
    pub parallel_tool_calls: Option<bool>,
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ChatReasoningEffort>,
    pub preserve_thinking: Option<bool>,
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    /// vLLM extension: `false` keeps special tokens in the reply text.
    pub skip_special_tokens: Option<bool>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ResponseObject {
    pub id: String,
    pub object: String,
    pub created_at: u64,
    pub status: String,
    pub model: String,
    pub output: Vec<serde_json::Value>,
    pub usage: ResponseUsage,
    pub error: Option<ApiErrorBody>,
    pub metadata: Option<serde_json::Value>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ResponseUsage {
    pub input_tokens: usize,
    pub output_tokens: usize,
    pub total_tokens: usize,
    pub input_tokens_details: InputTokensDetails,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct InputTokensDetails {
    pub cached_tokens: u64,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ResponseDeletedObject {
    pub id: String,
    pub object: String,
    pub deleted: bool,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ResponseInputItemsList {
    pub object: String,
    pub data: Vec<serde_json::Value>,
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ServerSentEvent {
    pub event: Option<String>,
    pub data: serde_json::Value,
}

#[cfg(test)]
mod tests {
    use super::document;
    use serde_json::Value;
    use std::collections::HashSet;

    /// The gateway's document: this one restricted to the routes the gateway
    /// serves. `/v1/realtime`, its client secrets and its capabilities need
    /// OpenAI Realtime upstreams, the audio routes need audio upstreams (or
    /// Realtime ones), and voices, consents, files, batches and jobs also
    /// need `--gateway-audio-shared-state`.
    fn gateway_document() -> Value {
        let mut doc = document();
        if let Some(paths) = doc.get_mut("paths").and_then(Value::as_object_mut) {
            paths.retain(|path, _| {
                matches!(
                    path.as_str(),
                    "/livez"
                        | "/readyz"
                        | "/openapi.json"
                        | "/docs"
                        | "/docs/scalar.js"
                        | "/v1/chat/completions"
                        | "/v1/models"
                        | "/v1/models/{model}"
                        | "/v1/realtime"
                        | "/v1/realtime/media-stream"
                        | "/v1/realtime/client_secrets"
                        | "/v1/realtime/capabilities"
                        | "/v1/audio/speech"
                        | "/v1/audio/speech/batch"
                        | "/v1/audio/speech/stream"
                        | "/v1/audio/speech/{speech_id}"
                        | "/v1/audio/transcriptions"
                        | "/v1/audio/translations"
                        | "/v1/audio/voices"
                        | "/v1/audio/voices/{voice_id}"
                        | "/v1/audio/voice_consents"
                        | "/v1/audio/voice_consents/{consent_id}"
                        | "/v1/audio/consent_phrases"
                        | "/v1/files"
                        | "/v1/files/{file_id}"
                        | "/v1/files/{file_id}/content"
                        | "/v1/batches"
                        | "/v1/batches/{batch_id}"
                        | "/v1/batches/{batch_id}/cancel"
                        | "/v1/jobs/{job_id}"
                        | "/v1/jobs/{job_id}/cancel"
                        | "/v1/jobs/{job_id}/retry"
                        | "/v1/jobs/{job_id}/artifacts"
                )
            });
        }
        doc
    }

    /// izwi-gateway serves the gateway document from a checked-in copy, since
    /// the schema annotations live on this crate's handlers. Run with
    /// `IZWI_UPDATE_GATEWAY_OPENAPI=1` to rewrite it.
    #[test]
    fn gateway_openapi_document_is_current() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../izwi-gateway/src/api/gateway-openapi.json");
        let expected = gateway_document();
        if std::env::var_os("IZWI_UPDATE_GATEWAY_OPENAPI").is_some() {
            let mut text = serde_json::to_string_pretty(&expected).unwrap();
            text.push('\n');
            std::fs::write(&path, text).unwrap();
        }
        assert_eq!(
            izwi_gateway::api::openapi::gateway_document(),
            &expected,
            "{} is stale; rerun with IZWI_UPDATE_GATEWAY_OPENAPI=1 (and rebuild izwi-gateway)",
            path.display()
        );
    }

    #[test]
    fn openapi_documents_realtime_session_admission_in_readiness() {
        let openapi = document();
        let schemas = openapi["components"]["schemas"]
            .as_object()
            .expect("schemas should exist");

        assert_eq!(
            schemas["ReadyResponse"]["properties"]["realtime_session_admission"]["$ref"].as_str(),
            Some("#/components/schemas/RealtimeSessionAdmissionSnapshot")
        );
        let properties = schemas["RealtimeSessionAdmissionSnapshot"]["properties"]
            .as_object()
            .expect("realtime session admission properties should exist");
        for field in ["capacity", "active", "available"] {
            assert!(
                properties.contains_key(field),
                "realtime session admission schema should document {field}"
            );
        }

        assert_eq!(
            schemas["ReadyResponse"]["properties"]["media_ingest"]["$ref"].as_str(),
            Some("#/components/schemas/MediaIngestLaneSnapshot")
        );
        let media_properties = schemas["MediaIngestLaneSnapshot"]["properties"]
            .as_object()
            .expect("media ingest lane properties should exist");
        for field in ["capacity", "active", "available", "queued"] {
            assert!(
                media_properties.contains_key(field),
                "media ingest schema should document {field}"
            );
        }

        let batch_properties = schemas["RuntimeQueueHealthSnapshot"]["properties"]
            .as_object()
            .expect("batch runtime health properties should exist");
        for field in [
            "heartbeat_stale_after_ms",
            "active_workers",
            "healthy_workers",
            "stale_workers",
            "queues",
            "uncovered_queue_classes",
        ] {
            assert!(
                batch_properties.contains_key(field),
                "batch runtime health schema should document {field}"
            );
        }
    }

    #[test]
    fn openapi_documents_compatibility_contract_endpoints() {
        let contract: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../docs/openai-compatibility-contract.json"
        ))
        .expect("contract should parse");
        let supported = contract["scope"]["supported_endpoints"]
            .as_array()
            .expect("supported endpoints should be an array");
        let openapi = serde_json::to_value(document()).expect("openapi should serialize");
        let paths = openapi["paths"].as_object().expect("paths should exist");

        for endpoint in supported {
            let endpoint = endpoint
                .as_str()
                .expect("supported endpoint should be a string");
            let documented = endpoint.replace(":response_id", "{response_id}");
            assert!(
                paths.contains_key(&documented),
                "{documented} should be documented"
            );
        }
    }

    #[test]
    fn openapi_documents_audio_processing_contract_routes() {
        let contract: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../docs/audio-processing-contract.json"
        ))
        .expect("audio processing contract should parse");
        let protected = contract["scope"]["protected_model_processing"]
            .as_array()
            .expect("protected model processing should be an array");
        assert!(
            protected.iter().any(|rule| {
                rule.as_str() == Some("model_specific_feature_extraction_owned_by_model_adapters")
            }),
            "audio contract must protect model-specific feature extraction"
        );

        let openapi = serde_json::to_value(document()).expect("openapi should serialize");
        let paths = openapi["paths"].as_object().expect("paths should exist");
        let routes = contract["routes"]
            .as_array()
            .expect("contract routes should be an array");

        for route in routes {
            if route["openapi"].as_bool() != Some(true) {
                continue;
            }
            let path = route["path"]
                .as_str()
                .expect("contract route path should be a string");
            let method = route["method"]
                .as_str()
                .expect("contract route method should be a string");
            assert!(
                paths
                    .get(path)
                    .and_then(|operations| operations.get(method))
                    .is_some(),
                "{method} {path} from the audio contract should be documented"
            );
        }
    }

    #[test]
    fn openapi_marks_stable_and_preview_methods() {
        let openapi = serde_json::to_value(document()).expect("openapi should serialize");
        let paths = openapi["paths"].as_object().expect("paths should exist");

        let expected = [
            ("/v1/models", "get"),
            ("/v1/models/{model}", "get"),
            ("/v1/chat/completions", "post"),
            ("/v1/audio/speech", "post"),
            ("/v1/audio/transcriptions", "post"),
            ("/v1/audio/align", "post"),
            ("/v1/responses", "post"),
            ("/v1/responses/{response_id}", "get"),
            ("/v1/responses/{response_id}", "delete"),
            ("/v1/responses/{response_id}/cancel", "post"),
            ("/v1/responses/{response_id}/input_items", "get"),
        ];

        for (path, method) in expected {
            assert!(
                paths
                    .get(path)
                    .and_then(|operations| operations.get(method))
                    .is_some(),
                "{method} {path} should be documented"
            );
        }

        let preview_paths: HashSet<&str> = [
            "/v1/responses",
            "/v1/responses/{response_id}",
            "/v1/responses/{response_id}/cancel",
            "/v1/responses/{response_id}/input_items",
        ]
        .into_iter()
        .collect();

        for path in preview_paths {
            let operations = paths.get(path).expect("preview path should exist");
            let has_compatible_tag = operations
                .as_object()
                .expect("operations should be an object")
                .values()
                .any(|operation| {
                    operation["tags"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .any(|tag| tag.as_str() == Some("OpenAI Compatible"))
                });
            assert!(
                has_compatible_tag,
                "{path} should be tagged OpenAI Compatible"
            );
        }
    }

    #[test]
    fn openapi_documents_alignment_json_and_multipart_request_bodies() {
        let openapi = document();
        let content = openapi["paths"]["/v1/audio/align"]["post"]["requestBody"]["content"]
            .as_object()
            .expect("alignment request body content should exist");

        assert_eq!(
            content["application/json"]["schema"]["$ref"].as_str(),
            Some("#/components/schemas/AlignmentJsonRequest")
        );
        assert_eq!(
            content["multipart/form-data"]["schema"]["$ref"].as_str(),
            Some("#/components/schemas/AlignmentMultipartRequest")
        );
    }

    #[test]
    fn openapi_documents_transcription_json_and_multipart_request_bodies() {
        let openapi = document();
        let content = openapi["paths"]["/v1/audio/transcriptions"]["post"]["requestBody"]
            ["content"]
            .as_object()
            .expect("transcription request body content should exist");

        assert_eq!(
            content["application/json"]["schema"]["$ref"].as_str(),
            Some("#/components/schemas/TranscriptionJsonRequest")
        );
        assert_eq!(
            content["multipart/form-data"]["schema"]["$ref"].as_str(),
            Some("#/components/schemas/TranscriptionMultipartRequest")
        );

        let schemas = openapi["components"]["schemas"]
            .as_object()
            .expect("schemas should exist");
        for field in [
            "prompt",
            "target_language",
            "keywords",
            "max_tokens",
            "temperature",
        ] {
            assert!(
                schemas["TranscriptionJsonRequest"]["properties"]
                    .get(field)
                    .is_some(),
                "TranscriptionJsonRequest should document {field}"
            );
            assert!(
                schemas["TranscriptionMultipartRequest"]["properties"]
                    .get(field)
                    .is_some(),
                "TranscriptionMultipartRequest should document {field}"
            );
        }
    }

    #[test]
    fn openapi_documents_speech_text_job_translation_and_keywords() {
        let openapi = document();
        let content = openapi["paths"]["/v1/speech-to-text/jobs"]["post"]["requestBody"]["content"]
            .as_object()
            .expect("job request body content should exist");
        for content_type in ["application/json", "multipart/form-data"] {
            let properties = &content[content_type]["schema"]["properties"];
            assert_eq!(
                properties["target_language"]["type"].as_str(),
                Some("string")
            );
            assert_eq!(properties["keywords"]["type"].as_str(), Some("array"));
        }
    }

    #[test]
    fn openapi_documents_speech_text_job_generate_summary_field() {
        let openapi = document();
        let content = openapi["paths"]["/v1/speech-to-text/jobs"]["post"]["requestBody"]["content"]
            .as_object()
            .expect("speech-text create request body content should exist");

        for content_type in ["application/json", "multipart/form-data"] {
            let generate_summary =
                &content[content_type]["schema"]["properties"]["generate_summary"];
            assert_eq!(
                generate_summary["type"].as_str(),
                Some("boolean"),
                "{content_type} generate_summary should be boolean"
            );
            assert_eq!(
                generate_summary["default"].as_bool(),
                Some(false),
                "{content_type} generate_summary should default false"
            );
        }
    }

    #[test]
    fn openapi_wires_preview_route_groups_for_scalar_sidebar() {
        let openapi = document();
        let tags = openapi["tags"].as_array().expect("tags should exist");
        let tag_names: HashSet<&str> = tags.iter().filter_map(|tag| tag["name"].as_str()).collect();

        for tag in [
            "Runtime",
            "OpenAI Compatible",
            "Admin",
            "Speech to Text",
            "Diarization",
            "Text to Speech",
            "Studio",
            "Chat",
            "Voice",
            "Media",
            "Preferences",
            "Realtime",
            "Reference",
        ] {
            assert!(tag_names.contains(tag), "{tag} tag should exist");
        }
        for legacy_tag in [
            "openai-compatible",
            "openai-preview",
            "openai-style-preview",
            "speech-text-workflows",
            "speech-generation-workflows",
            "studio-workflows",
            "chat-agent-workflows",
            "voice-workflows",
        ] {
            assert!(
                !tag_names.contains(legacy_tag),
                "{legacy_tag} tag should not remain"
            );
        }

        let paths = openapi["paths"].as_object().expect("paths should exist");
        let expected = [
            (
                "/v1/admin/models/{variant}/download/progress",
                "get",
                "Admin",
            ),
            (
                "/v1/speech-to-text/jobs/{record_id}/reruns",
                "post",
                "Speech to Text",
            ),
            ("/v1/diarizations/{record_id}/reruns", "post", "Diarization"),
            (
                "/v1/text-to-speech/{record_id}/audio",
                "get",
                "Text to Speech",
            ),
            (
                "/v1/studio/projects/{project_id}/segments",
                "post",
                "Studio",
            ),
            ("/v1/chat/threads/{thread_id}/messages", "get", "Chat"),
            ("/v1/voice/profile", "patch", "Voice"),
            ("/v1/voice/sessions", "post", "Voice"),
            ("/v1/voice/sessions/{session_id}/turns", "get", "Voice"),
            ("/v1/media/{path}", "get", "Media"),
            ("/v1/media", "post", "Media"),
            ("/v1/preferences/analytics", "put", "Preferences"),
            ("/v1/voice/realtime/ws", "get", "Realtime"),
            ("/openapi.json", "get", "Reference"),
            ("/docs", "get", "Reference"),
            ("/docs/scalar.js", "get", "Reference"),
        ];

        for (path, method, tag) in expected {
            let operation = paths
                .get(path)
                .and_then(|operations| operations.get(method))
                .unwrap_or_else(|| panic!("{method} {path} should be documented"));
            let has_tag = operation["tags"]
                .as_array()
                .into_iter()
                .flatten()
                .any(|actual| actual.as_str() == Some(tag));
            assert!(has_tag, "{method} {path} should be tagged {tag}");
        }

        for removed_path in [
            "/v1/text-to-speech-generations",
            "/v1/voice-design-generations",
            "/v1/voice-clone-generations",
            "/v1/transcriptions/jobs",
            "/v1/transcription/realtime/ws",
            "/v1/audio/diarize",
            "/v1/audio/diarizations",
        ] {
            assert!(
                !paths.contains_key(removed_path),
                "{removed_path} should not be documented"
            );
        }

        for operation in paths.values().flat_map(|path| {
            path.as_object()
                .into_iter()
                .flat_map(|operations| operations.values())
        }) {
            for tag in operation["tags"].as_array().into_iter().flatten() {
                let tag = tag.as_str().expect("operation tags should be strings");
                assert!(!tag.contains('-'), "{tag} should not contain hyphens");
            }
        }
    }

    #[test]
    fn openapi_types_admin_model_discovery_contract() {
        let openapi = document();
        let schemas = openapi["components"]["schemas"]
            .as_object()
            .expect("schemas should exist");

        for schema in [
            "AdminModelsResponse",
            "AdminModelInfo",
            "AdminModelRouteCapabilities",
            "AdminSpeechModelCapabilities",
            "AdminModelActionResponse",
            "AdminModelDownloadProgressEvent",
        ] {
            assert!(schemas.contains_key(schema), "{schema} schema should exist");
        }

        let paths = openapi["paths"].as_object().expect("paths should exist");
        assert_eq!(
            paths["/v1/admin/models"]["get"]["responses"]["200"]["content"]["application/json"]
                ["schema"]["$ref"]
                .as_str(),
            Some("#/components/schemas/AdminModelsResponse")
        );
        assert_eq!(
            paths["/v1/admin/models/{variant}/download/progress"]["get"]["responses"]["200"]
                ["content"]["text/event-stream"]["schema"]["$ref"]
                .as_str(),
            Some("#/components/schemas/AdminModelDownloadProgressEvent")
        );
    }

    #[test]
    fn openapi_uses_action_first_sidebar_summaries() {
        let openapi = document();
        let paths = openapi["paths"].as_object().expect("paths should exist");

        let expected = [
            ("/v1/audio/speech", "post", "Create speech"),
            ("/v1/responses/{response_id}", "get", "Get response"),
            ("/v1/speech-to-text/jobs", "get", "List speech-to-text jobs"),
            (
                "/v1/speech-to-text/jobs",
                "post",
                "Create speech-to-text job",
            ),
            ("/v1/diarizations", "get", "List diarization records"),
            ("/v1/diarizations", "post", "Create diarization record"),
            (
                "/v1/diarizations/{record_id}",
                "put",
                "Replace diarization record",
            ),
            ("/v1/text-to-speech", "get", "List text-to-speech records"),
            (
                "/v1/text-to-speech/{record_id}",
                "delete",
                "Delete text-to-speech record",
            ),
            ("/v1/voices/{voice_id}", "get", "Get saved voice"),
            (
                "/v1/studio/projects/{project_id}/audio",
                "get",
                "Download Studio project audio",
            ),
            (
                "/v1/chat/threads/{thread_id}/messages",
                "post",
                "Create chat message",
            ),
            (
                "/v1/voice/realtime/ws",
                "get",
                "Open voice realtime WebSocket",
            ),
        ];

        for (path, method, summary) in expected {
            let actual = paths
                .get(path)
                .and_then(|operations| operations.get(method))
                .and_then(|operation| operation["summary"].as_str())
                .unwrap_or_else(|| panic!("{method} {path} should have a summary"));
            assert_eq!(actual, summary, "{method} {path} summary should match");
        }

        let allowed_prefixes: HashSet<&str> = [
            "Cancel",
            "Check",
            "Clear",
            "Complete",
            "Create",
            "Delete",
            "Download",
            "Get",
            "List",
            "Load",
            "Merge",
            "Open",
            "Pin",
            "Regenerate",
            "Render",
            "Reorder",
            "Repair",
            "Replace",
            "Reset",
            "Restore",
            "Rerun",
            "Split",
            "Start",
            "Stream",
            "Unload",
            "Unpin",
            "Update",
        ]
        .into_iter()
        .collect();

        for (path, operations) in paths {
            for (method, operation) in operations
                .as_object()
                .expect("path operations should be an object")
            {
                let summary = operation["summary"]
                    .as_str()
                    .unwrap_or_else(|| panic!("{method} {path} should have a summary"));
                assert!(
                    !summary.starts_with('/'),
                    "{method} {path} should not use a raw path as the sidebar label"
                );
                assert!(
                    !summary.contains('{'),
                    "{method} {path} should not expose path parameters in the sidebar label"
                );
                let first_word = summary
                    .split_whitespace()
                    .next()
                    .expect("summary should not be empty");
                assert!(
                    allowed_prefixes.contains(first_word),
                    "{method} {path} summary should start with an approved action verb: {summary}"
                );
            }
        }
    }

    #[test]
    fn openapi_omits_legacy_sidebar_routes() {
        let openapi = document();
        let paths = openapi["paths"].as_object().expect("paths should exist");

        for legacy_path in [
            "/v1/audio/diarize",
            "/v1/audio/diarizations",
            "/v1/transcriptions",
            "/v1/transcriptions/{record_id}",
            "/v1/transcriptions/{record_id}/audio",
            "/v1/transcriptions/{record_id}/summary/regenerate",
        ] {
            assert!(
                !paths.contains_key(legacy_path),
                "{legacy_path} should not be documented in OpenAPI"
            );
        }
    }
}

#[derive(Debug, Serialize, ToSchema)]
pub struct ChatTiming {
    pub queue_wait_ms: f64,
    pub prefill_ms: f64,
    /// Sum of physical batch service time, not wall time.
    pub decode_ms: f64,
    /// First entered decode dispatch registration to last durable token commit.
    pub decode_wall_ms: Option<f64>,
    pub decode_tokens: Option<usize>,
    pub post_first_token_ms: Option<f64>,
    pub ttft_ms: Option<f64>,
    pub total_ms: f64,
    pub prefill_steps: u32,
    pub decode_steps: u32,
    pub media_decode_ms: Option<f64>,
    pub normalization_ms: Option<f64>,
    pub sampling_ms: Option<f64>,
    pub codec_ms: Option<f64>,
    pub postprocess_ms: Option<f64>,
}

//! An admin's operations on one tenant's stored data:
//! `POST /v1/admin/tenants/{tenant_scope}/purge|export|reassign` queue an
//! operation the tenant data worker runs (`202`), and
//! `/v1/admin/tenant-operations/{id}` follows it (`GET`), downloads an
//! export's archive (`GET …/archive`) or cancels it (`POST …/cancel`).
//! Only an admin may call them; anyone else gets `403`.

use std::collections::BTreeMap;

use axum::body::Body;
use axum::extract::{Extension, Path, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use izwi_hooks::TenantScope;
use serde::{Deserialize, Serialize};
use tokio::io::AsyncReadExt;

use crate::api::request_context::RequestContext;
use crate::error::{store_api_error, ApiError, ErrorClass};
use crate::state::AppState;
use crate::tenant_data::{
    export::archive_ready, FamilyProgress, NewTenantOperation, TenantFamily, TenantOperation,
    TenantOperationKind, TenantOperationStatus,
};
use crate::usage::PrincipalSnapshot;

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PurgeTenantRequest {
    /// Count what would be deleted, and delete nothing.
    #[serde(default)]
    pub dry_run: bool,
    /// The families to purge; every family when absent.
    #[serde(default)]
    pub families: Option<Vec<String>>,
    /// The tenant id the scope is the digest of, passed to the hooks.
    #[serde(default)]
    pub tenant_id: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExportTenantRequest {
    #[serde(default)]
    pub families: Option<Vec<String>>,
    #[serde(default)]
    pub tenant_id: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReassignTenantRequest {
    /// The scope the records move to.
    pub to_tenant_scope: String,
    #[serde(default)]
    pub families: Option<Vec<String>>,
    #[serde(default)]
    pub dry_run: bool,
}

/// An operation as the routes answer it.
#[derive(Debug, Serialize)]
pub struct TenantOperationResponse {
    pub id: String,
    pub object: &'static str,
    pub kind: TenantOperationKind,
    pub tenant_scope: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub target_scope: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tenant_id: Option<String>,
    pub families: Vec<TenantFamily>,
    pub dry_run: bool,
    pub status: TenantOperationStatus,
    /// Each family's progress: rows and media objects deleted, exported or
    /// moved (counted, for a dry run), and why a family was skipped.
    pub counts: BTreeMap<TenantFamily, FamilyProgress>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    /// An export's archive can be downloaded from `…/archive`.
    pub archive_available: bool,
    pub cancel_requested: bool,
    pub created_at: i64,
    pub updated_at: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finished_at: Option<i64>,
    /// When an export's archive, and the operation, are deleted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expires_at: Option<i64>,
}

impl From<TenantOperation> for TenantOperationResponse {
    fn from(operation: TenantOperation) -> Self {
        Self {
            archive_available: archive_ready(operation.status, operation.archive_key.as_deref()),
            id: operation.id,
            object: "tenant_operation",
            kind: operation.kind,
            tenant_scope: operation.tenant_scope,
            target_scope: operation.target_scope,
            tenant_id: operation.tenant_id,
            families: operation.families,
            dry_run: operation.dry_run,
            status: operation.status,
            counts: operation.counts,
            error: operation.error,
            cancel_requested: operation.cancel_requested,
            created_at: operation.created_at,
            updated_at: operation.updated_at,
            finished_at: operation.finished_at,
            expires_at: operation.expires_at,
        }
    }
}

/// A body that may be empty: an empty one is the defaults.
fn optional_json<T: Default + serde::de::DeserializeOwned>(body: &[u8]) -> Result<T, ApiError> {
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(T::default());
    }
    serde_json::from_slice(body)
        .map_err(|err| ApiError::bad_request(format!("The request body is not valid: {err}")))
}

fn require_admin(ctx: &RequestContext) -> Result<(), ApiError> {
    if ctx.is_admin() {
        Ok(())
    } else {
        Err(ApiError::forbidden("Only an admin can manage tenant data."))
    }
}

fn scope_param(param: &'static str, raw: &str) -> Result<TenantScope, ApiError> {
    TenantScope::parse(raw).ok_or_else(|| {
        ApiError::invalid_param(
            param,
            "A tenant scope is `anonymous` or a 64-character lowercase hex digest.",
        )
    })
}

/// The scope `tenant_id` names must be the one in the path.
fn check_tenant_id(scope: &TenantScope, tenant_id: Option<&str>) -> Result<(), ApiError> {
    match tenant_id {
        Some(id) if id.is_empty() || TenantScope::for_tenant(id) != *scope => Err(
            ApiError::invalid_param("tenant_id", "`tenant_id` does not name this tenant scope."),
        ),
        _ => Ok(()),
    }
}

fn families(requested: Option<Vec<String>>) -> Result<Vec<TenantFamily>, ApiError> {
    let Some(requested) = requested else {
        return Ok(TenantFamily::ALL.to_vec());
    };
    if requested.is_empty() {
        return Err(ApiError::invalid_param(
            "families",
            "Name at least one family.",
        ));
    }
    let mut families = requested
        .iter()
        .map(|name| {
            TenantFamily::parse(name).ok_or_else(|| {
                ApiError::invalid_param("families", format!("Unknown family `{name}`."))
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    families.sort();
    families.dedup();
    Ok(families)
}

async fn queue(
    state: &AppState,
    ctx: &RequestContext,
    operation: NewTenantOperation,
) -> Result<Response, ApiError> {
    let fences = operation.kind == TenantOperationKind::Purge && !operation.dry_run;
    let operation = state
        .batch_runtime_store
        .create_tenant_operation(operation)
        .await
        .map_err(|err| store_api_error(err, "Failed to queue the tenant operation"))?;
    if fences {
        state.tenant_write_fence.invalidate();
    }
    state.tenant_data_wake.notify_one();
    tracing::info!(
        operation = %operation.id,
        kind = operation.kind.as_str(),
        principal = %ctx.principal.id,
        "Tenant data operation queued"
    );
    Ok((
        StatusCode::ACCEPTED,
        Json(TenantOperationResponse::from(operation)),
    )
        .into_response())
}

/// `POST /v1/admin/tenants/{tenant_scope}/purge`: delete the tenant's
/// records, family by family; while it runs the tenant's writes get `409`.
pub async fn purge_tenant(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(tenant_scope): Path<String>,
    body: axum::body::Bytes,
) -> Result<Response, ApiError> {
    require_admin(&ctx)?;
    let request: PurgeTenantRequest = optional_json(&body)?;
    let scope = scope_param("tenant_scope", &tenant_scope)?;
    check_tenant_id(&scope, request.tenant_id.as_deref())?;
    queue(
        &state,
        &ctx,
        NewTenantOperation {
            kind: TenantOperationKind::Purge,
            tenant_scope: scope.as_str().to_string(),
            target_scope: None,
            tenant_id: request.tenant_id,
            families: families(request.families)?,
            dry_run: request.dry_run,
            requested_by: Some(PrincipalSnapshot::of(&ctx.principal)),
        },
    )
    .await
}

/// `POST /v1/admin/tenants/{tenant_scope}/export`: write the tenant's
/// records and media to an archive.
pub async fn export_tenant(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(tenant_scope): Path<String>,
    body: axum::body::Bytes,
) -> Result<Response, ApiError> {
    require_admin(&ctx)?;
    let request: ExportTenantRequest = optional_json(&body)?;
    let scope = scope_param("tenant_scope", &tenant_scope)?;
    check_tenant_id(&scope, request.tenant_id.as_deref())?;
    queue(
        &state,
        &ctx,
        NewTenantOperation {
            kind: TenantOperationKind::Export,
            tenant_scope: scope.as_str().to_string(),
            target_scope: None,
            tenant_id: request.tenant_id,
            families: families(request.families)?,
            dry_run: false,
            requested_by: Some(PrincipalSnapshot::of(&ctx.principal)),
        },
    )
    .await
}

/// `POST /v1/admin/tenants/{tenant_scope}/reassign`: move the tenant's
/// records to another scope (records stored before tenants, in
/// `anonymous`, to the tenant they belong to).
pub async fn reassign_tenant(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(tenant_scope): Path<String>,
    body: axum::body::Bytes,
) -> Result<Response, ApiError> {
    require_admin(&ctx)?;
    let request: ReassignTenantRequest = serde_json::from_slice(&body)
        .map_err(|err| ApiError::bad_request(format!("The request body is not valid: {err}")))?;
    let scope = scope_param("tenant_scope", &tenant_scope)?;
    let target = scope_param("to_tenant_scope", &request.to_tenant_scope)?;
    if target == scope {
        return Err(ApiError::invalid_param(
            "to_tenant_scope",
            "The records are already in this scope.",
        ));
    }
    queue(
        &state,
        &ctx,
        NewTenantOperation {
            kind: TenantOperationKind::Reassign,
            tenant_scope: scope.as_str().to_string(),
            target_scope: Some(target.as_str().to_string()),
            tenant_id: None,
            families: families(request.families)?,
            dry_run: request.dry_run,
            requested_by: Some(PrincipalSnapshot::of(&ctx.principal)),
        },
    )
    .await
}

async fn load(state: &AppState, id: &str) -> Result<TenantOperation, ApiError> {
    state
        .batch_runtime_store
        .get_tenant_operation(id)
        .await
        .map_err(|err| store_api_error(err, "Failed to read the tenant operation"))?
        .ok_or_else(|| ApiError::not_found(format!("No tenant operation `{id}`.")))
}

/// `GET /v1/admin/tenant-operations/{id}`.
pub async fn get_tenant_operation(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(id): Path<String>,
) -> Result<Json<TenantOperationResponse>, ApiError> {
    require_admin(&ctx)?;
    Ok(Json(load(&state, &id).await?.into()))
}

/// `POST /v1/admin/tenant-operations/{id}/cancel`: a queued operation ends
/// at once; a running one stops after its current batch.
pub async fn cancel_tenant_operation(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(id): Path<String>,
) -> Result<Json<TenantOperationResponse>, ApiError> {
    require_admin(&ctx)?;
    load(&state, &id).await?;
    let operation = state
        .batch_runtime_store
        .cancel_tenant_operation(&id)
        .await
        .map_err(|err| store_api_error(err, "Failed to cancel the tenant operation"))?
        .ok_or_else(|| ApiError::not_found(format!("No tenant operation `{id}`.")))?;
    if operation.kind == TenantOperationKind::Purge {
        state.tenant_write_fence.invalidate();
    }
    Ok(Json(operation.into()))
}

/// `GET /v1/admin/tenant-operations/{id}/archive`: a finished export's
/// archive (`application/gzip`, a `tar.gz`).
pub async fn get_tenant_operation_archive(
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    require_admin(&ctx)?;
    let operation = load(&state, &id).await?;
    if operation.kind != TenantOperationKind::Export {
        return Err(ApiError::not_found(format!(
            "Tenant operation `{id}` has no archive."
        )));
    }
    if !operation.status.is_terminal() {
        return Err(ApiError::of(
            ErrorClass::Conflict,
            "The export is not finished yet.",
        ));
    }
    let Some(key) = operation
        .archive_key
        .as_deref()
        .filter(|_| archive_ready(operation.status, operation.archive_key.as_deref()))
    else {
        return Err(ApiError::not_found(format!(
            "Tenant operation `{id}` has no archive."
        )));
    };
    let stored = crate::persistence::read_media_stream(
        &state.media_storage,
        key,
        crate::persistence::tenant_media_metadata(&operation.tenant_scope),
    )
    .await
    .map_err(|err| {
        if err.is_not_found() {
            ApiError::not_found(format!("Tenant operation `{id}` has no archive."))
        } else {
            ApiError::internal(format!("Failed to read the export archive: {err}"))
        }
    })?;
    let mut reader = stored.reader;
    let stream = async_stream::stream! {
        let mut chunk = vec![0u8; 64 * 1024];
        loop {
            match reader.read(&mut chunk).await {
                Ok(0) => break,
                Ok(read) => yield Ok(bytes::Bytes::copy_from_slice(&chunk[..read])),
                Err(err) => {
                    yield Err(err);
                    break;
                }
            }
        }
    };
    Response::builder()
        .header(header::CONTENT_TYPE, "application/gzip")
        .header(
            header::CONTENT_DISPOSITION,
            format!("attachment; filename=\"izwi-export-{id}.tar.gz\""),
        )
        .body(Body::from_stream(stream))
        .map_err(|err| ApiError::internal(format!("Failed to build the archive response: {err}")))
}

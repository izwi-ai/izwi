//! Local administrative API namespace.

pub mod models;
pub mod tenant_scopes;
pub mod tenants;

use axum::{routing::get, Router};

use crate::state::AppState;

pub fn router() -> Router<AppState> {
    Router::new()
        .route("/admin/models", get(models::list_models))
        .route(
            "/admin/models/{variant}/download",
            axum::routing::post(models::download_model),
        )
        .route(
            "/admin/models/{variant}/download/progress",
            get(models::download_progress_stream),
        )
        .route(
            "/admin/models/{variant}/download/cancel",
            axum::routing::post(models::cancel_download),
        )
        .route(
            "/admin/models/{variant}/load",
            axum::routing::post(models::load_model),
        )
        .route(
            "/admin/models/{variant}/unload",
            axum::routing::post(models::unload_model),
        )
        .route(
            "/admin/models/{variant}/pin",
            axum::routing::post(models::pin_model),
        )
        .route(
            "/admin/models/{variant}/unpin",
            axum::routing::post(models::unpin_model),
        )
        .route("/admin/storage", get(models::storage))
        .route(
            "/admin/tenant-scopes/repair",
            axum::routing::post(tenant_scopes::repair_tenant_scopes),
        )
        .route(
            "/admin/tenants/{tenant_scope}/purge",
            axum::routing::post(tenants::purge_tenant),
        )
        .route(
            "/admin/tenants/{tenant_scope}/export",
            axum::routing::post(tenants::export_tenant),
        )
        .route(
            "/admin/tenants/{tenant_scope}/reassign",
            axum::routing::post(tenants::reassign_tenant),
        )
        .route(
            "/admin/tenant-operations/{id}",
            get(tenants::get_tenant_operation),
        )
        .route(
            "/admin/tenant-operations/{id}/archive",
            get(tenants::get_tenant_operation_archive),
        )
        .route(
            "/admin/tenant-operations/{id}/cancel",
            axum::routing::post(tenants::cancel_tenant_operation),
        )
        .route(
            "/admin/models/{variant}",
            get(models::get_model_info).delete(models::delete_model),
        )
}

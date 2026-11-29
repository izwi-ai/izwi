use axum::{
    extract::Request,
    http::{header, HeaderValue, StatusCode},
    middleware,
    response::Response,
    routing::{get, MethodRouter},
    Router,
};
use izwi_core::ServeRuntimeConfig;
use std::time::Duration;
use tower::ServiceBuilder;
use tower_http::classify::ServerErrorsFailureClass;
use tower_http::cors::{Any, CorsLayer};
use tower_http::services::{ServeDir, ServeFile};
use tower_http::set_header::SetResponseHeaderLayer;
use tower_http::trace::TraceLayer;
use tracing::{field, info, info_span, warn, Span};

use crate::api::request_context::{attach_enterprise_request_context, RequestTrace};
use crate::api::web_ui::{has_built_in_ui, select_ui_source, serve_built_in_ui, UiSource};
use crate::local_security::{guard_local_request, LocalRequestGuard};
use crate::logging::{SERVICE_NAME, SERVICE_VERSION};
use crate::state::AppState;

/// Seconds a client should wait before retrying a `429`. Admission slots
/// and quota free up as other requests finish, which is usually within
/// seconds.
const TOO_MANY_REQUESTS_RETRY_AFTER_SECS: &str = "5";

pub(crate) const DESKTOP_CORS_ORIGINS: &[&str] = &[
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
];

/// The web UI's Content-Security-Policy: scripts only from this origin;
/// styles also inline (Tailwind and component libraries inject them); audio,
/// images and downloads also through blob: and data: URLs; no plugins, no
/// framing. An injected script cannot load code or send data elsewhere.
const UI_CONTENT_SECURITY_POLICY: &str = "default-src 'self'; script-src 'self'; \
     style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; \
     media-src 'self' data: blob:; font-src 'self' data:; connect-src 'self' blob:; \
     worker-src 'self' blob:; object-src 'none'; base-uri 'self'; form-action 'self'; \
     frame-ancestors 'none'";

async fn api_not_found() -> StatusCode {
    StatusCode::NOT_FOUND
}

/// Create the main API router.
pub fn create_router(state: AppState, serve_config: &ServeRuntimeConfig) -> Router {
    let middleware_state = state.clone();
    let trace_layer = TraceLayer::new_for_http()
        .make_span_with(|request: &Request| {
            // Resolved by the request-context middleware outside this layer.
            let trace = RequestTrace::of(request).unwrap_or_else(RequestTrace::detached);
            let request_id = request
                .headers()
                .get("x-request-id")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("-");
            info_span!(
                "http_request",
                service = SERVICE_NAME,
                version = SERVICE_VERSION,
                method = %request.method(),
                path = %request.uri().path(),
                uri = %request.uri(),
                correlation_id = %request_id,
                trace_id = %trace.trace_id(),
                span_id = %trace.span_id(),
                parent_span_id = %trace.parent_span_id(),
                status = field::Empty,
                latency_ms = field::Empty,
                error = field::Empty
            )
        })
        .on_response(|response: &Response, latency: Duration, span: &Span| {
            let status = response.status().as_u16();
            let latency_ms = latency.as_millis() as u64;
            span.record("status", status);
            span.record("latency_ms", latency_ms);
            info!(
                parent: span,
                service = SERVICE_NAME,
                version = SERVICE_VERSION,
                status,
                latency_ms,
                "HTTP request completed"
            );
        })
        .on_failure(
            |failure: ServerErrorsFailureClass, latency: Duration, span: &Span| {
                let latency_ms = latency.as_millis() as u64;
                span.record("latency_ms", latency_ms);
                span.record("error", field::display(&failure));
                warn!(
                    parent: span,
                    service = SERVICE_NAME,
                    version = SERVICE_VERSION,
                    error = %failure,
                    latency_ms,
                    "HTTP request failed"
                );
            },
        );

    let v1_routes = Router::new()
        .merge(crate::api::internal::router())
        .merge(crate::api::onboarding::router())
        .merge(crate::api::preferences::router())
        .merge(crate::api::chat::router())
        .merge(crate::api::jobs::router())
        .merge(crate::api::media::router())
        .merge(crate::api::transcription::router())
        .merge(crate::api::diarization::router())
        .merge(crate::api::speech_history::router())
        .merge(crate::api::studio::router())
        .merge(crate::api::saved_voices::router())
        .merge(crate::api::voice::router())
        .merge(crate::api::voice_realtime::router())
        .merge(crate::api::openai::router())
        .merge(crate::api::admin::router())
        .fallback(api_not_found);

    let app = Router::new()
        .route("/livez", get(crate::api::internal::probes::live_check))
        .route("/readyz", get(crate::api::internal::probes::ready_check))
        .route("/openapi.json", get(crate::api::openapi::openapi_json))
        .merge(crate::api::docs::router())
        .nest("/v1", v1_routes)
        // Compatibility mount for tooling that queries /internal/* directly.
        .nest("/internal", crate::api::internal::router())
        .with_state(state);

    let app = apply_ui_fallback(app, serve_config)
        .layer(trace_layer)
        // A tenant whose data is being purged writes nothing.
        .layer(middleware::from_fn_with_state(
            middleware_state.clone(),
            crate::tenant_data::fence::write_fence,
        ))
        // Inside the request context: handlers act as the request's caller,
        // and record routes pass data governance.
        .layer(middleware::from_fn_with_state(
            middleware_state.clone(),
            crate::enterprise_actions::enterprise_actions_layer,
        ))
        .layer(middleware::from_fn_with_state(
            middleware_state,
            attach_enterprise_request_context,
        ))
        .layer(middleware::from_fn_with_state(
            LocalRequestGuard::new(serve_config, &crate::env_config::tuning().local_exposure),
            guard_local_request,
        ))
        // On every response, rejections included, unless a handler chose
        // its own: no MIME sniffing, no Referer, no framing.
        .layer(SetResponseHeaderLayer::if_not_present(
            header::X_CONTENT_TYPE_OPTIONS,
            HeaderValue::from_static("nosniff"),
        ))
        .layer(SetResponseHeaderLayer::if_not_present(
            header::REFERRER_POLICY,
            HeaderValue::from_static("no-referrer"),
        ))
        .layer(SetResponseHeaderLayer::if_not_present(
            header::X_FRAME_OPTIONS,
            HeaderValue::from_static("DENY"),
        ))
        // A `429` (admission queue timeout, speech quota) says when to
        // come back, as a `503` does; a quota hook's refusal does not, since
        // a quota does not reset in seconds.
        .layer(SetResponseHeaderLayer::if_not_present(
            header::RETRY_AFTER,
            |response: &Response| {
                (response.status() == StatusCode::TOO_MANY_REQUESTS
                    && response
                        .extensions()
                        .get::<crate::error::QuotaExhausted>()
                        .is_none())
                .then(|| HeaderValue::from_static(TOO_MANY_REQUESTS_RETRY_AFTER_SECS))
            },
        ));
    // CORS is the outermost layer so browser preflights are answered before
    // authentication, which would otherwise reject them for lacking a key.
    apply_cors(app, serve_config)
}

fn apply_ui_fallback(app: Router, serve_config: &ServeRuntimeConfig) -> Router {
    if !serve_config.ui_enabled {
        return app;
    }
    let source = select_ui_source(&serve_config.ui_dir, has_built_in_ui());
    match &source {
        UiSource::Directory(ui_dir) => {
            info!(ui_dir = %ui_dir.display(), "Serving the web UI from a folder");
        }
        UiSource::BuiltIn => info!("Serving the web UI built into this server"),
        UiSource::Missing => warn!(
            ui_dir = %serve_config.ui_dir.display(),
            "No web UI to serve: the UI folder has no index.html and this build has no \
             built-in UI. Build it with `npm --prefix ui run build`, set IZWI_UI_DIR, or \
             pass --no-ui"
        ),
    }
    apply_ui_source(app, source)
}

fn apply_ui_source(app: Router, source: UiSource) -> Router {
    let content_security_policy = SetResponseHeaderLayer::overriding(
        header::CONTENT_SECURITY_POLICY,
        HeaderValue::from_static(UI_CONTENT_SECURITY_POLICY),
    );
    match source {
        UiSource::Directory(ui_dir) => {
            let index_path = ui_dir.join("index.html");
            app.fallback_service(
                ServiceBuilder::new()
                    .layer(content_security_policy)
                    .service(ServeDir::new(ui_dir).fallback(ServeFile::new(index_path))),
            )
        }
        UiSource::BuiltIn => {
            // GET and HEAD only, like the folder service: other methods get 405.
            let built_in: MethodRouter = get(serve_built_in_ui);
            app.fallback_service(
                ServiceBuilder::new()
                    .layer(content_security_policy)
                    .service(built_in),
            )
        }
        UiSource::Missing => app,
    }
}

fn apply_cors(app: Router, serve_config: &ServeRuntimeConfig) -> Router {
    match build_cors_layer(serve_config) {
        Some(cors_layer) => app.layer(cors_layer),
        None => app,
    }
}

fn build_cors_layer(serve_config: &ServeRuntimeConfig) -> Option<CorsLayer> {
    let layer = CorsLayer::new().allow_methods(Any).allow_headers(Any);
    if serve_config.cors_enabled
        && (serve_config.cors_origins.is_empty()
            || serve_config.cors_origins.iter().any(|origin| origin == "*"))
    {
        return Some(layer.allow_origin(Any));
    }

    let mut allowed_origins: Vec<HeaderValue> = DESKTOP_CORS_ORIGINS
        .iter()
        .map(|origin| HeaderValue::from_static(origin))
        .collect();

    if serve_config.cors_enabled {
        for origin in &serve_config.cors_origins {
            match HeaderValue::from_str(origin) {
                Ok(value) => {
                    if !allowed_origins.contains(&value) {
                        allowed_origins.push(value);
                    }
                }
                Err(_) => {
                    warn!("Ignoring invalid CORS origin '{}'", origin);
                }
            }
        }
    }

    if allowed_origins.is_empty() {
        warn!("Desktop CORS allowlist is empty; disabling CORS");
        None
    } else {
        Some(layer.allow_origin(allowed_origins))
    }
}

#[cfg(test)]
#[path = "router_tests.rs"]
mod tests;

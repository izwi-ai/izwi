#[path = "route_group.rs"]
mod route_group;
#[path = "speech_admission.rs"]
mod speech_admission;
#[path = "usage.rs"]
pub mod usage;
#[path = "websocket_session.rs"]
mod websocket_session;

pub use route_group::RouteGroup;
pub use usage::{
    authorize_model, commit_quota_usage, commit_usage, evaluate_quota, policy_unavailable,
    InferenceCheck, InferenceUsage, ModelCheck, QuotaRefusal, UsageCell, UsageOutcome,
    UsageReporter,
};
pub use websocket_session::WebSocketSession;

use axum::extract::Request;
use axum::extract::State;
use axum::extract::{ConnectInfo, MatchedPath};
use axum::http::{header, HeaderValue, StatusCode};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use http_body::Body as _;
use izwi_hooks::{
    AuditCategory, AuditEvent, AuditOutcome, AuthorizationRequest, EnterpriseAction, HeaderPair,
    HookError, HookMetadata, ObservabilityEvent, ObservabilityEventKind, Principal,
    RequestEnvelope, ResourceDescriptor, TenantScope,
};
use izwi_serving_protocol::{trace::hex, TraceContext, TRACEPARENT_HEADER};
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tracing::warn;
use uuid::Uuid;

use crate::error::with_request_id;
use crate::gateway::GatewayState;
use crate::gateway_security::MAX_GATEWAY_REQUEST_ID_BYTES;

const REQUEST_ID_HEADER: &str = "x-request-id";
/// Names the gateway caller's tenant on every request the gateway relays to
/// an izwi-server, which sees the gateway as one caller (the upstream API
/// key). A server that trusts it (`IZWI_TRUST_GATEWAY_TENANT_HEADER`) keeps
/// each tenant's files, batches and jobs apart. The gateway never relays a
/// client's copy.
pub const GATEWAY_TENANT_HEADER: &str = "x-izwi-gateway-tenant";
/// How long the request middleware waits for the auth and policy hooks.
const MAX_AUTH_HOOK_TIME: Duration = Duration::from_secs(2);
const MAX_POLICY_HOOK_TIME: Duration = Duration::from_secs(2);
const MAX_GATEWAY_HEADER_COUNT: usize = 128;

/// A principal the server resolved before its request middleware ran (a
/// realtime client secret it minted names the principal that minted it).
/// The middleware takes it instead of asking the auth hook. Only server code
/// inserts request extensions, so no client can supply one.
#[derive(Clone, Debug)]
pub struct PreauthenticatedPrincipal(pub Principal);
const MAX_GATEWAY_HEADER_BYTES: usize = 32 * 1024;
const MAX_GATEWAY_HEADER_VALUE_BYTES: usize = 8 * 1024;

#[derive(Clone, Debug)]
pub struct RequestContext {
    pub correlation_id: String,
    pub principal: Principal,
    /// Receiver-local ingress time used to preserve the original end-to-end
    /// request budget when work crosses another process boundary.
    received_at: Instant,
    /// How a streamed answer ended in-band; the request audit reads it when
    /// the body ends, since the HTTP status was sent before the stream ran.
    pub stream_outcome: StreamOutcome,
    /// This process's span of the request's W3C trace: the parent of every
    /// worker call made for it.
    pub trace: TraceContext,
    /// The speech quota slot of a speech WebSocket request
    /// (`/v1/audio/speech/stream`, `/v1/realtime`). The handler keeps it for
    /// as long as the socket is open; dropping it frees the slot.
    pub speech_connection: Option<SpeechConnection>,
    /// The WebSocket session this request opens, when it asks for an
    /// upgrade. The socket's handler keeps it for as long as the socket is
    /// open, counts the audio it carries and names why it closed; the
    /// request's audit and the session-end events are recorded when it ends.
    pub session: Option<WebSocketSession>,
    /// The scope of work done for a tenant with no request behind it
    /// ([`Self::for_scope`]). Only this process sets it; no hook or request
    /// can.
    scope_override: Option<TenantScope>,
    /// Whether the caller may reach every tenant's records: a principal with
    /// the `admin` role, or the local anonymous principal of a server that
    /// trusts no gateway (a single-user install owns everything).
    admin: bool,
    /// The route template the request matched (`/v1/audio/speech`), for the
    /// hooks; `None` for work no request is behind.
    route: Option<String>,
}

/// A slot of the speech quota held by an open speech WebSocket.
#[derive(Clone)]
pub struct SpeechConnection {
    _permit: Arc<speech_admission::Permit>,
}

impl std::fmt::Debug for SpeechConnection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SpeechConnection")
    }
}

impl RequestContext {
    pub fn new(correlation_id: String, principal: Principal) -> Self {
        Self {
            correlation_id,
            principal,
            received_at: Instant::now(),
            stream_outcome: StreamOutcome::default(),
            trace: TraceContext::new_root(),
            speech_connection: None,
            session: None,
            scope_override: None,
            admin: false,
            route: None,
        }
    }

    pub fn with_trace(mut self, trace: TraceContext) -> Self {
        self.trace = trace;
        self
    }

    /// Whether the caller may reach every tenant's records.
    pub fn is_admin(&self) -> bool {
        self.admin
    }

    /// Mark the caller as an admin (or not).
    pub fn with_admin(mut self, admin: bool) -> Self {
        self.admin = admin;
        self
    }

    /// The route template the request matched.
    pub fn with_route(mut self, route: Option<String>) -> Self {
        self.route = route;
        self
    }

    /// The route template the request matched (`/v1/audio/speech`).
    pub fn route(&self) -> Option<&str> {
        self.route.as_deref()
    }

    /// When the request arrived, before authentication: hook time counts
    /// against the request's budget.
    pub fn with_received_at(mut self, received_at: Instant) -> Self {
        self.received_at = received_at;
        self
    }

    /// Scheduling identity comes exclusively from the authenticated extension.
    /// Legacy durable jobs and the local anonymous principal share None.
    pub fn tenant_key(&self) -> Option<[u8; 32]> {
        if let Some(scope) = &self.scope_override {
            return scope.key();
        }
        if self.principal.is_local_anonymous() {
            return None;
        }
        use sha2::{Digest, Sha256};
        Some(Sha256::digest(principal_namespace(&self.principal).as_bytes()).into())
    }

    /// The caller's tenant as the gateway names it to an izwi-server
    /// ([`GATEWAY_TENANT_HEADER`]): the digest of the namespace its quotas
    /// and leases use, so the keys of one tenant share their files and
    /// batches, and no tenant or principal name leaves the gateway.
    pub fn gateway_tenant(&self) -> String {
        use sha2::{Digest, Sha256};
        ::hex::encode(Sha256::digest(
            principal_namespace(&self.principal).as_bytes(),
        ))
    }

    /// The namespace this caller's stored records live in, derived only from
    /// authenticated identity: `anonymous` for the local anonymous principal,
    /// else the digest [`Self::tenant_key`] names. Every durable store keys
    /// its records by it, so one tenant sees the same records whichever key
    /// or route it uses.
    pub fn tenant_scope(&self) -> TenantScope {
        TenantScope::from_key(self.tenant_key())
    }

    /// The context of work done for `scope` with no request behind it (a
    /// queued render, a durable job's stage): it acts as the background
    /// principal but stores and reads under `scope`.
    pub fn for_scope(correlation_id: String, scope: TenantScope) -> Self {
        let mut context = Self::new(correlation_id, background_principal());
        context.scope_override = Some(scope);
        context
    }

    /// The WebSocket session of this request, for the socket's handler to
    /// keep until the socket closes.
    pub fn websocket_session(&self) -> WebSocketSession {
        self.session
            .clone()
            .unwrap_or_else(WebSocketSession::detached)
    }

    /// When this process received the request.
    pub fn received_at(&self) -> Instant {
        self.received_at
    }

    pub fn remaining_budget(&self, total: Duration) -> Option<Duration> {
        total.checked_sub(self.received_at.elapsed())
    }
}

/// This process's span for one incoming request, continuing the caller's
/// `traceparent` when it is valid and starting a trace otherwise.
#[derive(Clone, Copy, Debug)]
pub struct RequestTrace {
    pub context: TraceContext,
    parent_span_id: Option<[u8; 8]>,
}

impl RequestTrace {
    /// The request's trace, resolved once by the outermost middleware and
    /// kept in the request extensions for the layers inside it.
    pub fn resolve(req: &mut Request) -> Self {
        if let Some(trace) = req.extensions().get::<Self>() {
            return *trace;
        }
        let incoming = req
            .headers()
            .get(TRACEPARENT_HEADER)
            .and_then(|value| value.to_str().ok());
        let (context, parent_span_id) = TraceContext::continue_from(incoming);
        let trace = Self {
            context,
            parent_span_id,
        };
        req.extensions_mut().insert(trace);
        trace
    }

    /// A trace this process starts, for a request no middleware resolved.
    pub fn detached() -> Self {
        Self {
            context: TraceContext::new_root(),
            parent_span_id: None,
        }
    }

    /// The trace of a request a middleware already resolved, if any.
    pub fn of(req: &Request) -> Option<Self> {
        req.extensions().get::<Self>().copied()
    }

    pub fn trace_id(&self) -> String {
        self.context.trace_id()
    }

    pub fn span_id(&self) -> String {
        self.context.span_id()
    }

    /// The caller's span id, or `-` for a trace this process started.
    pub fn parent_span_id(&self) -> String {
        self.parent_span_id
            .map(|span| hex(&span))
            .unwrap_or_else(|| "-".to_string())
    }
}

/// The in-band end of a streamed answer (an SSE stream answers 200 before it
/// runs, and reports a failure inside the body).
#[derive(Clone, Debug, Default)]
pub struct StreamOutcome(Arc<RequestCells>);

/// What a handler reports about its request after the response head: how a
/// stream ended, and what its inference used ([`RequestContext::usage`]).
/// One allocation per request holds both.
#[derive(Debug, Default)]
struct RequestCells {
    outcome: AtomicU8,
    usage: Mutex<Option<InferenceUsage>>,
}

impl StreamOutcome {
    const SUCCEEDED: u8 = 1;
    const FAILED: u8 = 2;

    pub fn record_success(&self) {
        let _ = self.0.outcome.compare_exchange(
            0,
            Self::SUCCEEDED,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    pub fn record_failure(&self) {
        let _ =
            self.0
                .outcome
                .compare_exchange(0, Self::FAILED, Ordering::AcqRel, Ordering::Acquire);
    }

    fn failed(&self) -> bool {
        self.0.outcome.load(Ordering::Acquire) == Self::FAILED
    }

    /// The usage a route wrote for this request, taken once.
    fn take_usage(&self) -> Option<InferenceUsage> {
        self.0
            .usage
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }
}

pub fn principal_namespace(principal: &Principal) -> String {
    principal.namespace()
}

/// The id of the principal that work without a request acts as.
pub const BACKGROUND_PRINCIPAL: &str = "izwi-background";

/// The principal of work with no request behind it. A policy sees the
/// single role `background` and no tenant, and decides what it may do.
pub fn background_principal() -> Principal {
    Principal {
        id: BACKGROUND_PRINCIPAL.to_string(),
        display_name: Some("Background work".to_string()),
        tenant_id: None,
        roles: vec!["background".to_string()],
        attributes: HookMetadata::new(),
    }
}

pub async fn attach_gateway_request_context(
    State(state): State<GatewayState>,
    mut req: Request,
    next: Next,
) -> Response {
    let received_at = Instant::now();
    let correlation_id = match resolve_gateway_correlation_id(&mut req) {
        Ok(correlation_id) => correlation_id,
        Err(generated_id) => {
            return gateway_rejection_response(
                StatusCode::BAD_REQUEST,
                &generated_id,
                "Invalid x-request-id header",
            )
        }
    };
    if !gateway_headers_are_bounded(req.headers()) {
        return gateway_rejection_response(
            StatusCode::BAD_REQUEST,
            &correlation_id,
            "Gateway request headers exceed the configured limit",
        );
    }
    // Only the gateway names a caller's tenant to its upstreams; no hook or
    // policy sees a client's copy.
    req.headers_mut().remove(GATEWAY_TENANT_HEADER);
    // Bootstrap root key first (unchanged backward-compatible path), then the
    // DS0.5 scoped per-principal directory, then the enterprise auth hook.
    // Each yields a fully constructed Principal; quota and concurrency
    // identity derive from it downstream.
    let principal = match state.perimeter.authenticate(req.headers()) {
        Some(principal) => principal,
        None => match state
            .principal_keys
            .authenticate(req.headers())
            .or_else(|| realtime_client_secret_principal(&state, &req))
        {
            Some(principal) => principal,
            None => {
                let envelope = build_gateway_auth_envelope(&req, &correlation_id);
                match authenticate_with_auth_hook(&state, req.headers(), &envelope, &correlation_id)
                    .await
                {
                    Ok(principal) => principal,
                    Err(response) => return *response,
                }
            }
        },
    };
    if !principal.roles.iter().any(|role| role == "inference") {
        return gateway_rejection_response(
            StatusCode::FORBIDDEN,
            &correlation_id,
            "Gateway principal lacks the inference role",
        );
    }
    let request_envelope = build_gateway_request_envelope(&req, &correlation_id);
    let resource = ResourceDescriptor::http_route(req.uri().path());
    let route = RouteInfo::of(&req);
    let decision = match tokio::time::timeout(
        MAX_POLICY_HOOK_TIME,
        state
            .enterprise_hooks
            .policy
            .authorize(&AuthorizationRequest {
                principal: principal.clone(),
                action: EnterpriseAction::Inference,
                resource: resource.clone(),
                request: Some(request_envelope.clone()),
                metadata: route.metadata(),
            }),
    )
    .await
    {
        Ok(Ok(decision)) => decision,
        Ok(Err(err)) => {
            warn!(error = %err, "Enterprise gateway policy hook failed");
            return gateway_rejection_response(
                StatusCode::SERVICE_UNAVAILABLE,
                &correlation_id,
                "Gateway authorization service unavailable",
            );
        }
        Err(_) => {
            warn!("Enterprise gateway policy hook timed out");
            return gateway_rejection_response(
                StatusCode::SERVICE_UNAVAILABLE,
                &correlation_id,
                "Gateway authorization service unavailable",
            );
        }
    };
    if !decision.allowed {
        record_denied_request(
            &state.enterprise_hooks,
            &principal,
            &resource,
            &correlation_id,
            "gateway inference policy denied request",
        )
        .await;
        return gateway_rejection_response(
            StatusCode::FORBIDDEN,
            &correlation_id,
            "Gateway inference permission denied",
        );
    }

    let trace = RequestTrace::resolve(&mut req).context;
    let mut context = RequestContext::new(correlation_id.clone(), principal.clone())
        .with_trace(trace)
        .with_received_at(received_at)
        .with_admin(principal.has_role("admin"))
        .with_route(route.template.clone());
    let session = open_websocket_session(&req);
    context.session = session.clone();
    let stream_outcome = context.stream_outcome.clone();
    req.extensions_mut().insert(context);
    if let Ok(value) = HeaderValue::from_str(&correlation_id) {
        req.headers_mut().insert(REQUEST_ID_HEADER, value);
    }
    let mut response = with_request_id(correlation_id.clone(), next.run(req)).await;
    if let Ok(value) = HeaderValue::from_str(&correlation_id) {
        response.headers_mut().insert(REQUEST_ID_HEADER, value);
    }
    audit_when_request_ends(
        response,
        session,
        PendingRequestAudit {
            hooks: state.enterprise_hooks.clone(),
            principal,
            resource,
            correlation_id,
            request: request_envelope,
            stream_outcome,
            received_at,
            route,
        },
    )
}

pub async fn attach_gateway_request_id(mut req: Request, next: Next) -> Response {
    RequestTrace::resolve(&mut req);
    let correlation_id = match resolve_gateway_correlation_id(&mut req) {
        Ok(correlation_id) => correlation_id,
        Err(generated_id) => {
            return gateway_rejection_response(
                StatusCode::BAD_REQUEST,
                &generated_id,
                "Invalid x-request-id header",
            )
        }
    };
    if let Ok(value) = HeaderValue::from_str(&correlation_id) {
        req.headers_mut().insert(REQUEST_ID_HEADER, value);
    }
    let mut response = with_request_id(correlation_id.clone(), next.run(req)).await;
    if let Ok(value) = HeaderValue::from_str(&correlation_id) {
        response.headers_mut().insert(REQUEST_ID_HEADER, value);
    }
    response
}

fn resolve_gateway_correlation_id(req: &mut Request) -> Result<String, String> {
    let mut request_ids = req.headers().get_all(REQUEST_ID_HEADER).iter();
    let supplied = request_ids.next();
    if request_ids.next().is_some() {
        return Err(Uuid::new_v4().to_string());
    }
    let correlation_id = match supplied {
        Some(value) => value
            .to_str()
            .ok()
            .map(str::trim)
            .filter(|value| valid_gateway_request_id(value))
            .map(str::to_string)
            .ok_or_else(|| Uuid::new_v4().to_string())?,
        None => Uuid::new_v4().to_string(),
    };
    Ok(correlation_id)
}

pub fn gateway_trace_request_id(req: &Request) -> &str {
    req.headers()
        .get(REQUEST_ID_HEADER)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .filter(|value| valid_gateway_request_id(value))
        .unwrap_or("-")
}

fn valid_gateway_request_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_GATEWAY_REQUEST_ID_BYTES
        && value.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b':' | b'/')
        })
}

/// A browser opening `/v1/realtime` has no gateway key: it presents the
/// client secret a principal minted for it through this gateway, and is that
/// principal. So does a carrier opening `/v1/realtime/media-stream`. The
/// secret opens nothing else.
fn realtime_client_secret_principal(state: &GatewayState, req: &Request) -> Option<Principal> {
    // This middleware runs inside the `/v1` nest, which strips the prefix.
    if req.method() != axum::http::Method::GET
        || !matches!(req.uri().path(), "/realtime" | "/realtime/media-stream")
    {
        return None;
    }
    state
        .openai_realtime
        .as_ref()?
        .client_secret_principal(req.headers())
}

/// The principal the enterprise auth hook names for a credential the
/// perimeter and principal keys did not know, or the response that refuses
/// the request.
async fn authenticate_with_auth_hook(
    state: &GatewayState,
    headers: &axum::http::HeaderMap,
    envelope: &RequestEnvelope,
    correlation_id: &str,
) -> Result<Principal, Box<Response>> {
    use crate::gateway_auth_hook::AuthHookRejection;

    state
        .auth_hook
        .authenticate(
            &state.enterprise_hooks,
            headers,
            envelope,
            state.perimeter.principal(),
        )
        .await
        .map_err(|rejection| {
            Box::new(match rejection {
                AuthHookRejection::Unauthenticated => gateway_rejection_response(
                    StatusCode::UNAUTHORIZED,
                    correlation_id,
                    "Valid gateway API key required",
                ),
                AuthHookRejection::ReservedTenant => gateway_rejection_response(
                    StatusCode::FORBIDDEN,
                    correlation_id,
                    "Gateway principal names a reserved tenant",
                ),
                AuthHookRejection::Unavailable | AuthHookRejection::Busy => {
                    gateway_rejection_response(
                        StatusCode::SERVICE_UNAVAILABLE,
                        correlation_id,
                        "Gateway authentication service unavailable",
                    )
                }
            })
        })
}

fn gateway_headers_are_bounded(headers: &axum::http::HeaderMap) -> bool {
    if headers.len() > MAX_GATEWAY_HEADER_COUNT {
        return false;
    }
    let mut total = 0usize;
    for (name, value) in headers {
        if value.as_bytes().len() > MAX_GATEWAY_HEADER_VALUE_BYTES {
            return false;
        }
        let Some(next) = total
            .checked_add(name.as_str().len())
            .and_then(|total| total.checked_add(value.as_bytes().len()))
        else {
            return false;
        };
        if next > MAX_GATEWAY_HEADER_BYTES {
            return false;
        }
        total = next;
    }
    true
}

/// Identity headers a client could forge; no hook ever sees them.
const UNTRUSTED_IDENTITY_HEADERS: &[&str] = &[
    "x-principal-id",
    "x-tenant-id",
    "x-scopes",
    "x-roles",
    GATEWAY_TENANT_HEADER,
];

/// What the policy hook sees: the request without its credential or any
/// forgeable identity header.
fn build_gateway_request_envelope(req: &Request, correlation_id: &str) -> RequestEnvelope {
    gateway_envelope(req, correlation_id, |name| {
        name != header::AUTHORIZATION.as_str()
    })
}

/// What the auth hook sees: the credential (`Authorization`) and the tenant
/// a service key acts for (`X-Izwi-Tenant`), but no forgeable identity
/// header.
fn build_gateway_auth_envelope(req: &Request, correlation_id: &str) -> RequestEnvelope {
    gateway_envelope(req, correlation_id, |_| true)
}

fn gateway_envelope(
    req: &Request,
    correlation_id: &str,
    keep: impl Fn(&str) -> bool,
) -> RequestEnvelope {
    RequestEnvelope {
        correlation_id: correlation_id.to_string(),
        method: req.method().to_string(),
        path: req.uri().path().to_string(),
        headers: req
            .headers()
            .iter()
            .filter(|(name, _)| {
                !UNTRUSTED_IDENTITY_HEADERS.contains(&name.as_str()) && keep(name.as_str())
            })
            .map(|(name, value)| HeaderPair {
                name: name.as_str().to_string(),
                value: header_to_string(value).unwrap_or_default(),
            })
            .collect(),
        remote_addr: remote_addr(req),
    }
}

fn gateway_rejection_response(
    status: StatusCode,
    correlation_id: &str,
    message: &'static str,
) -> Response {
    use crate::error::ApiError;

    let mut response = match status {
        StatusCode::UNAUTHORIZED => ApiError::unauthorized(message),
        StatusCode::FORBIDDEN => ApiError::forbidden(message),
        StatusCode::PAYLOAD_TOO_LARGE => ApiError::payload_too_large(message),
        StatusCode::TOO_MANY_REQUESTS => ApiError::too_many_requests(message),
        StatusCode::SERVICE_UNAVAILABLE => ApiError::service_unavailable(message),
        _ => ApiError::bad_request(message),
    }
    .into_response();
    if status == StatusCode::UNAUTHORIZED {
        response.headers_mut().insert(
            header::WWW_AUTHENTICATE,
            HeaderValue::from_static("Bearer realm=\"izwi-gateway\""),
        );
    }
    if let Ok(value) = HeaderValue::from_str(correlation_id) {
        response.headers_mut().insert(REQUEST_ID_HEADER, value);
    }
    response
}

/// The local role's request context: enterprise authentication, policy
/// and audit around every request, and the speech admission quota
/// (`speech_capacity` requests at once, at most `speech_per_tenant` of them
/// for one tenant) on speech-generating routes and the speech WebSockets.
pub async fn attach_enterprise_request_context_with_hooks(
    hooks: &izwi_hooks::EnterpriseHooks,
    speech_capacity: Option<usize>,
    speech_per_tenant: Option<usize>,
    anonymous_is_admin: bool,
    mut req: Request,
    next: Next,
) -> Response {
    let received_at = Instant::now();
    let trace = RequestTrace::resolve(&mut req).context;
    let correlation_id = resolve_correlation_id(&mut req);
    let request_envelope = build_request_envelope(&req, &correlation_id);

    let preauthenticated = req
        .extensions_mut()
        .remove::<PreauthenticatedPrincipal>()
        .map(|preauthenticated| preauthenticated.0);
    let principal = match preauthenticated {
        Some(principal) => principal,
        None => match tokio::time::timeout(
            MAX_AUTH_HOOK_TIME,
            hooks.auth.authenticate(&request_envelope),
        )
        .await
        {
            Ok(Ok(principal)) => principal,
            Ok(Err(err)) => {
                warn!(error = %err, "Enterprise authentication hook rejected request");
                return rejection_response(auth_failure_status(&err), &correlation_id, err);
            }
            Err(_) => {
                warn!("Enterprise authentication hook timed out");
                return response_with_request_id(
                    StatusCode::SERVICE_UNAVAILABLE,
                    &correlation_id,
                    "authentication service unavailable".to_string(),
                );
            }
        },
    };

    let resource = ResourceDescriptor::http_route(req.uri().path());
    let route = RouteInfo::of(&req);
    let decision = match tokio::time::timeout(
        MAX_POLICY_HOOK_TIME,
        hooks.policy.authorize(&AuthorizationRequest {
            principal: principal.clone(),
            action: EnterpriseAction::HttpRequest,
            resource: resource.clone(),
            request: Some(request_envelope.clone()),
            metadata: route.metadata(),
        }),
    )
    .await
    {
        Ok(Ok(decision)) => decision,
        Ok(Err(err)) => {
            warn!(error = %err, "Enterprise policy hook failed");
            return rejection_response(policy_failure_status(&err), &correlation_id, err);
        }
        Err(_) => {
            warn!("Enterprise policy hook timed out");
            return response_with_request_id(
                StatusCode::SERVICE_UNAVAILABLE,
                &correlation_id,
                "authorization service unavailable".to_string(),
            );
        }
    };

    if !decision.allowed {
        record_denied_request(
            hooks,
            &principal,
            &resource,
            &correlation_id,
            decision
                .reason
                .as_deref()
                .unwrap_or("policy denied request"),
        )
        .await;
        return response_with_request_id(
            StatusCode::FORBIDDEN,
            &correlation_id,
            decision
                .reason
                .unwrap_or_else(|| "request denied by enterprise policy".to_string()),
        );
    }

    let speech_connection = speech_admission::is_speech_connection(req.method(), req.uri().path());
    let speech_permit = if speech_connection
        || speech_admission::is_speech_generation(req.method(), req.uri().path())
    {
        match speech_admission::acquire(&principal, speech_capacity.unwrap_or(1), speech_per_tenant)
        {
            Ok(permit) => Some(permit),
            Err(status) => {
                return response_with_request_id(
                    status,
                    &correlation_id,
                    if status == StatusCode::TOO_MANY_REQUESTS {
                        "speech tenant quota exceeded"
                    } else {
                        "speech serving capacity unavailable"
                    }
                    .to_string(),
                )
            }
        }
    } else {
        None
    };

    let admin =
        principal.has_role("admin") || (anonymous_is_admin && principal.is_local_anonymous());
    let mut context = RequestContext::new(correlation_id.clone(), principal.clone())
        .with_trace(trace)
        .with_received_at(received_at)
        .with_admin(admin)
        .with_route(route.template.clone());
    // A WebSocket outlives its upgrade response: its handler holds the
    // permit, where any other response's body does.
    let speech_permit = if speech_connection {
        context.speech_connection = speech_permit.map(|permit| SpeechConnection {
            _permit: Arc::new(permit),
        });
        None
    } else {
        speech_permit
    };
    let session = open_websocket_session(&req);
    context.session = session.clone();
    let stream_outcome = context.stream_outcome.clone();
    req.extensions_mut().insert(context);

    if let Ok(value) = HeaderValue::from_str(&correlation_id) {
        req.headers_mut().insert(REQUEST_ID_HEADER, value);
    }

    let mut response = with_request_id(correlation_id.clone(), next.run(req)).await;

    if let Ok(value) = HeaderValue::from_str(&correlation_id) {
        response.headers_mut().insert(REQUEST_ID_HEADER, value);
    }

    if let Some(permit) = speech_permit {
        response = speech_admission::guard_response(response, permit);
    }

    audit_when_request_ends(
        response,
        session,
        PendingRequestAudit {
            hooks: hooks.clone(),
            principal,
            resource,
            correlation_id,
            request: request_envelope,
            stream_outcome,
            received_at,
            route,
        },
    )
}

/// The route a request matched, as the hooks are told it: the template
/// (`/v1/models/{variant}/load`), which is bounded where raw paths are not,
/// and what kind of route that is.
#[derive(Clone, Debug)]
struct RouteInfo {
    template: Option<String>,
    group: RouteGroup,
}

impl RouteInfo {
    /// Read inside the router, where the matched route is known.
    fn of(req: &Request) -> Self {
        let template = req
            .extensions()
            .get::<MatchedPath>()
            .map(|matched| matched.as_str().to_string());
        let group = RouteGroup::of(req.method(), template.as_deref());
        Self { template, group }
    }

    fn write(&self, metadata: &mut HookMetadata) {
        metadata.insert(
            "route".to_string(),
            self.template
                .clone()
                .unwrap_or_else(|| UNMATCHED_ROUTE.to_string()),
        );
        metadata.insert("route_group".to_string(), self.group.as_str().to_string());
    }

    fn metadata(&self) -> HookMetadata {
        let mut metadata = HookMetadata::new();
        self.write(&mut metadata);
        metadata
    }
}

/// The `route` of a request no route template matched (a `404`, a UI asset).
const UNMATCHED_ROUTE: &str = "unmatched";

/// The peer's address as the listener saw it, never a forwarded header: a
/// hook may trust it to recognise a reverse proxy.
fn remote_addr(req: &Request) -> Option<String> {
    req.extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map(|ConnectInfo(peer)| peer.ip().to_canonical().to_string())
}

/// A session for a request that asks for a WebSocket upgrade.
fn open_websocket_session(req: &Request) -> Option<WebSocketSession> {
    let upgrade = req.headers().get(header::UPGRADE)?;
    upgrade
        .as_bytes()
        .eq_ignore_ascii_case(b"websocket")
        .then(WebSocketSession::open)
}

/// Audit the request when it is really over: when the response body ends,
/// or, for a WebSocket that was answered `101`, when its session ends.
fn audit_when_request_ends(
    response: Response,
    session: Option<WebSocketSession>,
    audit: PendingRequestAudit,
) -> Response {
    match session {
        Some(session) if response.status() == StatusCode::SWITCHING_PROTOCOLS => {
            session.arm(audit);
            response
        }
        _ => audit_at_body_end(response, audit),
    }
}

/// The request audit, recorded once the response body has ended so a
/// streamed answer is audited with how it actually ended. The hooks run on
/// their own task: they never delay the response.
struct PendingRequestAudit {
    hooks: izwi_hooks::EnterpriseHooks,
    principal: Principal,
    resource: ResourceDescriptor,
    correlation_id: String,
    request: RequestEnvelope,
    stream_outcome: StreamOutcome,
    received_at: Instant,
    route: RouteInfo,
}

impl PendingRequestAudit {
    fn finish(self, status: StatusCode, body: BodyEnd) {
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            warn!("No runtime to record the request audit on");
            return;
        };
        let stream_failed = self.stream_outcome.failed();
        // What the route's inference used is committed once, here, and only
        // when a route wrote it.
        let usage = self.stream_outcome.take_usage();
        if let Some(usage) = &usage {
            commit_usage(
                &self.hooks.quotas,
                self.principal.clone(),
                &self.correlation_id,
                usage,
            );
        }
        let end = RequestEnd {
            status,
            body,
            latency: self.received_at.elapsed(),
            error_type: error_type(status, body, stream_failed),
            usage,
        };
        runtime.spawn(async move {
            record_request_outcome(&self, &end).await;
        });
    }

    /// The end of a WebSocket: the request's own events (its `101` is a
    /// success, whatever the session did later), then the session's.
    fn finish_session(self, session: websocket_session::SessionSummary) {
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            warn!("No runtime to record the WebSocket session audit on");
            return;
        };
        let end = RequestEnd {
            status: StatusCode::SWITCHING_PROTOCOLS,
            body: BodyEnd::Upgraded,
            latency: session.upgrade_latency,
            error_type: None,
            usage: None,
        };
        // A socket metered as a whole (`WebSocketSession::meter`) commits
        // what it carried; the others commit per utterance or response.
        if let Some(usage) = session.usage() {
            commit_usage(
                &self.hooks.quotas,
                self.principal.clone(),
                &self.correlation_id,
                &usage,
            );
        }
        runtime.spawn(async move {
            record_request_outcome(&self, &end).await;
            record_session_end(&self, &session).await;
        });
    }
}

/// How a request ended.
struct RequestEnd {
    status: StatusCode,
    body: BodyEnd,
    latency: Duration,
    /// Why it failed; `None` for a success.
    error_type: Option<&'static str>,
    /// What its inference used, when a route wrote it.
    usage: Option<InferenceUsage>,
}

impl RequestEnd {
    fn outcome(&self) -> AuditOutcome {
        if self.error_type.is_some() {
            AuditOutcome::Failure
        } else {
            AuditOutcome::Success
        }
    }
}

/// The `error_type` of a failed request, `None` for a success: how the body
/// ended when that is what went wrong, the status class otherwise.
fn error_type(status: StatusCode, body: BodyEnd, stream_failed: bool) -> Option<&'static str> {
    match body {
        BodyEnd::Failed => return Some("response_body_failed"),
        BodyEnd::Interrupted => return Some("client_disconnected"),
        BodyEnd::Completed | BodyEnd::Upgraded => {}
    }
    if stream_failed {
        return Some("stream_failed");
    }
    if status.is_success() || status.is_redirection() || status == StatusCode::SWITCHING_PROTOCOLS {
        return None;
    }
    Some(match status {
        StatusCode::BAD_REQUEST | StatusCode::UNPROCESSABLE_ENTITY => "invalid_request",
        StatusCode::UNAUTHORIZED => "unauthenticated",
        StatusCode::FORBIDDEN => "permission_denied",
        StatusCode::NOT_FOUND => "not_found",
        StatusCode::CONFLICT => "conflict",
        StatusCode::PAYLOAD_TOO_LARGE => "payload_too_large",
        StatusCode::TOO_MANY_REQUESTS => "rate_limited",
        StatusCode::REQUEST_TIMEOUT | StatusCode::GATEWAY_TIMEOUT => "timeout",
        StatusCode::SERVICE_UNAVAILABLE => "unavailable",
        status if status.is_client_error() => "client_error",
        _ => "server_error",
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BodyEnd {
    Completed,
    Failed,
    /// Dropped before its end, e.g. the client disconnected mid-stream.
    Interrupted,
    /// No body: the connection became a WebSocket.
    Upgraded,
}

impl BodyEnd {
    fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Interrupted => "interrupted",
            Self::Upgraded => "upgraded",
        }
    }
}

fn audit_at_body_end(response: Response, audit: PendingRequestAudit) -> Response {
    let status = response.status();
    let (parts, body) = response.into_parts();
    Response::from_parts(
        parts,
        axum::body::Body::new(AuditedBody {
            inner: body,
            status,
            audit: Some(audit),
        }),
    )
}

/// Forwards a response body unchanged (size hint included) and records the
/// request audit when it ends.
struct AuditedBody {
    inner: axum::body::Body,
    status: StatusCode,
    audit: Option<PendingRequestAudit>,
}

impl AuditedBody {
    fn finish(&mut self, end: BodyEnd) {
        if let Some(audit) = self.audit.take() {
            audit.finish(self.status, end);
        }
    }
}

impl http_body::Body for AuditedBody {
    type Data = axum::body::Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        let polled = Pin::new(&mut self.inner).poll_frame(cx);
        match &polled {
            Poll::Ready(None) => self.finish(BodyEnd::Completed),
            Poll::Ready(Some(Err(_))) => self.finish(BodyEnd::Failed),
            // A sized body may never be polled past its last frame.
            Poll::Ready(Some(Ok(_))) if self.inner.is_end_stream() => {
                self.finish(BodyEnd::Completed)
            }
            _ => {}
        }
        polled
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.inner.size_hint()
    }
}

impl Drop for AuditedBody {
    fn drop(&mut self) {
        let end = if self.inner.is_end_stream() {
            BodyEnd::Completed
        } else {
            BodyEnd::Interrupted
        };
        // Drop the body first: a stream that is cut short reports what it
        // used on its way out, and the audit reads that.
        drop(std::mem::take(&mut self.inner));
        self.finish(end);
    }
}

/// Use the caller's x-request-id only when it passes the gateway's bounded
/// charset; anything else (oversized, control or log-breaking characters,
/// duplicates) is replaced with a fresh id instead of being echoed into logs,
/// headers and engine correlation.
fn resolve_correlation_id(req: &mut Request) -> String {
    let correlation_id = resolve_gateway_correlation_id(req).unwrap_or_else(|generated| generated);

    if let Ok(value) = HeaderValue::from_str(&correlation_id) {
        req.headers_mut().insert(REQUEST_ID_HEADER, value);
    }

    correlation_id
}

fn build_request_envelope(req: &Request, correlation_id: &str) -> RequestEnvelope {
    RequestEnvelope {
        correlation_id: correlation_id.to_string(),
        method: req.method().to_string(),
        path: req.uri().path().to_string(),
        headers: req
            .headers()
            .iter()
            .map(|(name, value)| HeaderPair {
                name: name.as_str().to_string(),
                value: header_to_string(value).unwrap_or_default(),
            })
            .collect(),
        remote_addr: remote_addr(req),
    }
}

async fn record_denied_request(
    hooks: &izwi_hooks::EnterpriseHooks,
    principal: &Principal,
    resource: &ResourceDescriptor,
    correlation_id: &str,
    reason: &str,
) {
    let mut metadata = HookMetadata::new();
    metadata.insert("reason".to_string(), reason.to_string());

    let event = AuditEvent {
        category: AuditCategory::Security,
        action: EnterpriseAction::HttpRequest,
        outcome: AuditOutcome::Denied,
        principal: Some(principal.clone()),
        resource: Some(resource.clone()),
        correlation_id: Some(correlation_id.to_string()),
        metadata,
    };

    if let Err(err) = hooks.audit.record(event).await {
        warn!(error = %err, "Enterprise audit hook failed for denied request");
    }
}

/// What every event about a request carries: where it came from and which
/// route it matched.
fn request_metadata(audit: &PendingRequestAudit) -> HookMetadata {
    let mut metadata = HookMetadata::new();
    metadata.insert("method".to_string(), audit.request.method.clone());
    metadata.insert("path".to_string(), audit.request.path.clone());
    audit.route.write(&mut metadata);
    if let Some(remote_addr) = &audit.request.remote_addr {
        metadata.insert("remote_addr".to_string(), remote_addr.clone());
    }
    metadata
}

async fn record_request_outcome(audit: &PendingRequestAudit, end: &RequestEnd) {
    let mut metadata = request_metadata(audit);
    metadata.insert("status".to_string(), end.status.as_u16().to_string());
    metadata.insert("body".to_string(), end.body.as_str().to_string());
    metadata.insert(
        "latency_ms".to_string(),
        end.latency.as_millis().to_string(),
    );
    if let Some(error_type) = end.error_type {
        metadata.insert("error_type".to_string(), error_type.to_string());
    }

    let audit_event = AuditEvent {
        category: AuditCategory::Request,
        action: EnterpriseAction::HttpRequest,
        outcome: end.outcome(),
        principal: Some(audit.principal.clone()),
        resource: Some(audit.resource.clone()),
        correlation_id: Some(audit.correlation_id.clone()),
        metadata: metadata.clone(),
    };

    if let Err(err) = audit.hooks.audit.record(audit_event).await {
        warn!(error = %err, "Enterprise audit hook failed for request");
    }

    // The observability event also carries what the request's inference
    // used: the figures of its usage commit.
    if let Some(usage) = &end.usage {
        usage.write_metadata(&mut metadata);
        metadata.insert("input_units".to_string(), usage.input_units.to_string());
        metadata.insert("output_units".to_string(), usage.output_units.to_string());
    }
    let observability_event = ObservabilityEvent {
        kind: ObservabilityEventKind::Request,
        name: "http_request".to_string(),
        principal: Some(audit.principal.clone()),
        correlation_id: Some(audit.correlation_id.clone()),
        attributes: metadata,
    };

    if let Err(err) = audit.hooks.observability.record(observability_event).await {
        warn!(error = %err, "Enterprise observability hook failed for request");
    }
}

/// The name of the observability event a WebSocket session ends with.
pub const WEBSOCKET_SESSION_EVENT: &str = "websocket_session";

/// The session-end events of a WebSocket: one audit record and one
/// observability event, under the correlation id of the request that opened
/// it.
async fn record_session_end(
    audit: &PendingRequestAudit,
    session: &websocket_session::SessionSummary,
) {
    let mut metadata = request_metadata(audit);
    metadata.insert("event".to_string(), "session_end".to_string());
    metadata.insert(
        "duration_ms".to_string(),
        session.duration.as_millis().to_string(),
    );
    metadata.insert(
        "audio_seconds_in".to_string(),
        format!("{:.3}", session.audio_in.as_secs_f64()),
    );
    metadata.insert(
        "audio_seconds_out".to_string(),
        format!("{:.3}", session.audio_out.as_secs_f64()),
    );
    metadata.insert("close_reason".to_string(), session.close_reason.clone());

    let audit_event = AuditEvent {
        category: AuditCategory::Inference,
        action: EnterpriseAction::Inference,
        outcome: session.outcome.clone(),
        principal: Some(audit.principal.clone()),
        resource: Some(audit.resource.clone()),
        correlation_id: Some(audit.correlation_id.clone()),
        metadata: metadata.clone(),
    };
    if let Err(err) = audit.hooks.audit.record(audit_event).await {
        warn!(error = %err, "Enterprise audit hook failed for WebSocket session");
    }

    let observability_event = ObservabilityEvent {
        kind: ObservabilityEventKind::Inference,
        name: WEBSOCKET_SESSION_EVENT.to_string(),
        principal: Some(audit.principal.clone()),
        correlation_id: Some(audit.correlation_id.clone()),
        attributes: metadata,
    };
    if let Err(err) = audit.hooks.observability.record(observability_event).await {
        warn!(error = %err, "Enterprise observability hook failed for WebSocket session");
    }
}

fn auth_failure_status(err: &HookError) -> StatusCode {
    match err {
        HookError::Denied(_) => StatusCode::UNAUTHORIZED,
        HookError::Invalid(_) => StatusCode::BAD_REQUEST,
        HookError::NotFound(_) => StatusCode::INTERNAL_SERVER_ERROR,
        HookError::Failed(_) => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

fn policy_failure_status(err: &HookError) -> StatusCode {
    match err {
        HookError::Denied(_) => StatusCode::FORBIDDEN,
        HookError::Invalid(_) => StatusCode::BAD_REQUEST,
        HookError::NotFound(_) => StatusCode::INTERNAL_SERVER_ERROR,
        HookError::Failed(_) => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

fn rejection_response(status: StatusCode, correlation_id: &str, err: HookError) -> Response {
    response_with_request_id(status, correlation_id, err.to_string())
}

fn response_with_request_id(
    status: StatusCode,
    correlation_id: &str,
    body: impl Into<String>,
) -> Response {
    let mut response = (status, body.into()).into_response();
    if let Ok(value) = HeaderValue::from_str(correlation_id) {
        response.headers_mut().insert(REQUEST_ID_HEADER, value);
    }
    response
}

fn header_to_string(value: &HeaderValue) -> Option<String> {
    value
        .to_str()
        .map(str::to_string)
        .ok()
        .or_else(|| Some(String::from_utf8_lossy(value.as_bytes()).to_string()))
}

#[cfg(test)]
mod tests {
    #[test]
    fn scheduling_tenant_identity_is_trusted_namespaced_and_anonymous_stable() {
        let mut context = super::RequestContext::new(
            "untrusted-header".into(),
            izwi_hooks::Principal::local_anonymous(),
        );
        assert_eq!(context.tenant_key(), None);
        context.principal.id = "a".into();
        let individual = context.tenant_key();
        context.principal.tenant_id = Some("a".into());
        let tenant = context.tenant_key();
        assert_ne!(individual, tenant);
        context.principal.id = "another-member".into();
        context.correlation_id = "different-header".into();
        assert_eq!(context.tenant_key(), tenant);
        assert_eq!(context.tenant_scope(), TenantScope::for_tenant("a"));
        assert_eq!(context.tenant_scope().key(), tenant);
        context.principal = Principal::local_anonymous();
        assert!(context.tenant_scope().is_anonymous());
        let background = RequestContext::for_scope("job".into(), TenantScope::for_tenant("a"));
        assert_eq!(background.tenant_key(), tenant);
        assert_eq!(background.principal.id, BACKGROUND_PRINCIPAL);
    }

    use super::*;
    use axum::{
        body::Body,
        extract::Extension,
        http::{header::HeaderName, HeaderMap, Request},
        middleware,
        routing::get,
        Router,
    };
    use izwi_hooks::recording::RecordingHooks;
    use tower::Service;

    async fn echo_context_and_header(
        headers: HeaderMap,
        Extension(context): Extension<RequestContext>,
    ) -> String {
        let header = headers
            .get(REQUEST_ID_HEADER)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default();
        format!("{}|{}", context.correlation_id, header)
    }

    #[tokio::test]
    async fn generated_request_id_is_inserted_and_returned() {
        let response = send_request(
            Router::new()
                .route("/", get(echo_context_and_header))
                .layer(middleware::from_fn(|req, next| async move {
                    let hooks = izwi_hooks::EnterpriseHooks::noop();
                    attach_enterprise_request_context_with_hooks(
                        &hooks, None, None, true, req, next,
                    )
                    .await
                })),
            Request::builder()
                .uri("/")
                .body(Body::empty())
                .expect("request should build"),
        )
        .await;

        let request_id = response
            .headers()
            .get(REQUEST_ID_HEADER)
            .expect("request id header should exist")
            .to_str()
            .expect("request id should be ascii")
            .to_string();
        Uuid::parse_str(&request_id).expect("generated request id should be a UUID");

        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body should read");
        assert_eq!(body, format!("{request_id}|{request_id}").as_bytes());
    }

    /// The speech quota counts a batch for as long as its response body
    /// lives, and a speech WebSocket (`/v1/audio/speech/stream`,
    /// `/v1/realtime`) for as long as its handler holds the slot.
    #[tokio::test]
    async fn speech_sockets_and_batches_count_against_the_speech_quota() {
        use axum::routing::post;
        use std::sync::Mutex;

        let open = Arc::new(Mutex::new(Vec::new()));
        let socket = |open: Arc<Mutex<Vec<Option<SpeechConnection>>>>| {
            move |Extension(context): Extension<RequestContext>| async move {
                open.lock().unwrap().push(context.speech_connection);
                "open"
            }
        };
        let hooks = izwi_hooks::EnterpriseHooks::noop();
        let app = Router::new()
            .route("/v1/realtime", get(socket(open.clone())))
            .route("/v1/audio/speech/stream", get(socket(open.clone())))
            .route("/v1/audio/speech/batch", post(|| async { "batch" }))
            .layer(middleware::from_fn(move |req, next| {
                let hooks = hooks.clone();
                async move {
                    // One speech request or connection per tenant.
                    attach_enterprise_request_context_with_hooks(
                        &hooks,
                        Some(8),
                        Some(1),
                        true,
                        req,
                        next,
                    )
                    .await
                }
            }));
        let send = |method: &'static str, path: &'static str| {
            let request = Request::builder()
                .method(method)
                .uri(path)
                .body(Body::empty())
                .expect("request should build");
            send_request(app.clone(), request)
        };

        for path in ["/v1/realtime", "/v1/audio/speech/stream"] {
            assert_eq!(send("GET", path).await.status(), StatusCode::OK, "{path}");
            assert!(open.lock().unwrap()[0].is_some(), "{path} holds a slot");
            // While the socket is open the tenant's quota is spent.
            for (method, other) in [
                ("GET", "/v1/realtime"),
                ("GET", "/v1/audio/speech/stream"),
                ("POST", "/v1/audio/speech/batch"),
            ] {
                assert_eq!(
                    send(method, other).await.status(),
                    StatusCode::TOO_MANY_REQUESTS,
                    "{other} while {path} is open"
                );
            }
            // Closing the socket frees its slot.
            open.lock().unwrap().clear();
        }

        let batch = send("POST", "/v1/audio/speech/batch").await;
        assert_eq!(batch.status(), StatusCode::OK);
        assert_eq!(
            send("GET", "/v1/realtime").await.status(),
            StatusCode::TOO_MANY_REQUESTS,
            "a batch holds its slot until its response ends"
        );
        drop(batch);
        assert_eq!(send("GET", "/v1/realtime").await.status(), StatusCode::OK);
        open.lock().unwrap().clear();
    }

    #[tokio::test]
    async fn local_request_ids_are_bounded_like_the_gateway() {
        let hooks = izwi_hooks::EnterpriseHooks::noop();
        let app = Router::new()
            .route("/", get(echo_context_and_header))
            .layer(middleware::from_fn(move |req, next| {
                let hooks = hooks.clone();
                async move {
                    attach_enterprise_request_context_with_hooks(
                        &hooks, None, None, true, req, next,
                    )
                    .await
                }
            }));
        let echo = |supplied: String| {
            let app = app.clone();
            async move {
                let response = send_request(
                    app,
                    Request::builder()
                        .uri("/")
                        .header(HeaderName::from_static(REQUEST_ID_HEADER), supplied)
                        .body(Body::empty())
                        .expect("request should build"),
                )
                .await;
                let returned = response.headers()[REQUEST_ID_HEADER]
                    .to_str()
                    .unwrap()
                    .to_string();
                let body = axum::body::to_bytes(response.into_body(), usize::MAX)
                    .await
                    .expect("body should read");
                (returned, String::from_utf8(body.to_vec()).unwrap())
            }
        };

        let (returned, body) = echo("client-request-123".to_string()).await;
        assert_eq!(returned, "client-request-123");
        assert_eq!(body, "client-request-123|client-request-123");

        for invalid in ["has spaces in it".to_string(), "x".repeat(129)] {
            let (returned, body) = echo(invalid.clone()).await;
            assert_ne!(returned, invalid);
            Uuid::parse_str(&returned).expect("invalid ids are replaced with a UUID");
            assert_eq!(body, format!("{returned}|{returned}"));
        }
    }

    /// Request audits, delivered after `delay`.
    struct SlowAudit {
        delay: Duration,
        events: tokio::sync::mpsc::UnboundedSender<AuditEvent>,
    }

    #[async_trait::async_trait]
    impl izwi_hooks::AuditSink for SlowAudit {
        async fn record(&self, event: AuditEvent) -> izwi_hooks::HookResult<()> {
            tokio::time::sleep(self.delay).await;
            let _ = self.events.send(event);
            Ok(())
        }
    }

    fn audited_app(
        delay: Duration,
        route: axum::routing::MethodRouter,
    ) -> (Router, tokio::sync::mpsc::UnboundedReceiver<AuditEvent>) {
        let (events, received) = tokio::sync::mpsc::unbounded_channel();
        let mut hooks = izwi_hooks::EnterpriseHooks::noop();
        hooks.audit = std::sync::Arc::new(SlowAudit { delay, events });
        let app = Router::new()
            .route("/", route)
            .layer(middleware::from_fn(move |req, next| {
                let hooks = hooks.clone();
                async move {
                    attach_enterprise_request_context_with_hooks(
                        &hooks, None, None, true, req, next,
                    )
                    .await
                }
            }));
        (app, received)
    }

    fn request_audit(event: AuditEvent) -> Option<AuditEvent> {
        (event.category == izwi_hooks::AuditCategory::Request).then_some(event)
    }

    #[tokio::test]
    async fn request_audit_runs_off_the_response_path() {
        let (app, mut audits) = audited_app(Duration::from_secs(30), get(|| async { "ok" }));
        let started = Instant::now();
        let response = tokio::time::timeout(
            Duration::from_secs(5),
            send_request(
                app,
                Request::builder().uri("/").body(Body::empty()).unwrap(),
            ),
        )
        .await
        .expect("a slow audit hook never delays the response");
        let body = axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap();
        assert_eq!(body, "ok");
        assert!(started.elapsed() < Duration::from_secs(5));
        assert!(audits.try_recv().is_err(), "the hook is still running");
    }

    /// A stream that reports a failure in-band while answering 200.
    async fn failing_stream(Extension(context): Extension<RequestContext>) -> Response {
        let body = async_stream::stream! {
            yield Ok::<_, std::convert::Infallible>(axum::body::Bytes::from("data: part\n\n"));
            tokio::time::sleep(Duration::from_millis(50)).await;
            context.stream_outcome.record_failure();
            yield Ok(axum::body::Bytes::from("data: {\"error\":\"boom\"}\n\n"));
        };
        Response::new(Body::from_stream(body))
    }

    #[tokio::test]
    async fn streamed_answers_are_audited_when_the_body_ends_with_the_in_band_outcome() {
        let (app, mut audits) = audited_app(Duration::ZERO, get(failing_stream));
        let response = send_request(
            app,
            Request::builder().uri("/").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(
            audits.try_recv().is_err(),
            "nothing is audited while the stream runs"
        );
        let _ = axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap();
        let event = loop {
            let event = tokio::time::timeout(Duration::from_secs(5), audits.recv())
                .await
                .expect("audited at body end")
                .expect("audit sink open");
            if let Some(event) = request_audit(event) {
                break event;
            }
        };
        assert_eq!(event.outcome, AuditOutcome::Failure);
        assert_eq!(event.metadata["status"], "200");
        assert_eq!(event.metadata["body"], "completed");
    }

    #[tokio::test]
    async fn a_body_dropped_mid_stream_is_audited_as_interrupted() {
        let (app, mut audits) = audited_app(Duration::ZERO, get(failing_stream));
        let response = send_request(
            app,
            Request::builder().uri("/").body(Body::empty()).unwrap(),
        )
        .await;
        let mut body = response.into_body().into_data_stream();
        let _first = futures::StreamExt::next(&mut body).await;
        drop(body);
        let event = loop {
            let event = tokio::time::timeout(Duration::from_secs(5), audits.recv())
                .await
                .expect("audited when the body is dropped")
                .expect("audit sink open");
            if let Some(event) = request_audit(event) {
                break event;
            }
        };
        assert_eq!(event.outcome, AuditOutcome::Failure);
        assert_eq!(event.metadata["body"], "interrupted");
    }

    #[tokio::test]
    async fn sized_responses_are_audited_as_completed_and_keep_their_length() {
        let (app, mut audits) = audited_app(Duration::ZERO, get(|| async { "sized" }));
        let response = send_request(
            app,
            Request::builder().uri("/").body(Body::empty()).unwrap(),
        )
        .await;
        assert_eq!(
            http_body::Body::size_hint(response.body()).exact(),
            Some(5),
            "the audit wrapper keeps the body's exact length"
        );
        let _ = axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap();
        let event = loop {
            let event = tokio::time::timeout(Duration::from_secs(5), audits.recv())
                .await
                .expect("audited")
                .expect("audit sink open");
            if let Some(event) = request_audit(event) {
                break event;
            }
        };
        assert_eq!(event.outcome, AuditOutcome::Success);
        assert_eq!(event.metadata["body"], "completed");
    }

    fn recorded_app(route: axum::routing::MethodRouter) -> (Router, RecordingHooks) {
        let recorder = RecordingHooks::new();
        let hooks = recorder.hooks();
        let app = Router::new()
            .route("/v1/things/{thing_id}", route)
            .layer(middleware::from_fn(move |req, next| {
                let hooks = hooks.clone();
                async move {
                    attach_enterprise_request_context_with_hooks(
                        &hooks, None, None, true, req, next,
                    )
                    .await
                }
            }));
        (app, recorder)
    }

    fn request_event(event: &AuditEvent) -> bool {
        event.category == AuditCategory::Request
    }

    fn session_event(event: &AuditEvent) -> bool {
        event.metadata.get("event").map(String::as_str) == Some("session_end")
    }

    #[tokio::test]
    async fn request_events_carry_latency_route_group_error_type_and_peer() {
        let (app, recorder) = recorded_app(get(|| async {
            tokio::time::sleep(Duration::from_millis(30)).await;
            (StatusCode::SERVICE_UNAVAILABLE, "busy")
        }));
        let mut request = Request::builder()
            .uri("/v1/things/42")
            .body(Body::empty())
            .unwrap();
        request
            .extensions_mut()
            .insert(ConnectInfo(SocketAddr::from((
                [0, 0, 0, 0, 0, 0xffff, 0x0a01, 0x0203],
                4711,
            ))));
        let response = send_request(app, request).await;
        let _ = axum::body::to_bytes(response.into_body(), 1024)
            .await
            .unwrap();

        let authorization = &recorder.authorizations()[0];
        assert_eq!(authorization.metadata["route"], "/v1/things/{thing_id}");
        assert_eq!(authorization.metadata["route_group"], "data");
        assert_eq!(
            authorization
                .request
                .as_ref()
                .unwrap()
                .remote_addr
                .as_deref(),
            Some("10.1.2.3"),
            "the peer address, without its port and unmapped"
        );

        let audit = recorder.audit_where(request_event).await;
        assert_eq!(audit.outcome, AuditOutcome::Failure);
        let event = recorder
            .observation_where(|event| event.name == "http_request")
            .await;
        for metadata in [&audit.metadata, &event.attributes] {
            assert_eq!(metadata["route"], "/v1/things/{thing_id}");
            assert_eq!(metadata["path"], "/v1/things/42");
            assert_eq!(metadata["route_group"], "data");
            assert_eq!(metadata["status"], "503");
            assert_eq!(metadata["error_type"], "unavailable");
            assert_eq!(metadata["remote_addr"], "10.1.2.3");
            let latency: u64 = metadata["latency_ms"].parse().unwrap();
            assert!((30..5_000).contains(&latency), "latency_ms {latency}");
        }
    }

    #[tokio::test]
    async fn a_success_has_no_error_type_and_an_unmatched_request_is_public() {
        let (app, recorder) = recorded_app(get(|| async { "ok" }));
        for path in ["/v1/things/1", "/nowhere"] {
            let response = send_request(
                app.clone(),
                Request::builder().uri(path).body(Body::empty()).unwrap(),
            )
            .await;
            let _ = axum::body::to_bytes(response.into_body(), 1024).await;
        }
        let ok = recorder
            .audit_where(|event| request_event(event) && event.metadata["status"] == "200")
            .await;
        assert_eq!(ok.outcome, AuditOutcome::Success);
        assert!(!ok.metadata.contains_key("error_type"));
        assert!(!ok.metadata.contains_key("remote_addr"));
        let missing = recorder
            .audit_where(|event| request_event(event) && event.metadata["status"] == "404")
            .await;
        assert_eq!(missing.metadata["route"], "unmatched");
        assert_eq!(missing.metadata["route_group"], "public");
        assert_eq!(missing.metadata["error_type"], "not_found");
    }

    /// A handler that answers a WebSocket upgrade and hands the session to
    /// the test, as a socket task would hold it.
    fn upgrading(
        open: Arc<std::sync::Mutex<Option<WebSocketSession>>>,
    ) -> axum::routing::MethodRouter {
        get(
            move |Extension(context): Extension<RequestContext>| async move {
                *open.lock().unwrap() = Some(context.websocket_session());
                StatusCode::SWITCHING_PROTOCOLS
            },
        )
    }

    fn upgrade_request() -> Request<Body> {
        Request::builder()
            .uri("/v1/things/7")
            .header(header::UPGRADE, "WebSocket")
            .header(REQUEST_ID_HEADER, "session-1")
            .body(Body::empty())
            .unwrap()
    }

    #[tokio::test]
    async fn a_websocket_is_audited_as_a_success_when_its_session_ends() {
        let open = Arc::new(std::sync::Mutex::new(None));
        let (app, recorder) = recorded_app(upgrading(open.clone()));
        let response = send_request(app, upgrade_request()).await;
        assert_eq!(response.status(), StatusCode::SWITCHING_PROTOCOLS);
        drop(response);
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            recorder.audits().is_empty() && recorder.observations().is_empty(),
            "nothing is recorded while the socket is open: a metering hook \
             keeps the request's slot until its `http_request` event"
        );

        let session = open.lock().unwrap().take().expect("the handler ran");
        session.audio_in_samples(24_000, 16_000);
        session.audio_out(Duration::from_millis(2_250));
        session.end("client_closed");
        // Only the first end counts, and later clones change nothing.
        session.fail("socket_error");
        drop(session);

        let request = recorder.audit_where(request_event).await;
        assert_eq!(request.outcome, AuditOutcome::Success, "a 101 succeeded");
        assert_eq!(request.metadata["status"], "101");
        assert_eq!(request.metadata["body"], "upgraded");
        assert!(!request.metadata.contains_key("error_type"));
        assert_eq!(request.correlation_id.as_deref(), Some("session-1"));

        let ended = recorder.audit_where(session_event).await;
        assert_eq!(ended.category, AuditCategory::Inference);
        assert_eq!(ended.action, EnterpriseAction::Inference);
        assert_eq!(ended.outcome, AuditOutcome::Success);
        assert_eq!(ended.correlation_id.as_deref(), Some("session-1"));
        let observed = recorder
            .observation_where(|event| event.name == WEBSOCKET_SESSION_EVENT)
            .await;
        assert_eq!(observed.kind, ObservabilityEventKind::Inference);
        assert_eq!(observed.correlation_id.as_deref(), Some("session-1"));
        for metadata in [&ended.metadata, &observed.attributes] {
            assert_eq!(metadata["route"], "/v1/things/{thing_id}");
            assert_eq!(metadata["close_reason"], "client_closed");
            assert_eq!(metadata["audio_seconds_in"], "1.500");
            assert_eq!(metadata["audio_seconds_out"], "2.250");
            let duration: u64 = metadata["duration_ms"].parse().unwrap();
            assert!((50..5_000).contains(&duration), "duration_ms {duration}");
        }
        assert_eq!(
            recorder
                .observations()
                .iter()
                .filter(|event| event.name == "http_request")
                .count(),
            1,
            "one request event per socket"
        );
        assert_eq!(recorder.audits().len(), 2);
    }

    #[tokio::test]
    async fn a_failed_or_abandoned_websocket_session_says_so() {
        let open = Arc::new(std::sync::Mutex::new(None));
        let (app, recorder) = recorded_app(upgrading(open.clone()));

        drop(send_request(app.clone(), upgrade_request()).await);
        open.lock().unwrap().take().unwrap().fail("idle_timeout");
        let failed = recorder.audit_where(session_event).await;
        assert_eq!(failed.outcome, AuditOutcome::Failure);
        assert_eq!(failed.metadata["close_reason"], "idle_timeout");
        let request = recorder.audit_where(request_event).await;
        assert_eq!(request.outcome, AuditOutcome::Success);

        // A handler that drops the session without ending it.
        recorder.clear();
        drop(send_request(app, upgrade_request()).await);
        drop(open.lock().unwrap().take());
        let abandoned = recorder.audit_where(session_event).await;
        assert_eq!(abandoned.outcome, AuditOutcome::Unknown);
        assert_eq!(abandoned.metadata["close_reason"], "unspecified");
    }

    #[tokio::test]
    async fn a_refused_upgrade_is_an_ordinary_failed_request() {
        let (app, recorder) = recorded_app(get(
            |Extension(context): Extension<RequestContext>| async move {
                context.websocket_session().end("never_opened");
                StatusCode::BAD_REQUEST
            },
        ));
        let response = send_request(app, upgrade_request()).await;
        let _ = axum::body::to_bytes(response.into_body(), 1024).await;
        let request = recorder.audit_where(request_event).await;
        assert_eq!(request.outcome, AuditOutcome::Failure);
        assert_eq!(request.metadata["error_type"], "invalid_request");
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!recorder.audits().iter().any(session_event));
    }

    fn usage_request(path: &str) -> Request<Body> {
        Request::builder()
            .uri(path)
            .header(REQUEST_ID_HEADER, "usage-1")
            .body(Body::empty())
            .unwrap()
    }

    #[tokio::test]
    async fn a_route_that_wrote_usage_commits_it_once_when_its_body_ends() {
        let (app, recorder) = recorded_app(get(
            |Extension(context): Extension<RequestContext>| async move {
                context.usage().record(
                    InferenceUsage::tokens(
                        izwi_hooks::usage_keys::route_class::CHAT,
                        "model-a",
                        7,
                        3,
                    )
                    .with_estimate(Some(16)),
                );
                "ok"
            },
        ));
        let response = send_request(app, usage_request("/v1/things/1")).await;
        let _ = axum::body::to_bytes(response.into_body(), 1024).await;

        let usage = recorder.quota_usage_where(|_| true).await;
        assert_eq!((usage.input_units, usage.output_units), (7, 3));
        assert_eq!(usage.estimated_units, Some(16));
        assert_eq!(usage.action, EnterpriseAction::Inference);
        assert_eq!(
            usage.resource.kind,
            izwi_hooks::ResourceKind::InferenceRequest
        );
        assert_eq!(usage.resource.model_id.as_deref(), Some("model-a"));
        assert_eq!(
            usage
                .principal
                .as_ref()
                .map(|principal| principal.id.as_str()),
            Some("local-anonymous")
        );
        for (key, value) in [
            ("correlation_id", "usage-1"),
            ("model", "model-a"),
            ("route_class", "chat"),
            ("outcome", "completed"),
            ("units_kind", "tokens"),
        ] {
            assert_eq!(usage.metadata[key], value, "{key}");
        }
        let observed = recorder
            .observation_where(|event| event.name == "http_request")
            .await;
        assert_eq!(observed.attributes["route_class"], "chat");
        assert_eq!(observed.attributes["input_units"], "7");
        assert_eq!(observed.attributes["output_units"], "3");
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(recorder.quota_usages().len(), 1, "committed once");
        let audit = recorder.audit_where(request_event).await;
        assert!(!audit.metadata.contains_key("route_class"));
    }

    #[tokio::test]
    async fn a_route_that_wrote_no_usage_commits_nothing() {
        let (app, recorder) = recorded_app(get(|| async { "ok" }));
        let response = send_request(app, usage_request("/v1/things/1")).await;
        let _ = axum::body::to_bytes(response.into_body(), 1024).await;
        let observed = recorder
            .observation_where(|event| event.name == "http_request")
            .await;
        assert!(!observed.attributes.contains_key("route_class"));
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(recorder.quota_usages().is_empty());
        assert!(recorder.quota_requests().is_empty());
    }

    /// Reports a cancelled stream's usage when the stream is dropped, as a
    /// chat stream's guard does.
    struct CancelledOnDrop(UsageCell);

    impl Drop for CancelledOnDrop {
        fn drop(&mut self) {
            self.0.record(
                InferenceUsage::tokens("chat", "model-a", 0, 1)
                    .with_outcome(UsageOutcome::Cancelled),
            );
        }
    }

    #[tokio::test]
    async fn a_stream_cut_short_commits_what_its_guard_reports_on_drop() {
        let (app, recorder) = recorded_app(get(
            |Extension(context): Extension<RequestContext>| async move {
                let guard = CancelledOnDrop(context.usage());
                let body = async_stream::stream! {
                    let _guard = guard;
                    yield Ok::<_, std::convert::Infallible>(
                        axum::body::Bytes::from("data: part\n\n"),
                    );
                    std::future::pending::<()>().await;
                };
                Response::new(Body::from_stream(body))
            },
        ));
        let response = send_request(app, usage_request("/v1/things/1")).await;
        let mut body = response.into_body().into_data_stream();
        let _first = futures::StreamExt::next(&mut body).await;
        drop(body);
        let usage = recorder.quota_usage_where(|_| true).await;
        assert_eq!(usage.metadata["outcome"], "cancelled");
        assert_eq!(usage.output_units, 1);
        let audit = recorder.audit_where(request_event).await;
        assert_eq!(audit.metadata["body"], "interrupted");
    }

    #[tokio::test]
    async fn a_slow_commit_hook_neither_delays_nor_fails_the_response() {
        let (app, recorder) = recorded_app(get(
            |Extension(context): Extension<RequestContext>| async move {
                context
                    .usage()
                    .record(InferenceUsage::tokens("chat", "model-a", 1, 1));
                "ok"
            },
        ));
        recorder.delay_quota_commits(Duration::from_secs(5));
        let started = Instant::now();
        for _ in 0..2 {
            let response = send_request(app.clone(), usage_request("/v1/things/1")).await;
            assert_eq!(response.status(), StatusCode::OK);
            let body = axum::body::to_bytes(response.into_body(), 1024)
                .await
                .unwrap();
            assert_eq!(body, "ok");
        }
        assert!(started.elapsed() < Duration::from_secs(1));
        recorder.quota_usage_where(|_| true).await;
    }

    #[tokio::test]
    async fn a_metered_websocket_commits_the_audio_it_carried_when_it_ends() {
        let open = Arc::new(std::sync::Mutex::new(None));
        let (app, recorder) = recorded_app(upgrading(open.clone()));
        drop(send_request(app.clone(), upgrade_request()).await);
        let session = open.lock().unwrap().take().expect("the handler ran");
        session.meter("voice_agent", "first-model");
        session.meter("voice_agent", "model-b");
        session.audio_in_samples(32_000, 16_000);
        session.audio_out(Duration::from_millis(500));
        session.end("client_closed");
        drop(session);
        let usage = recorder.quota_usage_where(|_| true).await;
        assert_eq!(usage.metadata["correlation_id"], "session-1");
        assert_eq!(usage.metadata["route_class"], "voice_agent");
        assert_eq!(usage.metadata["model"], "model-b");
        assert_eq!(usage.metadata["audio_input_seconds"], "2.000");
        assert_eq!(usage.metadata["audio_output_seconds"], "0.500");
        assert_eq!(usage.metadata["outcome"], "completed");
        assert_eq!(usage.metadata["units_kind"], "none");
        assert!(usage.metadata.contains_key("duration_ms"));

        // A socket that is not metered as a whole commits nothing at its end.
        recorder.clear();
        drop(send_request(app, upgrade_request()).await);
        let session = open.lock().unwrap().take().expect("the handler ran");
        session.audio_in_samples(16_000, 16_000);
        session.end("client_closed");
        drop(session);
        recorder.audit_where(session_event).await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(recorder.quota_usages().is_empty());
    }

    async fn send_request(mut app: Router, request: Request<Body>) -> Response {
        app.as_service::<Body>()
            .call(request)
            .await
            .expect("request should succeed")
    }
}

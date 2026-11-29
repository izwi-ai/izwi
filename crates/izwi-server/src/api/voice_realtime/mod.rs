use axum::{
    extract::{ws::WebSocketUpgrade, Extension, State},
    response::Response,
    routing::get,
    Router,
};

use crate::api::request_context::RequestContext;
use crate::app::voice_realtime;
use crate::state::AppState;

pub fn router() -> Router<AppState> {
    Router::new().route("/voice/realtime/ws", get(ws_upgrade))
}

async fn ws_upgrade(
    ws: WebSocketUpgrade,
    State(state): State<AppState>,
    Extension(ctx): Extension<RequestContext>,
) -> Response {
    let audit = ctx.websocket_session();
    // The socket's task acts as the caller that opened it, and keeps its
    // records in that caller's scope: the socket never authenticates again.
    let actor = crate::enterprise_actions::Actor::of(&ctx);
    let owner = crate::tenancy::owner(&ctx);
    // The quota hook is asked about the caller when an input stream names
    // its models, and the session's audio is committed for it at the end.
    let usage = ctx.usage_reporter(&state.enterprise_hooks);
    ws.on_upgrade(move |socket| {
        actor.scope(voice_realtime::handle_socket(
            socket, state, usage, owner, audit,
        ))
    })
}

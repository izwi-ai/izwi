use axum::{
    routing::{get, post},
    Router,
};

use crate::state::AppState;

mod handlers;
#[cfg(test)]
pub(crate) mod tenancy_tests;

pub fn router() -> Router<AppState> {
    Router::new()
        .route(
            "/voice/profile",
            get(handlers::get_voice_profile).patch(handlers::update_voice_profile),
        )
        .route(
            "/voice/tool-servers",
            get(handlers::list_voice_tool_servers),
        )
        .route(
            "/voice/observations",
            get(handlers::list_voice_observations).delete(handlers::clear_voice_observations),
        )
        .route(
            "/voice/observations/{observation_id}",
            axum::routing::delete(handlers::delete_voice_observation),
        )
        .route(
            "/voice/sessions",
            get(handlers::list_voice_sessions).post(handlers::create_voice_session),
        )
        .route(
            "/voice/sessions/{session_id}/turns",
            get(handlers::list_voice_session_turns),
        )
        .route(
            "/voice/sessions/{session_id}/end",
            post(handlers::end_voice_session),
        )
        .route(
            "/voice/sessions/{session_id}/export",
            get(handlers::export_voice_session),
        )
        .route(
            "/voice/sessions/{session_id}",
            get(handlers::get_voice_session)
                .patch(handlers::update_voice_session)
                .delete(handlers::delete_voice_session),
        )
}

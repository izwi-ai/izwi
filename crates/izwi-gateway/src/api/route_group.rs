//! Which group of routes a request matched, as the enterprise hooks are told
//! it (`route_group`). The group comes from the route template and method
//! alone, so a hook can scope a key to a group without keeping a table of
//! this server's routes.

use axum::http::Method;

/// The group of a route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteGroup {
    /// Runs a model: speech, transcription, chat, realtime, batch creation.
    Inference,
    /// Reads, writes or deletes stored records, voices, files and settings.
    Data,
    /// Model download, load, unload, delete and other server administration.
    ModelAdmin,
    /// Health detail and metrics.
    Metrics,
    /// Probes, the API description, the UI and anything no route matched.
    Public,
}

impl RouteGroup {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Inference => "inference",
            Self::Data => "data",
            Self::ModelAdmin => "model_admin",
            Self::Metrics => "metrics",
            Self::Public => "public",
        }
    }

    /// The class of the route `template` (`/v1/models/{model}`) for
    /// `method`; `None` is a request no route matched.
    pub fn of(method: &Method, template: Option<&str>) -> Self {
        let Some(template) = template else {
            return Self::Public;
        };
        // `/internal` is a second mount of the `/v1` operations routes.
        let Some(route) = template
            .strip_prefix("/v1")
            .or_else(|| template.strip_prefix("/internal"))
            .filter(|route| route.is_empty() || route.starts_with('/'))
        else {
            return Self::Public;
        };
        if matches!(route, "/live" | "/ready") {
            return Self::Public;
        }
        if route == "/health" || under(route, "/metrics") {
            return Self::Metrics;
        }
        if under(route, "/admin") {
            return Self::ModelAdmin;
        }
        if SOCKETS.contains(&route) {
            return Self::Inference;
        }
        let renders = route.ends_with("/render") || route.ends_with("/render-jobs");
        if renders && method == Method::POST {
            return Self::Inference;
        }
        if STORED.iter().any(|prefix| under(route, prefix)) {
            return Self::Data;
        }
        // What is left creates work with POST (a transcription, a chat
        // message, a batch) and reads or deletes its records otherwise.
        if matches!(*method, Method::GET | Method::HEAD | Method::DELETE) {
            Self::Data
        } else {
            Self::Inference
        }
    }
}

/// `route` is `prefix` or a route below it.
fn under(route: &str, prefix: &str) -> bool {
    route
        .strip_prefix(prefix)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

/// WebSocket routes: a `GET` that runs a model for as long as it is open.
const SOCKETS: &[&str] = &[
    "/realtime",
    "/realtime/ws",
    "/realtime/media-stream",
    "/audio/speech/stream",
    "/speech-to-text/realtime/ws",
    "/voice/realtime/ws",
];

/// Routes that only keep records, whatever the method.
const STORED: &[&str] = &[
    "/files",
    "/media",
    "/audio/voices",
    "/audio/voice_consents",
    "/voices",
    "/voice/profile",
    "/voice/tool-servers",
    "/voice/observations",
    "/voice/sessions",
    "/jobs",
    "/onboarding",
    "/preferences",
    "/studio",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_are_classified_by_template_and_method() {
        use RouteGroup::*;
        let cases: &[(&str, Option<&str>, RouteGroup)] = &[
            ("GET", None, Public),
            ("GET", Some("/livez"), Public),
            ("GET", Some("/openapi.json"), Public),
            ("GET", Some("/v1/ready"), Public),
            ("GET", Some("/internal/live"), Public),
            ("GET", Some("/v1/health"), Metrics),
            ("GET", Some("/v1/metrics"), Metrics),
            ("GET", Some("/v1/metrics/prometheus"), Metrics),
            ("GET", Some("/internal/metrics/prometheus"), Metrics),
            ("GET", Some("/v1/admin/storage"), ModelAdmin),
            ("GET", Some("/v1/admin/models"), ModelAdmin),
            ("POST", Some("/v1/admin/models/{variant}/load"), ModelAdmin),
            ("DELETE", Some("/v1/admin/models/{variant}"), ModelAdmin),
            ("POST", Some("/internal/admin/drain"), ModelAdmin),
            ("GET", Some("/v1/realtime"), Inference),
            ("GET", Some("/v1/realtime/media-stream"), Inference),
            ("GET", Some("/v1/audio/speech/stream"), Inference),
            ("GET", Some("/v1/speech-to-text/realtime/ws"), Inference),
            ("GET", Some("/v1/voice/realtime/ws"), Inference),
            ("POST", Some("/v1/audio/speech"), Inference),
            ("POST", Some("/v1/audio/transcriptions"), Inference),
            ("POST", Some("/v1/chat/completions"), Inference),
            ("POST", Some("/v1/batches"), Inference),
            ("POST", Some("/v1/text-to-speech"), Inference),
            (
                "POST",
                Some("/v1/studio/projects/{project_id}/render-jobs"),
                Inference,
            ),
            ("GET", Some("/v1/batches/{batch_id}"), Data),
            ("GET", Some("/v1/text-to-speech/{record_id}/audio"), Data),
            ("DELETE", Some("/v1/diarizations/{record_id}"), Data),
            ("GET", Some("/v1/chat/threads/{thread_id}"), Data),
            ("GET", Some("/v1/models"), Data),
            ("POST", Some("/v1/files"), Data),
            ("POST", Some("/v1/audio/voices"), Data),
            ("GET", Some("/v1/voice/sessions/{session_id}/export"), Data),
            ("GET", Some("/v1/studio/projects/{project_id}"), Data),
            // A prefix is a whole segment: `/v1/voicemail` is not `/voices`.
            ("POST", Some("/v1/filesystem"), Inference),
            ("GET", Some("/v1alpha/metrics"), Public),
        ];
        for (method, template, expected) in cases {
            let method: Method = method.parse().unwrap();
            assert_eq!(
                RouteGroup::of(&method, *template),
                *expected,
                "{method} {template:?}"
            );
        }
    }
}

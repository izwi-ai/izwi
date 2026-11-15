//! The lifetime of one WebSocket as the enterprise hooks see it.
//!
//! A WebSocket answers `101` and then carries the whole session, so its
//! request cannot be audited when the response is written. The middleware
//! hands the request's pending audit to the session instead; when the socket
//! closes, the request event (`http_request`, `101`, success) and a
//! session-end event are recorded together, under the request's correlation
//! id. A metering hook that frees a concurrency slot on the request event
//! therefore holds the slot for as long as the socket is open.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use izwi_hooks::AuditOutcome;

use super::PendingRequestAudit;

/// Why a session nobody ended explicitly is reported to have closed.
const UNSPECIFIED_CLOSE: &str = "unspecified";

/// A handle on an open WebSocket session. Clones share one session; it ends
/// at the first [`end`](Self::end) or [`fail`](Self::fail), or when the last
/// clone is dropped.
#[derive(Clone)]
pub struct WebSocketSession(Arc<SessionInner>);

impl std::fmt::Debug for WebSocketSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WebSocketSession")
    }
}

struct SessionInner {
    opened_at: Instant,
    audio_in_micros: AtomicU64,
    audio_out_micros: AtomicU64,
    state: Mutex<SessionState>,
}

#[derive(Default)]
struct SessionState {
    /// The request's audit, held from the `101` until the session ends.
    pending: Option<(PendingRequestAudit, Duration)>,
    close: Option<(AuditOutcome, String)>,
    ended: bool,
}

/// What a session did, reported in its session-end events.
pub(super) struct SessionSummary {
    pub(super) outcome: AuditOutcome,
    pub(super) close_reason: String,
    pub(super) duration: Duration,
    pub(super) audio_in: Duration,
    pub(super) audio_out: Duration,
    /// Time from the request to its `101`.
    pub(super) upgrade_latency: Duration,
}

impl WebSocketSession {
    /// A session no request opened (a test, a socket driven directly): it
    /// counts and ends like any other and reports nothing.
    pub fn detached() -> Self {
        Self::open()
    }

    pub(super) fn open() -> Self {
        Self(Arc::new(SessionInner {
            opened_at: Instant::now(),
            audio_in_micros: AtomicU64::new(0),
            audio_out_micros: AtomicU64::new(0),
            state: Mutex::new(SessionState::default()),
        }))
    }

    /// Audio the client sent on this socket.
    pub fn audio_in(&self, audio: Duration) {
        add_audio(&self.0.audio_in_micros, audio);
    }

    /// Audio the server sent on this socket.
    pub fn audio_out(&self, audio: Duration) {
        add_audio(&self.0.audio_out_micros, audio);
    }

    /// Audio the client sent, as a count of mono samples at `sample_rate`.
    pub fn audio_in_samples(&self, samples: usize, sample_rate: u32) {
        self.audio_in(samples_duration(samples, sample_rate));
    }

    /// Audio the server sent, as a count of mono samples at `sample_rate`.
    pub fn audio_out_samples(&self, samples: usize, sample_rate: u32) {
        self.audio_out(samples_duration(samples, sample_rate));
    }

    /// The session closed as intended (`client_closed`, `completed`, ...).
    /// Only the first end of a session counts.
    pub fn end(&self, reason: &str) {
        self.close(AuditOutcome::Success, reason);
    }

    /// The session was cut short (`socket_error`, `idle_timeout`, ...).
    pub fn fail(&self, reason: &str) {
        self.close(AuditOutcome::Failure, reason);
    }

    fn close(&self, outcome: AuditOutcome, reason: &str) {
        let pending = {
            let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.close.is_none() {
                state.close = Some((outcome, reason.to_string()));
            }
            state.ended = true;
            state.pending.take()
        };
        if let Some(pending) = pending {
            self.0.report(pending);
        }
    }

    /// The upgrade was answered `101`: the request's audit now waits for the
    /// session to end.
    pub(super) fn arm(&self, pending: PendingRequestAudit) {
        let upgrade_latency = pending.received_at.elapsed();
        let ended = {
            let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.ended {
                Some(pending)
            } else {
                state.pending = Some((pending, upgrade_latency));
                None
            }
        };
        if let Some(pending) = ended {
            self.0.report((pending, upgrade_latency));
        }
    }
}

impl SessionInner {
    fn report(&self, (pending, upgrade_latency): (PendingRequestAudit, Duration)) {
        let (outcome, close_reason) = self
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .close
            .clone()
            .unwrap_or((AuditOutcome::Unknown, UNSPECIFIED_CLOSE.to_string()));
        pending.finish_session(SessionSummary {
            outcome,
            close_reason,
            duration: self.opened_at.elapsed(),
            audio_in: Duration::from_micros(self.audio_in_micros.load(Ordering::Relaxed)),
            audio_out: Duration::from_micros(self.audio_out_micros.load(Ordering::Relaxed)),
            upgrade_latency,
        });
    }
}

impl Drop for SessionInner {
    fn drop(&mut self) {
        let pending = self
            .state
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .pending
            .take();
        if let Some(pending) = pending {
            self.report(pending);
        }
    }
}

fn add_audio(total: &AtomicU64, audio: Duration) {
    let micros = u64::try_from(audio.as_micros()).unwrap_or(u64::MAX);
    // 2^64 microseconds is 584,000 years of audio: this cannot wrap.
    total.fetch_add(micros, Ordering::Relaxed);
}

fn samples_duration(samples: usize, sample_rate: u32) -> Duration {
    if sample_rate == 0 {
        return Duration::ZERO;
    }
    Duration::from_secs_f64(samples as f64 / f64::from(sample_rate))
}

//! The CPU threads long files decode on.
//!
//! One thread spends about 4.5 s on a 49-minute MP3 (decode, resample and
//! filter), all of it before the model can start. Files of a megabyte and up
//! share that work between a few threads, taken from one small pool so that
//! many files at once leave the server its cores.

use std::sync::atomic::{AtomicUsize, Ordering};

/// The most threads one file decodes on.
pub(crate) const AUDIO_DECODE_THREADS_ENV: &str = "IZWI_AUDIO_DECODE_THREADS";
const DEFAULT_MAX_THREADS: usize = 4;
/// Encoded bytes from which a file is worth more than one thread: a minute of
/// 128 kbit/s MP3. Shorter files decode in milliseconds.
const MIN_SOURCE_BYTES: usize = 1024 * 1024;

/// Threads helping a decode at the moment, across every file.
static HELPERS: AtomicUsize = AtomicUsize::new(0);

/// `(threads of one file, helpers of all files)` for `cores`: helpers never
/// take more than half the cores, and the setting only narrows or widens the
/// file's share.
fn thread_limits(setting: Option<usize>, cores: usize) -> (usize, usize) {
    let helpers = cores / 2;
    let file = setting
        .filter(|threads| *threads > 0)
        .unwrap_or(DEFAULT_MAX_THREADS)
        .min(helpers + 1);
    (file, helpers)
}

fn configured_limits() -> (usize, usize) {
    static LIMITS: crate::env::ReadOnce<(usize, usize)> = crate::env::ReadOnce::new(|| {
        thread_limits(
            crate::env::value(AUDIO_DECODE_THREADS_ENV).and_then(|raw| raw.parse().ok()),
            std::thread::available_parallelism().map_or(1, usize::from),
        )
    });
    LIMITS.get()
}

/// The threads one decode may use, returned to the pool on drop: the calling
/// thread and the helpers that were free.
#[derive(Debug)]
pub(super) struct DecodeThreads {
    helpers: usize,
}

impl DecodeThreads {
    /// The calling thread alone.
    pub(super) const fn one() -> Self {
        Self { helpers: 0 }
    }

    /// The threads for an encoded file of `source_bytes`.
    pub(super) fn for_source(source_bytes: usize) -> Self {
        if source_bytes < MIN_SOURCE_BYTES {
            return Self::one();
        }
        let (file, all) = configured_limits();
        Self::take(&HELPERS, file.saturating_sub(1), all)
    }

    fn take(in_use: &AtomicUsize, wanted: usize, limit: usize) -> Self {
        let mut helpers = 0;
        let _ = in_use.try_update(Ordering::AcqRel, Ordering::Acquire, |used| {
            helpers = wanted.min(limit.saturating_sub(used));
            Some(used + helpers)
        });
        Self { helpers }
    }

    pub(super) fn count(&self) -> usize {
        self.helpers + 1
    }
}

impl Drop for DecodeThreads {
    fn drop(&mut self) {
        if self.helpers > 0 {
            HELPERS.fetch_sub(self.helpers, Ordering::AcqRel);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_decodes_on_a_few_threads_and_leaves_half_the_cores() {
        assert_eq!(thread_limits(None, 8), (4, 4));
        assert_eq!(thread_limits(None, 64), (4, 32));
        assert_eq!(thread_limits(None, 4), (3, 2));
        assert_eq!(thread_limits(None, 1), (1, 0));
        assert_eq!(thread_limits(Some(1), 8), (1, 4));
        assert_eq!(thread_limits(Some(16), 8), (5, 4));
        assert_eq!(thread_limits(Some(0), 8), (4, 4));
    }

    #[test]
    fn files_at_once_share_the_helpers() {
        // Its own counter: other tests decode long files meanwhile.
        let in_use = AtomicUsize::new(0);
        let threads = |wanted| {
            let taken = DecodeThreads::take(&in_use, wanted, 4);
            let count = taken.count();
            std::mem::forget(taken);
            count
        };
        assert_eq!(threads(3), 4);
        assert_eq!(threads(3), 2);
        assert_eq!(threads(3), 1);
    }

    #[test]
    fn a_short_file_decodes_on_the_calling_thread() {
        assert_eq!(DecodeThreads::for_source(MIN_SOURCE_BYTES - 1).count(), 1);
    }
}

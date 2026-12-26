//! How many chunk rows long files keep in flight.
//!
//! One file at the engine row width leaves most of a GPU's decode rows empty:
//! on an L40S a 49-minute file took 9.2 s in Cohere Transcribe 2.0 at 8 rows
//! and 6.2 s at 24; on a later build it took 4.8 s at 24 and 3.9 s at 48. As
//! many rows in front of a short request cost it seconds. So files take the
//! wide share only while the runtime holds no live request ([`LiveJobs`]),
//! and fall back to the engine row width the moment one arrives: rows already
//! running finish, and no new one starts until the file is back under its
//! share.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::oneshot;

use crate::runtime::coordinator::LiveJobs;

/// How long files keep to the narrow share after the last live request left,
/// so a steady trickle of short requests does not meet a wide file each time.
const LIVE_HOLD: Duration = Duration::from_secs(2);
/// How often waiting rows look again: the hold lapses without an event.
const RECHECK: Duration = Duration::from_millis(50);

/// The most rows one file and all files together keep in flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowShare {
    pub(crate) file: usize,
    pub(crate) total: usize,
}

impl RowShare {
    /// One file's part of this share beside `files` files with rows.
    fn per_file(self, files: usize) -> usize {
        self.file.min(self.total.div_ceil(files.max(1))).max(1)
    }
}

#[derive(Debug, Default)]
struct GateState {
    next_file: u64,
    /// Rows in flight of every open file.
    files: HashMap<u64, usize>,
    rows: usize,
    /// Rows waiting for a place, in arrival order across files.
    waiting: VecDeque<WaitingRow>,
}

impl GateState {
    /// The open files with a row in flight or waiting.
    fn files_with_rows(&self) -> usize {
        self.files
            .iter()
            .filter(|(id, rows)| **rows > 0 || self.waiting.iter().any(|row| row.file == **id))
            .count()
    }
}

#[derive(Debug)]
struct WaitingRow {
    file: u64,
    wide: RowShare,
    admit: oneshot::Sender<RowPermit>,
}

/// The gate every chunk row of a runtime passes.
#[derive(Debug)]
pub(crate) struct ChunkRowGate {
    narrow: RowShare,
    live: Arc<LiveJobs>,
    state: Mutex<GateState>,
}

impl ChunkRowGate {
    pub(crate) fn new(narrow: RowShare, live: Arc<LiveJobs>) -> Self {
        Self {
            narrow,
            live,
            state: Mutex::default(),
        }
    }

    /// The share files fall back to beside live requests.
    pub(crate) fn narrow(&self) -> RowShare {
        self.narrow
    }

    /// Open a file whose rows may take `wide` while nobody else is waiting
    /// (never less than the narrow share).
    pub(crate) fn open_file(self: &Arc<Self>, wide: RowShare) -> FileRows {
        let mut state = self.state();
        let id = state.next_file;
        state.next_file += 1;
        state.files.insert(id, 0);
        FileRows {
            gate: self.clone(),
            id,
            wide: RowShare {
                file: wide.file.max(self.narrow.file),
                total: wide.total.max(self.narrow.total),
            },
        }
    }

    fn state(&self) -> std::sync::MutexGuard<'_, GateState> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Admit every waiting row that fits, oldest first. A row whose file is
    /// at its share lets the rows of other files pass.
    fn admit_waiting(self: &Arc<Self>) {
        let live = self.live.present(LIVE_HOLD);
        let mut state = self.state();
        // A file still being decoded or on its last rows leaves its part to
        // the others.
        let files = state.files_with_rows();
        let mut index = 0;
        while index < state.waiting.len() {
            let row = &state.waiting[index];
            let share = if live { self.narrow } else { row.wide };
            let held = state.files.get(&row.file).copied();
            if row.admit.is_closed() || held.is_none() {
                state.waiting.remove(index);
                continue;
            }
            if state.rows >= share.total || held.is_some_and(|rows| rows >= share.per_file(files)) {
                index += 1;
                continue;
            }
            let Some(WaitingRow { file, admit, .. }) = state.waiting.remove(index) else {
                break;
            };
            let permit = RowPermit {
                gate: Some(self.clone()),
                file,
            };
            match admit.send(permit) {
                Ok(()) => {
                    state.rows += 1;
                    *state.files.entry(file).or_default() += 1;
                }
                // The row was cancelled meanwhile: its place was never taken.
                Err(mut permit) => permit.gate = None,
            }
        }
    }
}

/// An open file at the gate; closing it returns its share to the others.
#[derive(Debug)]
pub(crate) struct FileRows {
    gate: Arc<ChunkRowGate>,
    id: u64,
    wide: RowShare,
}

impl FileRows {
    /// The most rows this file ever keeps in flight.
    pub(crate) fn max_in_flight(&self) -> usize {
        self.wide.file
    }

    /// Wait for a place for one row. Dropping the future gives it up.
    pub(crate) async fn acquire(&self) -> RowPermit {
        let (admit, mut admitted) = oneshot::channel();
        self.gate.state().waiting.push_back(WaitingRow {
            file: self.id,
            wide: self.wide,
            admit,
        });
        loop {
            self.gate.admit_waiting();
            if let Ok(Ok(permit)) = tokio::time::timeout(RECHECK, &mut admitted).await {
                return permit;
            }
        }
    }
}

impl Drop for FileRows {
    fn drop(&mut self) {
        self.gate.state().files.remove(&self.id);
        self.gate.admit_waiting();
    }
}

/// One row's place, held until its transcript is back.
#[derive(Debug)]
pub(crate) struct RowPermit {
    /// `None` for a permit that never took its place.
    gate: Option<Arc<ChunkRowGate>>,
    file: u64,
}

impl Drop for RowPermit {
    fn drop(&mut self) {
        let Some(gate) = self.gate.take() else {
            return;
        };
        {
            let mut state = gate.state();
            state.rows = state.rows.saturating_sub(1);
            if let Some(rows) = state.files.get_mut(&self.file) {
                *rows = rows.saturating_sub(1);
            }
        }
        gate.admit_waiting();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::FutureExt;

    const NARROW: RowShare = RowShare { file: 8, total: 16 };
    const WIDE: RowShare = RowShare {
        file: 24,
        total: 48,
    };

    fn gate(live: &Arc<LiveJobs>) -> Arc<ChunkRowGate> {
        Arc::new(ChunkRowGate::new(NARROW, live.clone()))
    }

    /// Permits `file` gets without anyone giving one up.
    fn take(file: &FileRows, permits: &mut Vec<RowPermit>) -> usize {
        let before = permits.len();
        while let Some(permit) = file.acquire().now_or_never() {
            permits.push(permit);
        }
        permits.len() - before
    }

    #[tokio::test]
    async fn a_file_alone_takes_the_wide_share_and_yields_to_a_live_request() {
        let live = Arc::new(LiveJobs::default());
        let gate = gate(&live);
        let file = gate.open_file(WIDE);
        let mut permits = Vec::new();
        assert_eq!(take(&file, &mut permits), 24);

        // A live request arrives: rows drain to the narrow share before any
        // new one starts.
        let request = live.enter();
        permits.truncate(8);
        assert_eq!(take(&file, &mut permits), 0);
        permits.truncate(7);
        assert_eq!(take(&file, &mut permits), 1);

        // It leaves: the file stays narrow for the hold, then widens.
        drop(request);
        assert_eq!(take(&file, &mut permits), 0);
        live.lapse();
        assert_eq!(take(&file, &mut permits), 16);
    }

    #[tokio::test]
    async fn files_share_what_one_would_take() {
        let live = Arc::new(LiveJobs::default());
        let gate = gate(&live);
        let files = [(); 4].map(|()| gate.open_file(WIDE));
        let first_rows = || {
            files
                .iter()
                .map(|file| vec![file.acquire().now_or_never().expect("a free place")])
                .collect::<Vec<_>>()
        };
        let mut permits = first_rows();
        for (file, permits) in files.iter().zip(&mut permits) {
            assert_eq!(take(file, permits), 11, "beside its first row");
        }
        drop(permits);
        let _request = live.enter();
        let mut permits = first_rows();
        for (file, permits) in files.iter().zip(&mut permits) {
            assert_eq!(take(file, permits), 3);
        }
        // A closed file's rows still count until they finish, but its share
        // goes to the others.
        let [first, second, ..] = files;
        drop(first);
        permits.remove(0);
        assert_eq!(take(&second, &mut permits[0]), 2);
    }

    /// Files still being decoded, or on their last rows, hold nothing back.
    #[tokio::test]
    async fn a_file_without_rows_leaves_its_share_to_the_others() {
        let live = Arc::new(LiveJobs::default());
        let gate = gate(&live);
        let _request = live.enter();
        let files = [(); 4].map(|()| gate.open_file(WIDE));
        let (mut busy, mut other) = (Vec::new(), Vec::new());
        assert_eq!(take(&files[0], &mut busy), 8);
        assert_eq!(take(&files[1], &mut other), 8);
        // A third file waits for a row: the first gives up places as its
        // rows finish, down to a third of them.
        let mut third = Box::pin(files[2].acquire());
        assert!((&mut third).now_or_never().is_none());
        busy.truncate(5);
        let _held = (&mut third).now_or_never().expect("a place came free");
        assert_eq!(take(&files[0], &mut busy), 1);
    }

    #[tokio::test]
    async fn a_waiting_row_is_admitted_when_one_finishes() {
        let gate = gate(&Arc::new(LiveJobs::default()));
        let file = Arc::new(gate.open_file(RowShare { file: 1, total: 1 }));
        let mut permits = Vec::new();
        assert_eq!(take(&file, &mut permits), 8, "never below the narrow share");
        let waiting = tokio::spawn({
            let file = file.clone();
            async move { file.acquire().await }
        });
        tokio::task::yield_now().await;
        assert!(!waiting.is_finished());
        permits.pop();
        waiting.await.unwrap();
    }

    #[tokio::test]
    async fn a_cancelled_row_leaves_no_place_behind() {
        let gate = gate(&Arc::new(LiveJobs::default()));
        let file = gate.open_file(NARROW);
        let mut permits = Vec::new();
        take(&file, &mut permits);
        // Queued and dropped, before and after its place comes free.
        assert!(file.acquire().now_or_never().is_none());
        let mut admitted = Box::pin(file.acquire());
        assert!((&mut admitted).now_or_never().is_none());
        permits.pop();
        drop(admitted);
        assert_eq!(take(&file, &mut permits), 1);
        drop(permits);
        assert_eq!(gate.state().rows, 0);
        assert_eq!(gate.state().files[&file.id], 0);
    }
}

//! Cross-request ASR encoder batchers: Qwen3-ASR, Whisper, Cohere Transcribe
//! 2, Granite Speech 4.1 and 5.0, VibeVoice, Parakeet, Nemotron and Rumble
//! encoder work
//! queued by request preparation and run as one batch.

use super::*;

pub(super) type QwenAsrEncoderOutcome = PreparationRowOutcome<Qwen3AsrPreparedAudio>;

pub(super) struct QwenAsrEncoderPending {
    pub(super) job: JobLease,
    pub(super) contract: LoadedExecutionContract,
    pub(super) model: AsrModelLease,
    /// The model's catalog name, for the ASR metrics.
    pub(super) model_label: &'static str,
    /// The host log-mel, dropped once the encode has read it.
    pub(super) features: Qwen3AsrHostFeatures,
    pub(super) geometry: Qwen3AsrAudioPreparationGeometry,
    pub(super) retained_host_bytes: u64,
    pub(super) cancellation: PreparationCancellation,
    pub(super) response: Option<oneshot::Sender<QwenAsrEncoderOutcome>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct QwenAsrEncoderQueueKey {
    pub(super) binding: AdapterBindingKey,
    pub(super) mel_frame_bucket: usize,
}

pub(super) struct QwenAsrEncoderBatcher {
    pub(super) coordinator: Arc<InferenceCoordinator>,
    pub(super) formation: EncoderBatchFormation<QwenAsrEncoderQueueKey, QwenAsrEncoderPending>,
}

pub(super) type WhisperEncoderOutcome = PreparationRowOutcome<WhisperPreparedWindow>;

pub(super) struct WhisperEncoderPending {
    pub(super) job: JobLease,
    pub(super) contract: LoadedExecutionContract,
    pub(super) model: AsrModelLease,
    /// The model's catalog name, for the ASR metrics.
    pub(super) model_label: &'static str,
    /// The host log-mel, dropped once the encode has read it.
    pub(super) features: WhisperHostFeatures,
    pub(super) geometry: WhisperWindowPreparationGeometry,
    pub(super) retained_host_bytes: u64,
    pub(super) cancellation: PreparationCancellation,
    pub(super) response: Option<oneshot::Sender<WhisperEncoderOutcome>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct WhisperEncoderQueueKey {
    pub(super) binding: AdapterBindingKey,
    pub(super) mel_frame_bucket: usize,
}

pub(super) struct WhisperEncoderBatcher {
    pub(super) coordinator: Arc<InferenceCoordinator>,
    /// Paces the encoder passes against the decode on CUDA.
    pub(super) pacer: EncoderPassPacer<AdapterBindingKey, WhisperPreparedWindow>,
    pub(super) formation: EncoderBatchFormation<WhisperEncoderQueueKey, WhisperEncoderPending>,
}

pub(super) type CohereTranscribe2EncoderOutcome =
    PreparationRowOutcome<CohereTranscribe2PreparedWindow>;

pub(super) struct CohereTranscribe2EncoderPending {
    pub(super) job: JobLease,
    pub(super) contract: LoadedExecutionContract,
    pub(super) model: AsrModelLease,
    /// The model's catalog name, for the ASR metrics.
    pub(super) model_label: &'static str,
    /// The host log-mel, dropped once the encode has read it.
    pub(super) features: CohereTranscribe2HostFeatures,
    pub(super) geometry: CohereTranscribe2WindowGeometry,
    pub(super) retained_host_bytes: u64,
    pub(super) cancellation: PreparationCancellation,
    pub(super) response: Option<oneshot::Sender<CohereTranscribe2EncoderOutcome>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct CohereTranscribe2EncoderQueueKey {
    pub(super) binding: AdapterBindingKey,
    pub(super) mel_frame_bucket: usize,
}

pub(super) struct CohereTranscribe2EncoderBatcher {
    pub(super) coordinator: Arc<InferenceCoordinator>,
    /// Paces the encoder passes against the decode on CUDA.
    pub(super) pacer: EncoderPassPacer<AdapterBindingKey, CohereTranscribe2PreparedWindow>,
    pub(super) formation:
        EncoderBatchFormation<CohereTranscribe2EncoderQueueKey, CohereTranscribe2EncoderPending>,
}

pub(super) type VibeVoiceEncoderOutcome = PreparationRowOutcome<VibeVoiceAsrPreparedArtifact>;

pub(super) type ParakeetEncoderOutcome =
    PreparationRowOutcome<Arc<ParakeetPreparedEncoderArtifact>>;

pub(super) struct ParakeetEncoderPending {
    pub(super) job: JobLease,
    pub(super) contract: LoadedExecutionContract,
    pub(super) model: AsrModelLease,
    /// The model's catalog name, for the batch-width metric.
    pub(super) model_label: &'static str,
    pub(super) backend: BackendKind,
    /// The host log-mel, dropped once the encode has read it.
    pub(super) features: ParakeetHostFeatures,
    pub(super) language: Option<String>,
    /// Host bytes the request keeps after the encode: its input, not the
    /// features.
    pub(super) retained_host_bytes: u64,
    /// The admitted ceiling of the row's encoder output.
    pub(super) retained_device_ceiling: u64,
    pub(super) cancellation: PreparationCancellation,
    pub(super) response: Option<oneshot::Sender<ParakeetEncoderOutcome>>,
}

pub(super) type NemotronEncoderOutcome =
    PreparationRowOutcome<Arc<NemotronPreparedEncoderArtifact>>;

pub(super) struct NemotronEncoderPending {
    pub(super) job: JobLease,
    pub(super) contract: LoadedExecutionContract,
    pub(super) model: AsrModelLease,
    /// The model's catalog name, for the batch-width metric.
    pub(super) model_label: &'static str,
    pub(super) backend: BackendKind,
    /// The host log-mel and prompt, dropped once the encode has read them.
    pub(super) features: NemotronHostFeatures,
    /// Host bytes the request keeps after the encode: its input, not the
    /// features.
    pub(super) retained_host_bytes: u64,
    /// The admitted ceiling of the row's encoder projection.
    pub(super) retained_device_ceiling: u64,
    pub(super) cancellation: PreparationCancellation,
    pub(super) response: Option<oneshot::Sender<NemotronEncoderOutcome>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct NemotronEncoderQueueKey {
    pub(super) binding: AdapterBindingKey,
    /// Encoder frames rounded up to a power of two, so padding a row to
    /// its batch's longest row adds less than its own length.
    pub(super) encoded_len_bucket: usize,
}

pub(super) struct NemotronEncoderBatcher {
    pub(super) coordinator: Arc<InferenceCoordinator>,
    pub(super) formation: EncoderBatchFormation<NemotronEncoderQueueKey, NemotronEncoderPending>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct ParakeetEncoderQueueKey {
    pub(super) binding: AdapterBindingKey,
    /// Encoder frames rounded up to a power of two, so padding a row to
    /// its batch's longest row adds less than its own length.
    pub(super) encoded_len_bucket: usize,
}

pub(super) struct ParakeetEncoderBatcher {
    pub(super) coordinator: Arc<InferenceCoordinator>,
    pub(super) formation: EncoderBatchFormation<ParakeetEncoderQueueKey, ParakeetEncoderPending>,
    /// The engine's live demand per model, which a long batch row checks
    /// between its window groups.
    pub(super) live_demand: Arc<crate::engine::LiveDemandBoard>,
}

/// A row waiting for an encoder batch.
pub(super) trait EncoderBatchRow {
    /// The workload class of the row's request, which orders the rows of a
    /// queue longer than one batch.
    fn workload_class(&self) -> WorkloadClass;

    /// The request's deadline, which bounds how long a runner that takes
    /// the device before its batch ([`EncoderBatchFormation::run_bound`])
    /// waits for it.
    fn deadline(&self) -> Option<Instant> {
        None
    }

    /// The model's catalog name, which labels how long the row waited for
    /// its batch.
    fn model_label(&self) -> Option<&'static str> {
        None
    }
}

macro_rules! encoder_batch_row {
    ($($pending:ty),+ $(,)?) => {$(
        impl EncoderBatchRow for $pending {
            fn workload_class(&self) -> WorkloadClass {
                self.job.spec.workload_class
            }

            fn deadline(&self) -> Option<Instant> {
                self.job.spec.deadline
            }

            fn model_label(&self) -> Option<&'static str> {
                Some(self.model_label)
            }
        }
    )+};
}

encoder_batch_row!(
    QwenAsrEncoderPending,
    WhisperEncoderPending,
    CohereTranscribe2EncoderPending,
    ParakeetEncoderPending,
    NemotronEncoderPending,
    GraniteSpeechEncoderPending,
    GraniteSpeech5EncoderPending,
    RumbleEncoderPending,
);

/// Forms one encoder's cross-request batches with at most one batch in
/// flight per key. Rows that arrive while their key's batch runs wait, and
/// form the key's next batch when it completes, so requests that arrive
/// staggered still batch under load. Every batched encoder here forms its
/// batches this way; a queue drained one yield after its first row (the
/// older shape) runs each row as a batch of one behind a busy device.
///
/// When more rows wait than one batch holds, the batch takes the rows of
/// the heaviest workload classes, oldest first within a class, so a live
/// request's audio is not encoded behind a backlog of batch work. Keys and
/// widths are the same for every class, so batch shapes do not change.
pub(super) struct EncoderBatchFormation<K, P> {
    /// A key's queue exists exactly while a runner drains it.
    queues: std::sync::Mutex<HashMap<K, VecDeque<QueuedEncoderRow<P>>>>,
}

/// A waiting row and when it was queued.
struct QueuedEncoderRow<P> {
    queued_at: Instant,
    row: P,
}

/// How often a paced runner ([`EncoderBatchFormation::run_paced`]) that
/// chose to wait looks at its queue again.
const PACED_ENCODER_POLL: Duration = Duration::from_millis(1);

/// The longest a row above the batch classes is passed over for rows of
/// heavier classes; from then on it ranks by age alone.
const ENCODER_MAX_YIELD: Duration = Duration::from_secs(5);

/// Encoded rows still decoding from which a pass is paced, for a
/// family whose pass is wider than its prefill.
const PACED_ENCODER_HOLD_ROWS: usize = 8;

/// What a key's waiting rows ask of the device.
#[derive(Debug, Clone, Copy)]
pub(super) struct EncoderQueueDemand {
    pub(super) rows: usize,
    /// How long the oldest waiting row has waited.
    pub(super) oldest_wait: Duration,
    /// The service weight of the heaviest waiting workload class.
    pub(super) weight: u64,
    /// The latest deadline, when every waiting row has one.
    pub(super) deadline: Option<Instant>,
}

/// What a paced runner does next.
enum PacedEncoderBatch<P> {
    Run(Vec<P>),
    Wait,
    Retired,
}

/// A runner that unwinds drops its key's waiting rows, whose submitters
/// then fail, and frees the key for a new runner.
struct AbandonEncoderRunner<'a, K: Eq + std::hash::Hash, P: EncoderBatchRow> {
    formation: &'a EncoderBatchFormation<K, P>,
    key: &'a K,
    armed: bool,
}

impl<K: Eq + std::hash::Hash, P: EncoderBatchRow> Drop for AbandonEncoderRunner<'_, K, P> {
    fn drop(&mut self) {
        if self.armed {
            let rows = self.formation.queues().remove(self.key);
            drop(rows);
        }
    }
}

impl<K: Eq + std::hash::Hash, P: EncoderBatchRow> EncoderBatchFormation<K, P> {
    pub(super) fn new() -> Self {
        Self {
            queues: std::sync::Mutex::new(HashMap::new()),
        }
    }

    fn queues(&self) -> std::sync::MutexGuard<'_, HashMap<K, VecDeque<QueuedEncoderRow<P>>>> {
        self.queues
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Queues `row` under `key`. True when the key had no runner: the
    /// caller then starts one with [`Self::run`].
    pub(super) fn push(&self, key: K, row: P) -> bool {
        let row = QueuedEncoderRow {
            queued_at: Instant::now(),
            row,
        };
        let mut queues = self.queues();
        match queues.get_mut(&key) {
            Some(queue) => {
                queue.push_back(row);
                false
            }
            None => {
                queues.insert(key, VecDeque::from([row]));
                true
            }
        }
    }

    /// Runs `key`'s batches of at most `max_width` rows one after another
    /// until its queue is empty. Rows already runnable in this executor
    /// turn join the first batch.
    pub(super) async fn run<F, Fut>(&self, key: &K, max_width: usize, mut run_batch: F)
    where
        F: FnMut(Vec<P>) -> Fut,
        Fut: std::future::Future<Output = ()>,
    {
        let mut abandon = AbandonEncoderRunner {
            formation: self,
            key,
            armed: true,
        };
        yield_now().await;
        while let Some(batch) = self.next_batch(key, max_width) {
            run_batch(batch).await;
        }
        abandon.armed = false;
    }

    /// [`Self::run`] with each batch's width chosen by `width`, which is
    /// handed the rows waiting and how long the oldest of them has waited
    /// and returns the rows to take now (clamped to `1..=max_width`), or
    /// `None` to look again after [`PACED_ENCODER_POLL`]. Rows already
    /// runnable in this executor turn are queued before the first look.
    pub(super) async fn run_paced<W, F, Fut>(
        &self,
        key: &K,
        max_width: usize,
        mut width: W,
        mut run_batch: F,
    ) where
        W: FnMut(usize, Duration) -> Option<usize>,
        F: FnMut(Vec<P>) -> Fut,
        Fut: std::future::Future<Output = ()>,
    {
        let mut abandon = AbandonEncoderRunner {
            formation: self,
            key,
            armed: true,
        };
        yield_now().await;
        loop {
            match self.next_paced_batch(key, max_width, &mut width) {
                PacedEncoderBatch::Run(batch) => run_batch(batch).await,
                PacedEncoderBatch::Wait => tokio::time::sleep(PACED_ENCODER_POLL).await,
                PacedEncoderBatch::Retired => break,
            }
        }
        abandon.armed = false;
    }

    /// [`Self::run`] for a runner that takes the device before it forms a
    /// batch. Each turn: `ready` is asked whether the waiting rows should
    /// run now (asked again after [`PACED_ENCODER_POLL`] while it says no),
    /// `acquire` awaits the device, and only then is the batch taken, so it
    /// holds every row that arrived while the runner waited for either.
    /// `run_batch` gets the batch and what `acquire` returned.
    pub(super) async fn run_bound<R, A, AFut, D, F, Fut>(
        &self,
        key: &K,
        max_width: usize,
        mut ready: R,
        mut acquire: A,
        mut run_batch: F,
    ) where
        R: FnMut(EncoderQueueDemand) -> bool,
        A: FnMut(EncoderQueueDemand) -> AFut,
        AFut: std::future::Future<Output = D>,
        F: FnMut(Vec<P>, D) -> Fut,
        Fut: std::future::Future<Output = ()>,
    {
        let mut abandon = AbandonEncoderRunner {
            formation: self,
            key,
            armed: true,
        };
        yield_now().await;
        while let Some(demand) = self.demand(key) {
            if !ready(demand) {
                tokio::time::sleep(PACED_ENCODER_POLL).await;
                continue;
            }
            let dispatch = acquire(demand).await;
            // Only this runner takes rows off its key, so the rows that
            // asked for the device are still here.
            let Some(batch) = self.next_batch(key, max_width) else {
                break;
            };
            run_batch(batch, dispatch).await;
        }
        abandon.armed = false;
    }

    /// What the key's waiting rows ask of the device, or `None` after
    /// retiring its empty queue.
    fn demand(&self, key: &K) -> Option<EncoderQueueDemand> {
        let mut queues = self.queues();
        let queue = queues.get_mut(key)?;
        let Some(oldest) = queue.iter().map(|queued| queued.queued_at).min() else {
            queues.remove(key);
            return None;
        };
        let deadlines = queue
            .iter()
            .map(|queued| queued.row.deadline())
            .collect::<Option<Vec<_>>>();
        Some(EncoderQueueDemand {
            rows: queue.len(),
            oldest_wait: oldest.elapsed(),
            weight: queue
                .iter()
                .map(|queued| queued.row.workload_class().service_weight())
                .max()
                .unwrap_or(1),
            deadline: deadlines.and_then(|deadlines| deadlines.into_iter().max()),
        })
    }

    /// The key's next batch, or `None` after retiring its empty queue.
    fn next_batch(&self, key: &K, max_width: usize) -> Option<Vec<P>> {
        let mut queues = self.queues();
        let queue = queues.get_mut(key)?;
        if queue.is_empty() {
            queues.remove(key);
            return None;
        }
        let width = queue.len().min(max_width.max(1));
        Some(Self::take(queue, width))
    }

    /// What a paced runner does next: run the batch `width` sizes, wait,
    /// or retire the key's empty queue.
    fn next_paced_batch(
        &self,
        key: &K,
        max_width: usize,
        width: &mut impl FnMut(usize, Duration) -> Option<usize>,
    ) -> PacedEncoderBatch<P> {
        let mut queues = self.queues();
        let Some(queue) = queues.get_mut(key) else {
            return PacedEncoderBatch::Retired;
        };
        let Some(oldest) = queue.iter().map(|queued| queued.queued_at).min() else {
            queues.remove(key);
            return PacedEncoderBatch::Retired;
        };
        match width(queue.len(), oldest.elapsed()) {
            Some(rows) => {
                let rows = rows.clamp(1, max_width.max(1)).min(queue.len());
                PacedEncoderBatch::Run(Self::take(queue, rows))
            }
            None => PacedEncoderBatch::Wait,
        }
    }

    /// Take `width` rows off a queue: the heaviest workload classes first,
    /// oldest first within a class, held in arrival order. A row an online
    /// caller waits for yields to heavier classes for [`ENCODER_MAX_YIELD`]
    /// only, so a long file still finishes behind an unbroken run of short
    /// requests.
    fn take(queue: &mut VecDeque<QueuedEncoderRow<P>>, width: usize) -> Vec<P> {
        // The sort is stable, so rows of one class stay oldest first and a
        // queue of one class yields its first `width` rows, as it always has.
        let mut order = (0..queue.len()).collect::<Vec<_>>();
        order.sort_by_key(|&row| {
            let weight = queue[row].row.workload_class().service_weight();
            let overdue = weight >= WorkloadClass::Online.service_weight()
                && queue[row].queued_at.elapsed() >= ENCODER_MAX_YIELD;
            std::cmp::Reverse(if overdue { u64::MAX } else { weight })
        });
        let mut taken = order[..width].to_vec();
        taken.sort_unstable();
        // Removing from the back keeps the earlier indices valid; the batch
        // holds its rows in arrival order.
        let mut batch = taken
            .into_iter()
            .rev()
            .filter_map(|row| queue.remove(row))
            .map(|queued| {
                if let Some(model) = queued.row.model_label() {
                    crate::engine::metrics::record_asr_encoder_queue_wait(
                        model,
                        queued.queued_at.elapsed(),
                    );
                }
                queued.row
            })
            .collect::<Vec<_>>();
        batch.reverse();
        batch
    }
}

/// Whether Whisper's and Cohere Transcribe 2's encoder runners take the
/// device before they form a batch ([`EncoderBatchFormation::run_bound`]).
pub(super) const ASR_ENCODER_LATE_BINDING_ENV: &str = "IZWI_ASR_ENCODER_LATE_BINDING";
/// Decode time a paced encoder owes after each pass, as a percentage of
/// the pass's own time.
pub(super) const ASR_ENCODER_PACE_PERCENT_ENV: &str = "IZWI_ASR_ENCODER_PACE_PERCENT";
const ASR_ENCODER_DEFAULT_PACE_PERCENT: u32 = 200;
/// The longest a Whisper row waits in front of the encoder on CUDA. Off:
/// Whisper pads every clip to its 30 s window, and on an L40S its encoder
/// takes about 30 ms a row at any pass width, so a wider pass buys nothing
/// (17.2 requests/s on real speech at 32 in flight with a 100 or 250 ms
/// wait, as without one).
pub(super) const WHISPER_ENCODER_MAX_WAIT_ENV: &str = "IZWI_WHISPER_ENCODER_MAX_WAIT_MS";
const WHISPER_ENCODER_DEFAULT_MAX_WAIT: Duration = Duration::ZERO;
/// The longest a Cohere Transcribe 2 row waits in front of the encoder on
/// CUDA. Its encoder pass costs about 20 ms whatever it carries, and
/// passes that start as rows arrive carry under two. L40S, real speech of
/// 3 to 35 s, 64 admitted, against no wait: 32 in flight 446 against 390
/// audio-s/s, and clips cut to 2 to 8 s 61.5 against 44 requests/s; Poisson
/// arrivals at 24 requests/s, p50 0.98 s against 2.48 s (26 served at 28
/// offered against 22); at 4 requests/s and for one request alone,
/// unchanged. Owing the decode four times the pass (400 ms) measured the
/// same within noise; owing it once, less (410 audio-s/s, p50 1.44 s).
pub(super) const COHERE_TRANSCRIBE2_ENCODER_MAX_WAIT_ENV: &str =
    "IZWI_COHERE_TRANSCRIBE2_ENCODER_MAX_WAIT_MS";
const COHERE_TRANSCRIBE2_ENCODER_DEFAULT_MAX_WAIT: Duration = Duration::from_millis(250);

fn asr_encoder_late_binding(backend: BackendKind) -> bool {
    static SETTING: crate::env::ReadOnce<Option<bool>> =
        crate::env::ReadOnce::new(|| crate::env::flag(ASR_ENCODER_LATE_BINDING_ENV));
    SETTING.get().unwrap_or(backend == BackendKind::Cuda)
}

fn asr_encoder_pace_percent() -> u32 {
    static PERCENT: crate::env::ReadOnce<u32> = crate::env::ReadOnce::new(|| {
        crate::env::value(ASR_ENCODER_PACE_PERCENT_ENV)
            .and_then(|raw| raw.parse::<u32>().ok())
            .unwrap_or(ASR_ENCODER_DEFAULT_PACE_PERCENT)
    });
    PERCENT.get()
}

fn encoder_max_wait(name: &'static str, default: Duration) -> Duration {
    crate::env::value(name)
        .and_then(|raw| raw.parse::<u64>().ok())
        .map_or(default, Duration::from_millis)
}

fn whisper_encoder_max_wait() -> Duration {
    static WAIT: crate::env::ReadOnce<Duration> = crate::env::ReadOnce::new(|| {
        encoder_max_wait(WHISPER_ENCODER_MAX_WAIT_ENV, WHISPER_ENCODER_DEFAULT_MAX_WAIT)
    });
    WAIT.get()
}

fn cohere_transcribe2_encoder_max_wait() -> Duration {
    static WAIT: crate::env::ReadOnce<Duration> = crate::env::ReadOnce::new(|| {
        encoder_max_wait(
            COHERE_TRANSCRIBE2_ENCODER_MAX_WAIT_ENV,
            COHERE_TRANSCRIBE2_ENCODER_DEFAULT_MAX_WAIT,
        )
    });
    WAIT.get()
}

/// How a family's encoder passes share a device with its own decode.
///
/// An encoder pass is worth more per row the more rows it carries, and a
/// pass that starts the moment a row arrives carries about one. While
/// enough encoded rows are still decoding to keep the device busy
/// (`hold_rows`), a pass waits until the decode has had `owed_percent` of
/// the last pass's time, so the rows that arrive meanwhile share it. A
/// full pass, a row that has waited `max_wait`, and a decode with few rows
/// never wait, so one request alone is encoded at once.
///
/// A live row (a latency-sensitive class) is held only for live rows: a long
/// file's chunks keep the decode busy by themselves, and a short request
/// beside them is alone as far as it is concerned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct EncoderPacing {
    /// Zero never holds a row back.
    pub(super) max_wait: Duration,
    pub(super) hold_rows: usize,
    pub(super) owed_percent: u32,
}

impl EncoderPacing {
    pub(super) const OFF: Self = Self {
        max_wait: Duration::ZERO,
        hold_rows: 0,
        owed_percent: 0,
    };

    /// Whether `queued` waiting rows run now. `outstanding` rows are
    /// encoded and unfinished, `full_width` rows fill a pass, and the
    /// binding's last pass ran for `last_pass.1` and ended `last_pass.0`
    /// ago.
    fn ready(
        self,
        queued: usize,
        full_width: usize,
        oldest_wait: Duration,
        outstanding: usize,
        last_pass: Option<(Duration, Duration)>,
    ) -> bool {
        self.max_wait.is_zero()
            || queued >= full_width
            || outstanding < self.hold_rows
            || oldest_wait >= self.max_wait
            || last_pass.is_none_or(|(since, ran)| {
                since.as_nanos().saturating_mul(100)
                    >= ran.as_nanos().saturating_mul(u128::from(self.owed_percent))
            })
    }
}

/// One loaded encoder stage's pacing state.
struct PacedEncoderBinding<A> {
    /// Encoded rows whose artifacts are still alive (decoding, or waiting
    /// to), each with whether it is live.
    outstanding: Vec<(bool, std::sync::Weak<A>)>,
    /// Whether the pass, of any of the binding's queues, that holds or
    /// awaits the device is for live rows; `None` without one.
    pass_running: Option<bool>,
    /// When the last pass ended and how long it ran.
    last_pass: Option<(Instant, Duration)>,
}

impl<A> Default for PacedEncoderBinding<A> {
    fn default() -> Self {
        Self {
            outstanding: Vec::new(),
            pass_running: None,
            last_pass: None,
        }
    }
}

/// Paces the encoder passes of each loaded model of one family
/// ([`EncoderPacing`]). A binding's queues (its length buckets) share one
/// pacing state, so the decode is owed its time after a pass of any of
/// them.
pub(super) struct EncoderPassPacer<B, A> {
    bindings: std::sync::Mutex<HashMap<B, PacedEncoderBinding<A>>>,
}

impl<B: Eq + std::hash::Hash + Clone, A> EncoderPassPacer<B, A> {
    pub(super) fn new() -> Self {
        Self {
            bindings: std::sync::Mutex::new(HashMap::new()),
        }
    }

    fn bindings(&self) -> std::sync::MutexGuard<'_, HashMap<B, PacedEncoderBinding<A>>> {
        self.bindings
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Count `artifact` as an encoded row of a request of `class` until it
    /// is dropped.
    pub(super) fn track(&self, binding: &B, class: WorkloadClass, artifact: &Arc<A>) {
        let mut bindings = self.bindings();
        let paced = bindings.entry(binding.clone()).or_default();
        paced.outstanding.retain(|(_, row)| row.strong_count() > 0);
        paced
            .outstanding
            .push((class.is_latency_sensitive(), Arc::downgrade(artifact)));
    }

    /// Whether the waiting rows of one of `binding`'s queues run now; a
    /// yes claims the binding's next pass until [`Self::finish_pass`].
    pub(super) fn claim_pass(
        &self,
        binding: &B,
        pacing: EncoderPacing,
        demand: EncoderQueueDemand,
        full_width: usize,
    ) -> bool {
        if pacing.max_wait.is_zero() {
            return true;
        }
        let mut bindings = self.bindings();
        let paced = bindings.entry(binding.clone()).or_default();
        paced.outstanding.retain(|(_, row)| row.strong_count() > 0);
        let overdue = demand.oldest_wait >= pacing.max_wait;
        // Another queue's pass is ahead: its rows are encoded first, and
        // this queue's batch is bound when its own turn comes. A pass
        // without live rows is not ahead of a live one: the device goes to
        // the heavier of two that wait for it.
        let live = demand.weight >= WorkloadClass::Streaming.service_weight();
        let behind = paced.pass_running.is_some_and(|ahead| ahead || !live);
        if behind && !overdue {
            return false;
        }
        let decoding = paced
            .outstanding
            .iter()
            .filter(|(row_live, _)| *row_live || !live)
            .count();
        let now = Instant::now();
        let ready = pacing.ready(
            demand.rows,
            full_width,
            demand.oldest_wait,
            decoding,
            paced
                .last_pass
                .map(|(ended, ran)| (now.saturating_duration_since(ended), ran)),
        );
        if ready {
            paced.pass_running = Some(live);
        }
        ready
    }

    /// Record that a claimed pass of `binding` ran for `ran` and ended now.
    pub(super) fn finish_pass(&self, binding: &B, ran: Duration) {
        let mut bindings = self.bindings();
        let Some(paced) = bindings.get_mut(binding) else {
            return;
        };
        paced.outstanding.retain(|(_, row)| row.strong_count() > 0);
        paced.pass_running = None;
        paced.last_pass = Some((Instant::now(), ran));
        // A binding with no encoded rows left paces nothing: its next pass
        // runs at once either way, and an unloaded model's entry goes here.
        if paced.outstanding.is_empty() {
            bindings.remove(binding);
        }
    }
}

pub(super) type GraniteSpeechEncoderOutcome = PreparationRowOutcome<Arc<GraniteSpeechPreparedPromptArtifact>>;

pub(super) struct GraniteSpeechEncoderPending {
    pub(super) job: JobLease,
    pub(super) contract: LoadedExecutionContract,
    pub(super) model: AsrModelLease,
    /// The model's catalog name, for the ASR metrics.
    pub(super) model_label: &'static str,
    /// The host audio features, dropped once the encode has read them.
    pub(super) features: GraniteSpeechAudioFeatures,
    pub(super) language: Option<String>,
    pub(super) prompt: Option<String>,
    pub(super) geometry: GraniteSpeechPreparedGeometry,
    pub(super) retained_host_bytes: u64,
    pub(super) artifact_host_bytes: u64,
    pub(super) cancellation: PreparationCancellation,
    pub(super) response: Option<oneshot::Sender<GraniteSpeechEncoderOutcome>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct GraniteSpeechEncoderQueueKey {
    pub(super) binding: AdapterBindingKey,
    pub(super) audio_token_bucket: usize,
    pub(super) prompt_token_bucket: usize,
    pub(super) deadline_budget_bucket: Option<u64>,
}

pub(super) struct GraniteSpeechEncoderBatcher {
    pub(super) coordinator: Arc<InferenceCoordinator>,
    pub(super) formation:
        EncoderBatchFormation<GraniteSpeechEncoderQueueKey, GraniteSpeechEncoderPending>,
}

pub(super) type GraniteSpeech5EncoderOutcome =
    PreparationRowOutcome<Arc<GraniteSpeech5PreparedPromptArtifact>>;

pub(super) struct GraniteSpeech5EncoderPending {
    pub(super) job: JobLease,
    pub(super) contract: LoadedExecutionContract,
    pub(super) model: AsrModelLease,
    /// The model's catalog name, for the ASR metrics.
    pub(super) model_label: &'static str,
    /// The host audio features, dropped once the encode has read them.
    pub(super) features: GraniteSpeech5AudioFeatures,
    pub(super) request: GraniteSpeech5RequestOptions,
    pub(super) geometry: GraniteSpeech5PreparedGeometry,
    pub(super) retained_host_bytes: u64,
    pub(super) artifact_host_bytes: u64,
    pub(super) cancellation: PreparationCancellation,
    pub(super) response: Option<oneshot::Sender<GraniteSpeech5EncoderOutcome>>,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct GraniteSpeech5EncoderQueueKey {
    pub(super) binding: AdapterBindingKey,
    pub(super) audio_token_bucket: usize,
    pub(super) prompt_token_bucket: usize,
    pub(super) deadline_budget_bucket: Option<u64>,
}

pub(super) struct GraniteSpeech5EncoderBatcher {
    pub(super) coordinator: Arc<InferenceCoordinator>,
    pub(super) formation:
        EncoderBatchFormation<GraniteSpeech5EncoderQueueKey, GraniteSpeech5EncoderPending>,
}

pub(super) type RumbleEncoderOutcome = PreparationRowOutcome<Arc<RumblePreparedPromptArtifact>>;

pub(super) struct RumbleEncoderPending {
    pub(super) job: JobLease,
    pub(super) contract: LoadedExecutionContract,
    pub(super) model: AsrModelLease,
    /// The model's catalog name, for the ASR metrics.
    pub(super) model_label: &'static str,
    /// The host audio features, dropped once the encode has read them.
    pub(super) features: RumbleAudioFeatures,
    pub(super) request: RumbleRequestOptions,
    pub(super) geometry: RumblePreparedGeometry,
    pub(super) retained_host_bytes: u64,
    pub(super) artifact_host_bytes: u64,
    pub(super) cancellation: PreparationCancellation,
    pub(super) response: Option<oneshot::Sender<RumbleEncoderOutcome>>,
}

/// Rumble's preparation stage takes rows of any length in one ragged
/// batch, so its queue is keyed by the stage alone: rows that arrive while
/// an encode runs form the next batch, up to the stage's width.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct RumbleEncoderQueueKey {
    pub(super) binding: AdapterBindingKey,
}

pub(super) struct RumbleEncoderBatcher {
    pub(super) coordinator: Arc<InferenceCoordinator>,
    pub(super) formation: EncoderBatchFormation<RumbleEncoderQueueKey, RumbleEncoderPending>,
    /// Each key's encoded rows that have not finished: an artifact lives
    /// while its request prefills, decodes or waits for decode rows.
    outstanding: std::sync::Mutex<
        HashMap<RumbleEncoderQueueKey, Vec<std::sync::Weak<RumblePreparedPromptArtifact>>>,
    >,
}

/// Overrides how long a queued Rumble row waits for a wider encoder pass on
/// CUDA (default [`RUMBLE_ENCODER_DEFAULT_MAX_WAIT`]).
pub(super) const RUMBLE_ENCODER_MAX_WAIT_ENV: &str = "IZWI_RUMBLE_ENCODER_MAX_WAIT_MS";
const RUMBLE_ENCODER_DEFAULT_MAX_WAIT: Duration = Duration::from_millis(40);

fn rumble_encoder_max_wait() -> Duration {
    static WAIT: crate::env::ReadOnce<Duration> = crate::env::ReadOnce::new(|| {
        crate::env::value(RUMBLE_ENCODER_MAX_WAIT_ENV)
            .and_then(|raw| raw.parse::<u64>().ok())
            .map_or(RUMBLE_ENCODER_DEFAULT_MAX_WAIT, Duration::from_millis)
    });
    WAIT.get()
}

/// The rows Rumble's next encoder pass takes from `queued` waiting rows, or
/// `None` to wait for more.
///
/// Encoded rows that have not finished (`outstanding`) hold or await decode
/// rows; the pipeline absorbs `decode_width` of them decoding plus one pass
/// of `max_width` waiting, so that is the pass's budget. While the decode
/// has free rows the pass runs at once (no added latency under light load).
/// Once it is full, rows queue in front of the encoder until the budget
/// takes at least half a pass (or every queued row), so the device runs a
/// few wide passes instead of many narrow ones; no row waits past
/// `max_wait`.
fn rumble_encoder_pass_width(
    queued: usize,
    max_width: usize,
    decode_width: usize,
    outstanding: usize,
    oldest_wait: Duration,
    max_wait: Duration,
) -> Option<usize> {
    let max_width = max_width.max(1);
    let budget = (decode_width + max_width).saturating_sub(outstanding);
    let rows = queued.min(budget).min(max_width);
    let ready = outstanding < decode_width
        || (rows > 0 && budget >= queued.min(max_width / 2))
        || oldest_wait >= max_wait;
    ready.then_some(rows.max(1))
}

pub(super) fn granite_speech_deadline_budget_bucket(deadline: Option<Instant>, now: Instant) -> Option<u64> {
    deadline.map(|deadline| {
        u64::try_from(deadline.saturating_duration_since(now).as_millis()).unwrap_or(u64::MAX) / 100
    })
}

pub(super) struct VibeVoiceEncoderPending {
    pub(super) job: JobLease,
    pub(super) contract: LoadedExecutionContract,
    pub(super) model: AsrModelLease,
    /// The model's catalog name, for the ASR metrics.
    pub(super) model_label: &'static str,
    /// The host encoder audio, dropped once the upload has read it.
    pub(super) host_audio: VibeVoiceAsrHostAudio,
    pub(super) language: Option<String>,
    pub(super) prompt: Option<String>,
    pub(super) geometry: VibeVoiceAsrPreparedGeometry,
    pub(super) retained_request_host_bytes: u64,
    pub(super) cancellation: PreparationCancellation,
}

pub(super) struct VibeVoiceEncoderBatcher {
    pub(super) coordinator: Arc<InferenceCoordinator>,
}

impl VibeVoiceEncoderBatcher {
    pub(super) fn new(coordinator: Arc<InferenceCoordinator>) -> Self {
        Self { coordinator }
    }

    pub(super) async fn submit(&self, pending: VibeVoiceEncoderPending) -> Result<VibeVoiceEncoderOutcome> {
        let work = WorkUnit::PreSequencePreparation {
            kind: "asr.encoder.vibevoice".into(),
        };
        let cost = pending.geometry.work_cost();
        let cancellation = pending.cancellation.clone();
        // The upload consumes the host audio and the row commits only the
        // request and its artifact. Restore the audio's claim to pending
        // first: usage may only rise through an observation, and the
        // reservation still covers the audio until the upload ends.
        pending
            .job
            .prepare_materialized_release(JobResourceObservation::host(
                pending.retained_request_host_bytes,
            ))?;
        let row = self.coordinator.seal_preparation_row(
            pending.job,
            &pending.contract,
            &work,
            cost,
            pending.geometry.embedding_elements,
            pending.cancellation,
        )?;
        let model = pending.model;
        let model_label = pending.model_label;
        let host_audio = pending.host_audio;
        let language = pending.language;
        let prompt = pending.prompt;
        let retained_request_host_bytes = pending.retained_request_host_bytes;
        let mut guard = PreparationCancellationGuard {
            cancellation,
            armed: true,
        };
        let mut outcomes = self
            .coordinator
            .run_loaded_native_preparation_batch(vec![row], pending.contract, work, move |live| {
                if live != [0] {
                    return Err(Error::InferenceError(
                        "VibeVoice scalar preparation received a non-scalar live set".into(),
                    ));
                }
                let encode_started = Instant::now();
                let artifact = model.prepare_vibevoice_retained_artifact_from_host_audio(
                    host_audio,
                    language.as_deref(),
                    prompt.as_deref(),
                )?;
                crate::engine::metrics::record_asr_device_phase(
                    model_label,
                    crate::engine::metrics::AsrPhase::Encoder,
                    encode_started,
                );
                let host_bytes = retained_request_host_bytes
                    .checked_add(artifact.resident_host_bytes())
                    .ok_or_else(|| {
                        Error::Overloaded("VibeVoice ASR retained host accounting overflow".into())
                    })?;
                Ok(vec![Ok(PreparationArtifact {
                    retained: JobResourceObservation {
                        host_bytes,
                        accelerator_bytes: artifact.resident_tensor_bytes(),
                    },
                    value: artifact,
                })])
            })
            .await?;
        guard.armed = false;
        outcomes.pop().ok_or_else(|| {
            Error::InferenceError("VibeVoice scalar preparation returned no outcome".into())
        })
    }
}

/// Whether concurrent single-window Parakeet requests encode as one batch
/// (`IZWI_PARAKEET_ENCODER_BATCHING`, on by default); off, every request
/// encodes alone, as before batching.
fn parakeet_encoder_batching_enabled() -> bool {
    static ENABLED: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or("IZWI_PARAKEET_ENCODER_BATCHING", true));
    ENABLED.get()
}

impl ParakeetEncoderBatcher {
    pub(super) fn new(
        coordinator: Arc<InferenceCoordinator>,
        live_demand: Arc<crate::engine::LiveDemandBoard>,
    ) -> Self {
        Self {
            coordinator,
            formation: EncoderBatchFormation::new(),
            live_demand,
        }
    }

    /// Encodes one request's features: a single-window row waits for its
    /// length bucket's running batch and joins the next one; a longer row,
    /// or any row with batching off, runs as a batch of its own.
    pub(super) async fn submit(
        self: &Arc<Self>,
        mut pending: ParakeetEncoderPending,
    ) -> Result<ParakeetEncoderOutcome> {
        let work = WorkUnit::PreSequencePreparation {
            kind: "asr.encoder.parakeet".into(),
        };
        let binding = pending.contract.adapter_binding()?;
        let stage = binding.stage_for_work(&work)?;
        if stage.name != "asr.encoder.parakeet" {
            return Err(Error::InvalidInput(
                "Parakeet loaded contract did not select asr.encoder.parakeet".into(),
            ));
        }
        let max_width = stage.max_batch_size.max(1);
        let key = (max_width > 1
            && pending.features.single_window()
            && parakeet_encoder_batching_enabled())
        .then(|| {
            Ok::<_, Error>(ParakeetEncoderQueueKey {
                binding: binding.key_for_stage(stage.id)?,
                encoded_len_bucket: pending
                    .features
                    .encoded_len()
                    .checked_next_power_of_two()
                    .ok_or_else(|| Error::Overloaded("Parakeet length bucket overflow".into()))?,
            })
        })
        .transpose()?;
        let cancellation = pending.cancellation.clone();
        let (sender, receiver) = oneshot::channel();
        pending.response = Some(sender);
        let batcher = self.clone();
        match key {
            Some(key) => {
                if self.formation.push(key.clone(), pending) {
                    tokio::spawn(async move {
                        batcher
                            .formation
                            .run(&key, max_width, |batch| batcher.run_batch(batch))
                            .await;
                    });
                }
            }
            None => {
                tokio::spawn(async move { batcher.run_batch(vec![pending]).await });
            }
        }
        let mut guard = PreparationCancellationGuard {
            cancellation,
            armed: true,
        };
        let outcome = receiver.await.map_err(|_| {
            Error::InferenceError("Parakeet encoder batch worker stopped before reply".into())
        })?;
        guard.armed = false;
        Ok(outcome)
    }

    /// Runs one formed batch: rows cancelled or expired while they waited
    /// answer at once, and the rest are priced at the batch's padded
    /// length and encoded in one physical call.
    async fn run_batch(&self, rows: Vec<ParakeetEncoderPending>) {
        let now = Instant::now();
        let rows = rows
            .into_iter()
            .filter_map(|mut row| {
                let terminal = if row.cancellation.is_cancelled() {
                    PreparationRowOutcome::Cancelled
                } else if row
                    .job
                    .spec
                    .deadline
                    .is_some_and(|deadline| deadline <= now)
                {
                    PreparationRowOutcome::TimedOut
                } else {
                    return Some(row);
                };
                if let Some(response) = row.response.take() {
                    let _ = response.send(terminal);
                }
                None
            })
            .collect::<Vec<_>>();
        let Some(first) = rows.first() else {
            return;
        };
        let contract = first.contract.clone();
        let model = first.model.clone();
        let model_label = first.model_label;
        let width = rows.len();
        let padded_frames = rows
            .iter()
            .map(|row| row.features.window_frames())
            .max()
            .unwrap_or(0);
        let work = WorkUnit::PreSequencePreparation {
            kind: "asr.encoder.parakeet".into(),
        };
        // A long recording's windows encode as one device job, which a live
        // request of the same model would wait out. A Batch or Background
        // row therefore ends its job after a window group while the model
        // has live demand, and encodes the next group in a new job. The
        // groups and the artifact are those of the single job.
        let yields_to_live_demand = match (&rows[..], contract.adapter_binding()) {
            ([row], Ok(binding)) if !row.features.single_window() => {
                let live_demand = self.live_demand.clone();
                let lane = Some(binding.model_instance_id);
                let workload_class = row.job.spec.workload_class;
                Some(move || live_demand.batch_work_yields(lane, workload_class, Instant::now()))
            }
            _ => None,
        };
        let mut windowed_encode = ParakeetWindowedEncode::default();
        let mut first_job = true;
        // The host stage recorded the request bytes plus its log-mel
        // features, which the encode consumes; each row's commit records
        // only what its artifact keeps (request bytes and the encoder
        // output). Restore the features' claim to pending first: usage may
        // only rise through an observation, and the reservation still covers
        // the features until the batch ends.
        for row in &rows {
            if let Err(error) = row
                .job
                .prepare_materialized_release(JobResourceObservation::host(row.retained_host_bytes))
            {
                Self::fail(rows, &error);
                return;
            }
        }
        let mut sealed = Vec::with_capacity(width);
        for row in &rows {
            let seal =
                parakeet_preparation_row_cost(&row.features, padded_frames, width, row.backend)
                    .and_then(|(cost, materialized)| {
                        self.coordinator.seal_preparation_row(
                            row.job.clone(),
                            &row.contract,
                            &work,
                            cost,
                            materialized,
                            row.cancellation.clone(),
                        )
                    });
            match seal {
                Ok(seal) => sealed.push(seal),
                Err(error) => {
                    Self::fail(rows, &error);
                    return;
                }
            }
        }
        // The sealed rows now own the only job leases the physical call
        // uses; the queued originals drop here, before committed rows
        // become admission bridges.
        let mut senders = Vec::with_capacity(width);
        let mut inputs = Vec::with_capacity(width);
        for mut row in rows {
            senders.push(
                row.response
                    .take()
                    .expect("queued Parakeet row has a response channel"),
            );
            inputs.push(ParakeetEncoderInput {
                request_id: row.job.spec.request_id.clone(),
                deadline: row.job.spec.deadline,
                features: row.features,
                language: row.language,
                cancellation: row.cancellation,
                retained_host_bytes: row.retained_host_bytes,
                retained_device_ceiling: row.retained_device_ceiling,
            });
        }
        let result = self
            .coordinator
            .run_loaded_native_preparation_batch_in_parts(sealed, contract, work, move |live| {
                if std::mem::take(&mut first_job) {
                    crate::engine::metrics::record_asr_preparation_batch_rows(
                        model_label,
                        live.len(),
                    );
                }
                // Checked before the encode and between a long row's
                // windows, so a disconnected or expired request fails
                // alone and releases the device within one window.
                let checkpoints = live
                    .iter()
                    .map(|index| {
                        let input = &inputs[*index];
                        move || {
                            if input.cancellation.is_cancelled() {
                                return Err(Error::Cancelled(input.request_id.clone()));
                            }
                            if input
                                .deadline
                                .is_some_and(|deadline| Instant::now() >= deadline)
                            {
                                return Err(Error::Timeout(input.request_id.clone()));
                            }
                            Ok(())
                        }
                    })
                    .collect::<Vec<_>>();
                let rows = live
                    .iter()
                    .zip(&checkpoints)
                    .map(|(index, checkpoint)| ParakeetEncoderBatchRow {
                        features: &inputs[*index].features,
                        language: inputs[*index].language.as_deref(),
                        checkpoint,
                    })
                    .collect::<Vec<_>>();
                let encode_started = Instant::now();
                let prepared = match (&yields_to_live_demand, &rows[..]) {
                    (Some(pause), [row]) => {
                        match model.encode_parakeet_row_in_parts(row, &mut windowed_encode, pause)
                        {
                            Ok(Some(artifact)) => Ok(Some(vec![Ok(artifact)])),
                            Ok(None) => Ok(None),
                            Err(error @ (Error::Cancelled(_) | Error::Timeout(_))) => {
                                Ok(Some(vec![Err(error)]))
                            }
                            Err(error) => Err(error),
                        }
                    }
                    _ => model.prepare_parakeet_encoder_batch(&rows).map(Some),
                }?;
                crate::engine::metrics::record_asr_device_phase(
                    model_label,
                    crate::engine::metrics::AsrPhase::Encoder,
                    encode_started,
                );
                let Some(prepared) = prepared else {
                    crate::engine::metrics::record_asr_encoder_live_yield();
                    return Ok(PreparationStep::Yielded);
                };
                if prepared.len() != live.len() {
                    return Err(Error::InferenceError(
                        "Parakeet encoder batch returned the wrong row count".into(),
                    ));
                }
                let artifacts = prepared
                    .into_iter()
                    .zip(live)
                    .map(|(artifact, index)| {
                        let artifact = Arc::new(artifact?);
                        let accelerator_bytes = artifact.resident_tensor_bytes()?;
                        let ceiling = inputs[*index].retained_device_ceiling;
                        if accelerator_bytes > ceiling {
                            return Err(Error::InferenceError(format!(
                                "Parakeet encoder artifact exceeded its admitted ceiling: {accelerator_bytes} > {ceiling}"
                            )));
                        }
                        Ok(PreparationArtifact {
                            retained: JobResourceObservation {
                                host_bytes: inputs[*index].retained_host_bytes,
                                accelerator_bytes,
                            },
                            value: artifact,
                        })
                    })
                    .collect::<Vec<_>>();
                Ok(PreparationStep::Complete(artifacts))
            })
            .await;
        match result {
            Ok(outcomes) => {
                for (sender, outcome) in senders.into_iter().zip(outcomes) {
                    let _ = sender.send(outcome);
                }
            }
            Err(error) => {
                for sender in senders {
                    let _ = sender.send(PreparationRowOutcome::Failed(error.replicate()));
                }
            }
        }
    }

    fn fail(rows: Vec<ParakeetEncoderPending>, error: &Error) {
        for row in rows {
            if let Some(response) = row.response {
                let _ = response.send(PreparationRowOutcome::Failed(error.replicate()));
            }
        }
    }
}

/// A sealed Parakeet row's input to the physical call.
struct ParakeetEncoderInput {
    request_id: String,
    deadline: Option<Instant>,
    features: ParakeetHostFeatures,
    language: Option<String>,
    cancellation: PreparationCancellation,
    retained_host_bytes: u64,
    retained_device_ceiling: u64,
}

/// Prices one Parakeet row in an encoder batch of `rows` rows padded to
/// `padded_frames` encoder frames: its input samples as work, its padded
/// encoder output as materialized tensor work, and its share of the
/// batch's workspace.
fn parakeet_preparation_row_cost(
    features: &ParakeetHostFeatures,
    padded_frames: usize,
    rows: usize,
    backend: BackendKind,
) -> Result<(crate::engine::WorkCost, u64)> {
    use crate::models::architectures::parakeet::asr::{
        parakeet_encode_row_bytes, parakeet_encode_row_elements,
    };
    let bytes = parakeet_encode_row_bytes(features, padded_frames, rows, backend)?;
    let (useful, materialized) =
        parakeet_encode_row_elements(features, padded_frames, rows, backend)?;
    let samples = u64::try_from(features.input_samples())
        .map_err(|_| Error::Overloaded("Parakeet sample work exceeds u64".into()))?;
    let cost = crate::engine::WorkCost::with_workspace(
        samples,
        useful,
        retained_artifact_resources(backend, bytes.host_bytes, bytes.device_bytes()?)?,
    );
    Ok((cost, materialized))
}

/// Whether concurrent Nemotron clips encode as one batch
/// (`IZWI_NEMOTRON_ASR_ENCODER_BATCHING`, on by default); off, every request
/// encodes alone, as before batching.
fn nemotron_encoder_batching_enabled() -> bool {
    static ENABLED: crate::env::ReadOnce<bool> = crate::env::ReadOnce::new(|| {
        crate::env::flag_or("IZWI_NEMOTRON_ASR_ENCODER_BATCHING", true)
    });
    ENABLED.get()
}

impl NemotronEncoderBatcher {
    pub(super) fn new(coordinator: Arc<InferenceCoordinator>) -> Self {
        Self {
            coordinator,
            formation: EncoderBatchFormation::new(),
        }
    }

    /// The queue a row joins: its binding and power-of-two length bucket,
    /// or `None` when it encodes alone (batching off, or a width-1 stage).
    fn queue_key(
        binding: &crate::engine::ExecutionAdapterBinding,
        stage: &crate::engine::StageDescriptor,
        features: &NemotronHostFeatures,
        batching: bool,
    ) -> Result<Option<NemotronEncoderQueueKey>> {
        if stage.max_batch_size <= 1 || !batching {
            return Ok(None);
        }
        Ok(Some(NemotronEncoderQueueKey {
            binding: binding.key_for_stage(stage.id)?,
            encoded_len_bucket: features
                .encoded_len()
                .checked_next_power_of_two()
                .ok_or_else(|| Error::Overloaded("Nemotron length bucket overflow".into()))?,
        }))
    }

    /// Encodes one request's features: a row waits for its length bucket's
    /// running batch and joins the next one; with batching off, it runs as
    /// a batch of its own.
    pub(super) async fn submit(
        self: &Arc<Self>,
        mut pending: NemotronEncoderPending,
    ) -> Result<NemotronEncoderOutcome> {
        let work = WorkUnit::PreSequencePreparation {
            kind: NEMOTRON_ENCODER_STAGE.into(),
        };
        let binding = pending.contract.adapter_binding()?;
        let stage = binding.stage_for_work(&work)?;
        if stage.name != NEMOTRON_ENCODER_STAGE {
            return Err(Error::InvalidInput(format!(
                "Nemotron loaded contract did not select {NEMOTRON_ENCODER_STAGE}"
            )));
        }
        let max_width = stage.max_batch_size.max(1);
        let key = Self::queue_key(
            &binding,
            stage,
            &pending.features,
            nemotron_encoder_batching_enabled(),
        )?;
        let cancellation = pending.cancellation.clone();
        let (sender, receiver) = oneshot::channel();
        pending.response = Some(sender);
        let batcher = self.clone();
        match key {
            Some(key) => {
                if self.formation.push(key.clone(), pending) {
                    tokio::spawn(async move {
                        batcher
                            .formation
                            .run(&key, max_width, |batch| batcher.run_batch(batch))
                            .await;
                    });
                }
            }
            None => {
                tokio::spawn(async move { batcher.run_batch(vec![pending]).await });
            }
        }
        let mut guard = PreparationCancellationGuard {
            cancellation,
            armed: true,
        };
        let outcome = receiver.await.map_err(|_| {
            Error::InferenceError("Nemotron encoder batch worker stopped before reply".into())
        })?;
        guard.armed = false;
        Ok(outcome)
    }

    /// Runs one formed batch: rows cancelled or expired while they waited
    /// answer at once, and the rest are priced at the batch's padded
    /// length and encoded in one physical call.
    async fn run_batch(&self, rows: Vec<NemotronEncoderPending>) {
        let now = Instant::now();
        let rows = rows
            .into_iter()
            .filter_map(|mut row| {
                let terminal = if row.cancellation.is_cancelled() {
                    PreparationRowOutcome::Cancelled
                } else if row
                    .job
                    .spec
                    .deadline
                    .is_some_and(|deadline| deadline <= now)
                {
                    PreparationRowOutcome::TimedOut
                } else {
                    return Some(row);
                };
                if let Some(response) = row.response.take() {
                    let _ = response.send(terminal);
                }
                None
            })
            .collect::<Vec<_>>();
        let Some(first) = rows.first() else {
            return;
        };
        let contract = first.contract.clone();
        let model = first.model.clone();
        let model_label = first.model_label;
        let width = rows.len();
        let padded_frames = rows
            .iter()
            .map(|row| row.features.encoded_len())
            .max()
            .unwrap_or(0);
        let work = WorkUnit::PreSequencePreparation {
            kind: NEMOTRON_ENCODER_STAGE.into(),
        };
        // The host stage recorded the request bytes plus its log-mel
        // features, which the encode consumes; each row's commit records
        // only what its artifact keeps (request bytes and the encoder
        // output). Restore the features' claim to pending first: usage may
        // only rise through an observation, and the reservation still covers
        // the features until the batch ends.
        for row in &rows {
            if let Err(error) = row
                .job
                .prepare_materialized_release(JobResourceObservation::host(row.retained_host_bytes))
            {
                Self::fail(rows, &error);
                return;
            }
        }
        let mut sealed = Vec::with_capacity(width);
        for row in &rows {
            let seal =
                nemotron_preparation_row_cost(&row.features, padded_frames, width, row.backend)
                    .and_then(|(cost, materialized)| {
                        self.coordinator.seal_preparation_row(
                            row.job.clone(),
                            &row.contract,
                            &work,
                            cost,
                            materialized,
                            row.cancellation.clone(),
                        )
                    });
            match seal {
                Ok(seal) => sealed.push(seal),
                Err(error) => {
                    Self::fail(rows, &error);
                    return;
                }
            }
        }
        // The sealed rows now own the only job leases the physical call
        // uses; the queued originals drop here, before committed rows
        // become admission bridges.
        let mut senders = Vec::with_capacity(width);
        let mut inputs = Vec::with_capacity(width);
        for mut row in rows {
            senders.push(
                row.response
                    .take()
                    .expect("queued Nemotron row has a response channel"),
            );
            inputs.push(NemotronEncoderInput {
                request_id: row.job.spec.request_id.clone(),
                deadline: row.job.spec.deadline,
                features: row.features,
                cancellation: row.cancellation,
                retained_host_bytes: row.retained_host_bytes,
                retained_device_ceiling: row.retained_device_ceiling,
            });
        }
        let result = self
            .coordinator
            .run_loaded_native_preparation_batch(sealed, contract, work, move |live| {
                crate::engine::metrics::record_asr_preparation_batch_rows(model_label, live.len());
                // Checked before the encode, so a disconnected or expired
                // request fails alone.
                let checkpoints = live
                    .iter()
                    .map(|index| {
                        let input = &inputs[*index];
                        move || {
                            if input.cancellation.is_cancelled() {
                                return Err(Error::Cancelled(input.request_id.clone()));
                            }
                            if input
                                .deadline
                                .is_some_and(|deadline| Instant::now() >= deadline)
                            {
                                return Err(Error::Timeout(input.request_id.clone()));
                            }
                            Ok(())
                        }
                    })
                    .collect::<Vec<_>>();
                let rows = live
                    .iter()
                    .zip(&checkpoints)
                    .map(|(index, checkpoint)| NemotronEncoderBatchRow {
                        features: &inputs[*index].features,
                        checkpoint,
                    })
                    .collect::<Vec<_>>();
                let encode_started = Instant::now();
                let prepared = model.prepare_nemotron_encoder_batch(&rows)?;
                crate::engine::metrics::record_asr_device_phase(
                    model_label,
                    crate::engine::metrics::AsrPhase::Encoder,
                    encode_started,
                );
                if prepared.len() != live.len() {
                    return Err(Error::InferenceError(
                        "Nemotron encoder batch returned the wrong row count".into(),
                    ));
                }
                Ok(prepared
                    .into_iter()
                    .zip(live)
                    .map(|(artifact, index)| {
                        let artifact = Arc::new(artifact?);
                        let accelerator_bytes = artifact.resident_tensor_bytes()?;
                        let ceiling = inputs[*index].retained_device_ceiling;
                        if accelerator_bytes > ceiling {
                            return Err(Error::InferenceError(format!(
                                "Nemotron encoder artifact exceeded its admitted ceiling: {accelerator_bytes} > {ceiling}"
                            )));
                        }
                        Ok(PreparationArtifact {
                            retained: JobResourceObservation {
                                host_bytes: inputs[*index].retained_host_bytes,
                                accelerator_bytes,
                            },
                            value: artifact,
                        })
                    })
                    .collect::<Vec<_>>())
            })
            .await;
        match result {
            Ok(outcomes) => {
                for (sender, outcome) in senders.into_iter().zip(outcomes) {
                    let _ = sender.send(outcome);
                }
            }
            Err(error) => {
                for sender in senders {
                    let _ = sender.send(PreparationRowOutcome::Failed(error.replicate()));
                }
            }
        }
    }

    fn fail(rows: Vec<NemotronEncoderPending>, error: &Error) {
        for row in rows {
            if let Some(response) = row.response {
                let _ = response.send(PreparationRowOutcome::Failed(error.replicate()));
            }
        }
    }
}

/// A sealed Nemotron row's input to the physical call.
struct NemotronEncoderInput {
    request_id: String,
    deadline: Option<Instant>,
    features: NemotronHostFeatures,
    cancellation: PreparationCancellation,
    retained_host_bytes: u64,
    retained_device_ceiling: u64,
}

/// Prices one Nemotron row in an encoder batch of `rows` rows padded to
/// `padded_frames` encoder frames: its input samples as work, its padded
/// encoder output as materialized tensor work, its share of the batch's
/// device peak and its retained projection, and on the host the feature
/// copy its upload reads.
fn nemotron_preparation_row_cost(
    features: &NemotronHostFeatures,
    padded_frames: usize,
    rows: usize,
    backend: BackendKind,
) -> Result<(crate::engine::WorkCost, u64)> {
    use crate::models::architectures::nemotron::asr::{
        nemotron_encoder_batch_row_bytes, nemotron_encoder_batch_shape,
        nemotron_encoder_projection_bytes, nemotron_encoder_row_elements,
    };
    let metal = backend == BackendKind::Metal;
    let encoded_len = features.encoded_len();
    // On CUDA a batch runs at its encoder graph's padded shape.
    let (batch_rows, padded_frames) = nemotron_encoder_batch_shape(rows, padded_frames, backend);
    let device_bytes = nemotron_encoder_batch_row_bytes(padded_frames, batch_rows, rows, backend)?
        .checked_add(nemotron_encoder_projection_bytes(encoded_len, metal)?)
        .ok_or_else(|| Error::Overloaded("Nemotron preparation bytes overflowed".into()))?;
    let (useful, materialized) = nemotron_encoder_row_elements(encoded_len, padded_frames)?;
    let samples = u64::try_from(features.input_samples())
        .map_err(|_| Error::Overloaded("Nemotron sample work exceeds u64".into()))?;
    let cost = crate::engine::WorkCost::with_workspace(
        samples,
        useful,
        retained_artifact_resources(backend, features.host_bytes()?, device_bytes)?,
    );
    Ok((cost, materialized))
}

impl WhisperEncoderBatcher {
    pub(super) fn new(coordinator: Arc<InferenceCoordinator>) -> Self {
        Self {
            coordinator,
            pacer: EncoderPassPacer::new(),
            formation: EncoderBatchFormation::new(),
        }
    }

    pub(super) async fn submit(
        self: &Arc<Self>,
        mut pending: WhisperEncoderPending,
    ) -> Result<(WhisperEncoderOutcome, AdapterBindingKey)> {
        let work = WorkUnit::PreSequencePreparation {
            kind: "asr.encoder.whisper".to_string(),
        };
        let binding = pending.contract.adapter_binding()?;
        let stage = binding.stage_for_work(&work)?;
        if stage.name != "asr.encoder.whisper" {
            return Err(Error::InvalidInput(
                "Whisper loaded contract did not select asr.encoder.whisper".into(),
            ));
        }
        let key = WhisperEncoderQueueKey {
            binding: binding.key_for_stage(stage.id)?,
            // Every row is padded to the model's fixed window, so rows of
            // any audio length share one encoder shape and one queue. The
            // window's encoder positions name it.
            mel_frame_bucket: pending.geometry.cross_memory_tokens,
        };
        let max_width = stage.max_batch_size.max(1);
        let cancellation = pending.cancellation.clone();
        let (sender, receiver) = oneshot::channel();
        pending.response = Some(sender);
        // A row waits for its bucket's running batch and joins the next one,
        // so requests that arrive while the device is busy still batch.
        let backend = pending.contract.execution_profile.backend;
        let late_binding = asr_encoder_late_binding(backend);
        let pacing = if late_binding && backend == BackendKind::Cuda {
            EncoderPacing {
                max_wait: whisper_encoder_max_wait(),
                hold_rows: max_width,
                owed_percent: asr_encoder_pace_percent(),
            }
        } else {
            EncoderPacing::OFF
        };
        let contract = pending.contract.clone();
        let stage_binding = key.binding.clone();
        if self.formation.push(key.clone(), pending) {
            let batcher = self.clone();
            tokio::spawn(async move {
                if !late_binding {
                    batcher
                        .formation
                        .run(&key, max_width, |batch| batcher.run_batch(batch, None))
                        .await;
                    return;
                }
                // The device turn comes first and the batch second, so a
                // pass holds every row that arrived while it waited.
                batcher
                    .formation
                    .run_bound(
                        &key,
                        max_width,
                        |demand| {
                            batcher
                                .pacer
                                .claim_pass(&key.binding, pacing, demand, max_width)
                        },
                        |demand| {
                            batcher.coordinator.acquire_preparation_dispatch(
                                &contract,
                                &work,
                                demand.deadline,
                                demand.weight,
                            )
                        },
                        |batch, dispatch| async {
                            let started = Instant::now();
                            batcher.run_batch(batch, dispatch).await;
                            batcher.pacer.finish_pass(&key.binding, started.elapsed());
                        },
                    )
                    .await;
            });
        }
        let mut guard = PreparationCancellationGuard {
            cancellation,
            armed: true,
        };
        let outcome = receiver.await.map_err(|_| {
            Error::InferenceError("Whisper encoder batch worker stopped before reply".into())
        })?;
        guard.armed = false;
        Ok((outcome, stage_binding))
    }

    pub(super) async fn run_batch(
        &self,
        mut rows: Vec<WhisperEncoderPending>,
        dispatch: Option<PreparationDispatch>,
    ) {
        let Some(first) = rows.first() else {
            return;
        };
        let contract = first.contract.clone();
        let model = first.model.clone();
        let model_label = first.model_label;
        let geometries = rows.iter().map(|row| row.geometry).collect::<Vec<_>>();
        let batch_geometry = match model.whisper_window_preparation_batch_geometry(&geometries) {
            Ok(value) => value,
            Err(error) => {
                Self::fail(rows, error);
                return;
            }
        };
        let mut sealed = Vec::with_capacity(rows.len());
        let work = WorkUnit::PreSequencePreparation {
            kind: "asr.encoder.whisper".into(),
        };
        // The host stage recorded the request bytes plus its features, which
        // the encode consumes; each row's commit records only the request
        // bytes and its encoder output. Restore the features' claim to
        // pending first: usage may only rise through an observation, and the
        // reservation still covers the features until the batch ends.
        for row in &rows {
            if let Err(error) = row
                .job
                .prepare_materialized_release(JobResourceObservation::host(row.retained_host_bytes))
            {
                Self::fail(rows, error);
                return;
            }
        }
        for (index, row) in rows.iter().enumerate() {
            let cost = match model.whisper_window_preparation_row_cost_for_batch(
                index,
                &geometries,
                &batch_geometry,
            ) {
                Ok(value) => value,
                Err(error) => {
                    Self::fail(rows, error);
                    return;
                }
            };
            match self.coordinator.seal_preparation_row(
                row.job.clone(),
                &row.contract,
                &work,
                cost,
                batch_geometry.materialized_tensor_elements_per_row,
                row.cancellation.clone(),
            ) {
                Ok(value) => sealed.push(value),
                Err(error) => {
                    Self::fail(rows, error);
                    return;
                }
            }
        }
        let mut senders = Vec::with_capacity(rows.len());
        let mut inputs = Vec::with_capacity(rows.len());
        for mut row in rows.drain(..) {
            senders.push(
                row.response
                    .take()
                    .expect("queued Whisper row has response channel"),
            );
            inputs.push((row.features, row.retained_host_bytes));
        }
        let physical = model.clone();
        let result = self
            .coordinator
            .run_loaded_native_preparation_batch_dispatched(
                sealed,
                contract,
                work,
                dispatch,
                move |live| {
                    let selected = live
                        .iter()
                        .map(|index| &inputs[*index].0)
                        .collect::<Vec<_>>();
                    crate::engine::metrics::record_asr_preparation_batch_rows(model_label, live.len());
                    let encode_started = Instant::now();
                    let prepared = physical.prepare_whisper_window_batch_from_features(&selected)?;
                    crate::engine::metrics::record_asr_device_phase(
                        model_label,
                        crate::engine::metrics::AsrPhase::Encoder,
                        encode_started,
                    );
                    Ok(prepared
                        .into_iter()
                        .zip(live)
                        .map(|(artifact, index)| {
                            Ok(PreparationArtifact {
                                retained: JobResourceObservation {
                                    host_bytes: inputs[*index].1,
                                    accelerator_bytes: artifact.resident_tensor_bytes()?,
                                },
                                value: artifact,
                            })
                        })
                        .collect::<Vec<Result<PreparationArtifact<WhisperPreparedWindow>>>>())
                },
            )
            .await;
        match result {
            Ok(outcomes) => {
                for (sender, outcome) in senders.into_iter().zip(outcomes) {
                    let _ = sender.send(outcome);
                }
            }
            Err(error) => {
                for sender in senders {
                    let _ = sender.send(PreparationRowOutcome::Failed(Error::InferenceError(
                        error.to_string(),
                    )));
                }
            }
        }
    }

    pub(super) fn fail(rows: Vec<WhisperEncoderPending>, error: Error) {
        for row in rows {
            if let Some(sender) = row.response {
                let _ = sender.send(PreparationRowOutcome::Failed(Error::InferenceError(
                    error.to_string(),
                )));
            }
        }
    }
}

impl CohereTranscribe2EncoderBatcher {
    pub(super) fn new(coordinator: Arc<InferenceCoordinator>) -> Self {
        Self {
            coordinator,
            pacer: EncoderPassPacer::new(),
            formation: EncoderBatchFormation::new(),
        }
    }

    pub(super) async fn submit(
        self: &Arc<Self>,
        mut pending: CohereTranscribe2EncoderPending,
    ) -> Result<(CohereTranscribe2EncoderOutcome, AdapterBindingKey)> {
        let work = WorkUnit::PreSequencePreparation {
            kind: "asr.encoder.cohere_transcribe2".to_string(),
        };
        let binding = pending.contract.adapter_binding()?;
        let stage = binding.stage_for_work(&work)?;
        if stage.name != "asr.encoder.cohere_transcribe2" {
            return Err(Error::InvalidInput(
                "Cohere Transcribe 2 loaded contract did not select asr.encoder.cohere_transcribe2"
                    .into(),
            ));
        }
        let key = CohereTranscribe2EncoderQueueKey {
            binding: binding.key_for_stage(stage.id)?,
            // Rows are padded to the batch's longest, so a queue holds rows
            // of one length bucket and a short clip never pays for a
            // full window.
            mel_frame_bucket: pending.geometry.batch_bucket(),
        };
        // A pass's working memory is priced for the stage's rows of the
        // longest window; a bucket of shorter rows fits more of them.
        let max_width = pending.model.cohere_transcribe2_encoder_pass_rows_for_bucket(
            key.mel_frame_bucket,
            stage.max_batch_size.max(1),
            stage.max_workspace_bytes,
        )?;
        let cancellation = pending.cancellation.clone();
        let (sender, receiver) = oneshot::channel();
        pending.response = Some(sender);
        // A row waits for its bucket's running batch and joins the next one,
        // so requests that arrive while the device is busy still batch.
        let backend = pending.contract.execution_profile.backend;
        let late_binding = asr_encoder_late_binding(backend);
        let pacing = if late_binding && backend == BackendKind::Cuda {
            EncoderPacing {
                max_wait: cohere_transcribe2_encoder_max_wait(),
                // The decode keeps the device busy from a prefill's worth
                // of rows, however many rows of this bucket fill a pass.
                hold_rows: max_width.min(PACED_ENCODER_HOLD_ROWS),
                owed_percent: asr_encoder_pace_percent(),
            }
        } else {
            EncoderPacing::OFF
        };
        let contract = pending.contract.clone();
        let stage_binding = key.binding.clone();
        if self.formation.push(key.clone(), pending) {
            let batcher = self.clone();
            tokio::spawn(async move {
                if !late_binding {
                    batcher
                        .formation
                        .run(&key, max_width, |batch| batcher.run_batch(batch, None))
                        .await;
                    return;
                }
                // The device turn comes first and the batch second, so a
                // pass holds every row that arrived while it waited.
                batcher
                    .formation
                    .run_bound(
                        &key,
                        max_width,
                        |demand| {
                            batcher
                                .pacer
                                .claim_pass(&key.binding, pacing, demand, max_width)
                        },
                        |demand| {
                            batcher.coordinator.acquire_preparation_dispatch(
                                &contract,
                                &work,
                                demand.deadline,
                                demand.weight,
                            )
                        },
                        |batch, dispatch| async {
                            let started = Instant::now();
                            batcher.run_batch(batch, dispatch).await;
                            batcher.pacer.finish_pass(&key.binding, started.elapsed());
                        },
                    )
                    .await;
            });
        }
        let mut guard = PreparationCancellationGuard {
            cancellation,
            armed: true,
        };
        let outcome = receiver.await.map_err(|_| {
            Error::InferenceError(
                "Cohere Transcribe 2 encoder batch worker stopped before reply".into(),
            )
        })?;
        guard.armed = false;
        Ok((outcome, stage_binding))
    }

    pub(super) async fn run_batch(
        &self,
        mut rows: Vec<CohereTranscribe2EncoderPending>,
        dispatch: Option<PreparationDispatch>,
    ) {
        let Some(first) = rows.first() else {
            return;
        };
        let contract = first.contract.clone();
        let model = first.model.clone();
        let model_label = first.model_label;
        let first_geometry = first.geometry;
        let geometries = rows.iter().map(|row| row.geometry).collect::<Vec<_>>();
        let batch_geometry =
            match model.cohere_transcribe2_window_preparation_batch_geometry(&geometries) {
                Ok(value) => value,
                Err(error) => {
                    Self::fail(rows, error);
                    return;
                }
            };
        let mut sealed = Vec::with_capacity(rows.len());
        let work = WorkUnit::PreSequencePreparation {
            kind: "asr.encoder.cohere_transcribe2".into(),
        };
        // The host stage recorded the request bytes plus its features, which
        // the encode consumes; each row's commit records only the request
        // bytes and its encoder output. Restore the features' claim to
        // pending first: usage may only rise through an observation, and the
        // reservation still covers the features until the batch ends.
        for row in &rows {
            if let Err(error) = row
                .job
                .prepare_materialized_release(JobResourceObservation::host(row.retained_host_bytes))
            {
                Self::fail(rows, error);
                return;
            }
        }
        for (index, row) in rows.iter().enumerate() {
            let cost = match model.cohere_transcribe2_window_preparation_row_cost_for_batch(
                index,
                &geometries,
                &batch_geometry,
            ) {
                Ok(value) => value,
                Err(error) => {
                    Self::fail(rows, error);
                    return;
                }
            };
            match self.coordinator.seal_preparation_row(
                row.job.clone(),
                &row.contract,
                &work,
                cost,
                batch_geometry.materialized_tensor_elements_per_row,
                row.cancellation.clone(),
            ) {
                Ok(value) => sealed.push(value),
                Err(error) => {
                    Self::fail(rows, error);
                    return;
                }
            }
        }
        let mut senders = Vec::with_capacity(rows.len());
        let mut inputs = Vec::with_capacity(rows.len());
        for mut row in rows.drain(..) {
            senders.push(
                row.response
                    .take()
                    .expect("queued Cohere Transcribe 2 row has response channel"),
            );
            inputs.push((row.features, row.retained_host_bytes));
        }
        let physical = model.clone();
        // Rows of one pass come from one length queue.
        let queue_max_seconds = model
            .cohere_transcribe2_mel_frames_seconds(first_geometry.bucket_max_mel_frames());
        let result = self
            .coordinator
            .run_loaded_native_preparation_batch_dispatched(
                sealed,
                contract,
                work,
                dispatch,
                move |live| {
                    let selected = live
                        .iter()
                        .map(|index| &inputs[*index].0)
                        .collect::<Vec<_>>();
                    crate::engine::metrics::record_asr_preparation_batch_rows(model_label, live.len());
                    crate::engine::metrics::record_asr_encoder_pass_rows(
                        model_label,
                        queue_max_seconds,
                        live.len(),
                    );
                    let encode_started = Instant::now();
                    let prepared =
                        physical.prepare_cohere_transcribe2_window_batch_from_features(&selected)?;
                    crate::engine::metrics::record_asr_device_phase(
                        model_label,
                        crate::engine::metrics::AsrPhase::Encoder,
                        encode_started,
                    );
                    Ok(prepared
                        .into_iter()
                        .zip(live)
                        .map(|(artifact, index)| {
                            Ok(PreparationArtifact {
                                retained: JobResourceObservation {
                                    host_bytes: inputs[*index].1,
                                    accelerator_bytes: artifact.resident_tensor_bytes()?,
                                },
                                value: artifact,
                            })
                        })
                        .collect::<Vec<Result<PreparationArtifact<CohereTranscribe2PreparedWindow>>>>())
                },
            )
            .await;
        match result {
            Ok(outcomes) => {
                for (sender, outcome) in senders.into_iter().zip(outcomes) {
                    let _ = sender.send(outcome);
                }
            }
            Err(error) => {
                for sender in senders {
                    let _ = sender.send(PreparationRowOutcome::Failed(Error::InferenceError(
                        error.to_string(),
                    )));
                }
            }
        }
    }

    pub(super) fn fail(rows: Vec<CohereTranscribe2EncoderPending>, error: Error) {
        for row in rows {
            if let Some(sender) = row.response {
                let _ = sender.send(PreparationRowOutcome::Failed(Error::InferenceError(
                    error.to_string(),
                )));
            }
        }
    }
}

impl GraniteSpeechEncoderBatcher {
    pub(super) fn new(coordinator: Arc<InferenceCoordinator>) -> Self {
        Self {
            coordinator,
            formation: EncoderBatchFormation::new(),
        }
    }

    pub(super) async fn submit(
        self: &Arc<Self>,
        mut pending: GraniteSpeechEncoderPending,
    ) -> Result<GraniteSpeechEncoderOutcome> {
        let work = WorkUnit::PreSequencePreparation {
            kind: "asr.encoder.granite_speech".into(),
        };
        let binding = pending.contract.adapter_binding()?;
        let stage = binding.stage_for_work(&work)?;
        if stage.name != "asr.encoder.granite_speech" {
            return Err(Error::InvalidInput(
                "Granite Speech loaded contract did not select asr.encoder.granite_speech".into(),
            ));
        }
        let deadline = pending.job.spec.deadline;
        let now = Instant::now();
        let key = GraniteSpeechEncoderQueueKey {
            binding: binding.key_for_stage(stage.id)?,
            audio_token_bucket: pending
                .geometry
                .audio_tokens
                .checked_next_power_of_two()
                .ok_or_else(|| {
                    Error::Overloaded("Granite Speech audio-token bucket overflow".into())
                })?,
            prompt_token_bucket: pending
                .geometry
                .prompt_tokens
                .checked_next_power_of_two()
                .ok_or_else(|| {
                    Error::Overloaded("Granite Speech prompt-token bucket overflow".into())
                })?,
            deadline_budget_bucket: granite_speech_deadline_budget_bucket(deadline, now),
        };
        let max_width = stage.max_batch_size.max(1);
        let cancellation = pending.cancellation.clone();
        let (sender, receiver) = oneshot::channel();
        pending.response = Some(sender);
        // A row waits for its bucket's running batch and joins the next one,
        // so requests that arrive while the device is busy still batch.
        if self.formation.push(key.clone(), pending) {
            let batcher = self.clone();
            tokio::spawn(async move {
                batcher
                    .formation
                    .run(&key, max_width, |batch| batcher.run_batch(batch))
                    .await;
            });
        }

        let mut guard = PreparationCancellationGuard {
            cancellation,
            armed: true,
        };
        let outcome = receiver.await.map_err(|_| {
            Error::InferenceError("Granite Speech encoder batch worker stopped before reply".into())
        })?;
        guard.armed = false;
        Ok(outcome)
    }

    pub(super) async fn run_batch(&self, mut batch: Vec<GraniteSpeechEncoderPending>) {
        let now = Instant::now();
        let mut live = Vec::with_capacity(batch.len());
        for mut row in batch.drain(..) {
            let terminal = if row.cancellation.is_cancelled() {
                Some(PreparationRowOutcome::Cancelled)
            } else if row
                .job
                .spec
                .deadline
                .is_some_and(|deadline| deadline <= now)
            {
                Some(PreparationRowOutcome::TimedOut)
            } else {
                None
            };
            if let Some(outcome) = terminal {
                if let Some(response) = row.response.take() {
                    let _ = response.send(outcome);
                }
            } else {
                live.push(row);
            }
        }
        batch = live;
        let Some(first) = batch.first() else {
            return;
        };
        let contract = first.contract.clone();
        let model = first.model.clone();
        let model_label = first.model_label;
        let geometries = batch.iter().map(|row| row.geometry).collect::<Vec<_>>();
        let batch_geometry = match model.granite_speech_preparation_batch_geometry(&geometries) {
            Ok(geometry) => geometry,
            Err(error) => {
                Self::fail_batch(batch, error);
                return;
            }
        };
        let work = WorkUnit::PreSequencePreparation {
            kind: "asr.encoder.granite_speech".into(),
        };
        // The host stage recorded the request bytes plus its features, which
        // the encode consumes; each row's commit records only what its
        // artifact keeps. Restore the features' claim to pending first: usage
        // may only rise through an observation, and the reservation still
        // covers the features until the batch ends.
        for row in &batch {
            if let Err(error) = row
                .job
                .prepare_materialized_release(JobResourceObservation::host(row.retained_host_bytes))
            {
                Self::fail_batch(batch, error);
                return;
            }
        }
        let mut sealed = Vec::with_capacity(batch.len());
        for (index, row) in batch.iter().enumerate() {
            let cost = match model.granite_speech_preparation_row_cost_for_batch(
                index,
                &geometries,
                batch_geometry,
            ) {
                Ok(cost) => cost,
                Err(error) => {
                    Self::fail_batch(batch, error);
                    return;
                }
            };
            match self.coordinator.seal_preparation_row(
                row.job.clone(),
                &row.contract,
                &work,
                cost,
                batch_geometry.materialized_tensor_elements_per_row,
                row.cancellation.clone(),
            ) {
                Ok(seal) => sealed.push(seal),
                Err(error) => {
                    Self::fail_batch(batch, error);
                    return;
                }
            }
        }

        let mut senders = Vec::with_capacity(batch.len());
        let mut features = Vec::with_capacity(batch.len());
        let mut inputs = Vec::with_capacity(batch.len());
        for mut row in batch.drain(..) {
            senders.push(
                row.response
                    .take()
                    .expect("queued Granite Speech row has response channel"),
            );
            features.push(Some(row.features));
            inputs.push((
                row.language,
                row.prompt,
                row.geometry,
                row.retained_host_bytes,
                row.artifact_host_bytes,
            ));
        }
        let physical_model = model.clone();
        let result = self
            .coordinator
            .run_loaded_native_preparation_batch(sealed, contract, work, move |live| {
                let mut features = features;
                let selected = live
                    .iter()
                    .map(|index| {
                        Ok(GraniteSpeechFeatureRow {
                            features: features[*index].take().ok_or_else(|| {
                                Error::InferenceError(
                                    "Granite Speech batch row features were already used".into(),
                                )
                            })?,
                            language: inputs[*index].0.as_deref(),
                            prompt: inputs[*index].1.as_deref(),
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                crate::engine::metrics::record_asr_preparation_batch_rows(model_label, live.len());
                let encode_started = Instant::now();
                let prepared = physical_model
                    .prepare_granite_speech_prompt_artifact_batch_from_features(selected)?;
                crate::engine::metrics::record_asr_device_phase(
                    model_label,
                    crate::engine::metrics::AsrPhase::Encoder,
                    encode_started,
                );
                if prepared.len() != live.len() {
                    return Err(Error::InferenceError(
                        "Granite Speech preparation batch returned the wrong row count".into(),
                    ));
                }
                Ok(prepared
                    .into_iter()
                    .zip(live.iter().copied())
                    .map(|(artifact, index)| {
                        let geometry = inputs[index].2;
                        let resident_tensor_bytes = artifact.resident_tensor_bytes()?;
                        if artifact.prompt_tokens() != geometry.prompt_tokens
                            || artifact.audio_tokens() != geometry.audio_tokens
                            || artifact.resident_host_bytes() != inputs[index].4
                            || resident_tensor_bytes != geometry.retained_device_bytes
                        {
                            return Err(Error::InferenceError(
                                "Granite Speech batch artifact drifted from admitted geometry"
                                    .into(),
                            ));
                        }
                        Ok(PreparationArtifact {
                            retained: JobResourceObservation {
                                host_bytes: inputs[index].3,
                                accelerator_bytes: resident_tensor_bytes,
                            },
                            value: artifact,
                        })
                    })
                    .collect::<Vec<Result<PreparationArtifact<
                        Arc<GraniteSpeechPreparedPromptArtifact>,
                    >>>>())
            })
            .await;
        match result {
            Ok(outcomes) => {
                for (sender, outcome) in senders.into_iter().zip(outcomes) {
                    let _ = sender.send(outcome);
                }
            }
            Err(error) => {
                let message = error.to_string();
                for sender in senders {
                    let _ = sender.send(PreparationRowOutcome::Failed(Error::InferenceError(
                        message.clone(),
                    )));
                }
            }
        }
    }

    pub(super) fn fail_batch(batch: Vec<GraniteSpeechEncoderPending>, error: Error) {
        let message = error.to_string();
        for row in batch {
            if let Some(response) = row.response {
                let _ = response.send(PreparationRowOutcome::Failed(Error::InferenceError(
                    message.clone(),
                )));
            }
        }
    }
}

impl GraniteSpeech5EncoderBatcher {
    pub(super) fn new(coordinator: Arc<InferenceCoordinator>) -> Self {
        Self {
            coordinator,
            formation: EncoderBatchFormation::new(),
        }
    }

    pub(super) async fn submit(
        self: &Arc<Self>,
        mut pending: GraniteSpeech5EncoderPending,
    ) -> Result<GraniteSpeech5EncoderOutcome> {
        let work = WorkUnit::PreSequencePreparation {
            kind: "asr.encoder.granite_speech5".into(),
        };
        let binding = pending.contract.adapter_binding()?;
        let stage = binding.stage_for_work(&work)?;
        if stage.name != "asr.encoder.granite_speech5" {
            return Err(Error::InvalidInput(
                "Granite Speech 5.0 loaded contract did not select asr.encoder.granite_speech5"
                    .into(),
            ));
        }
        let deadline = pending.job.spec.deadline;
        let now = Instant::now();
        let key = GraniteSpeech5EncoderQueueKey {
            binding: binding.key_for_stage(stage.id)?,
            audio_token_bucket: pending
                .geometry
                .audio_tokens
                .checked_next_power_of_two()
                .ok_or_else(|| {
                    Error::Overloaded("Granite Speech 5.0 audio-token bucket overflow".into())
                })?,
            prompt_token_bucket: pending
                .geometry
                .prompt_tokens
                .checked_next_power_of_two()
                .ok_or_else(|| {
                    Error::Overloaded("Granite Speech 5.0 prompt-token bucket overflow".into())
                })?,
            deadline_budget_bucket: granite_speech_deadline_budget_bucket(deadline, now),
        };
        let max_width = stage.max_batch_size.max(1);
        let cancellation = pending.cancellation.clone();
        let (sender, receiver) = oneshot::channel();
        pending.response = Some(sender);
        // A row waits for its bucket's running batch and joins the next one,
        // so requests that arrive while the device is busy still batch.
        if self.formation.push(key.clone(), pending) {
            let batcher = self.clone();
            tokio::spawn(async move {
                batcher
                    .formation
                    .run(&key, max_width, |batch| batcher.run_batch(batch))
                    .await;
            });
        }

        let mut guard = PreparationCancellationGuard {
            cancellation,
            armed: true,
        };
        let outcome = receiver.await.map_err(|_| {
            Error::InferenceError("Granite Speech 5.0 encoder batch worker stopped before reply".into())
        })?;
        guard.armed = false;
        Ok(outcome)
    }

    pub(super) async fn run_batch(&self, mut batch: Vec<GraniteSpeech5EncoderPending>) {
        let now = Instant::now();
        let mut live = Vec::with_capacity(batch.len());
        for mut row in batch.drain(..) {
            let terminal = if row.cancellation.is_cancelled() {
                Some(PreparationRowOutcome::Cancelled)
            } else if row
                .job
                .spec
                .deadline
                .is_some_and(|deadline| deadline <= now)
            {
                Some(PreparationRowOutcome::TimedOut)
            } else {
                None
            };
            if let Some(outcome) = terminal {
                if let Some(response) = row.response.take() {
                    let _ = response.send(outcome);
                }
            } else {
                live.push(row);
            }
        }
        batch = live;
        let Some(first) = batch.first() else {
            return;
        };
        let contract = first.contract.clone();
        let model = first.model.clone();
        let model_label = first.model_label;
        let geometries = batch.iter().map(|row| row.geometry).collect::<Vec<_>>();
        let batch_geometry = match model.granite_speech5_preparation_batch_geometry(&geometries) {
            Ok(geometry) => geometry,
            Err(error) => {
                Self::fail_batch(batch, error);
                return;
            }
        };
        let work = WorkUnit::PreSequencePreparation {
            kind: "asr.encoder.granite_speech5".into(),
        };
        // The host stage recorded the request bytes plus its features, which
        // the encode consumes; each row's commit records only what its
        // artifact keeps. Restore the features' claim to pending first: usage
        // may only rise through an observation, and the reservation still
        // covers the features until the batch ends.
        for row in &batch {
            if let Err(error) = row
                .job
                .prepare_materialized_release(JobResourceObservation::host(row.retained_host_bytes))
            {
                Self::fail_batch(batch, error);
                return;
            }
        }
        let mut sealed = Vec::with_capacity(batch.len());
        for (index, row) in batch.iter().enumerate() {
            let cost = match model.granite_speech5_preparation_row_cost_for_batch(
                index,
                &geometries,
                batch_geometry,
            ) {
                Ok(cost) => cost,
                Err(error) => {
                    Self::fail_batch(batch, error);
                    return;
                }
            };
            match self.coordinator.seal_preparation_row(
                row.job.clone(),
                &row.contract,
                &work,
                cost,
                batch_geometry.materialized_tensor_elements_per_row,
                row.cancellation.clone(),
            ) {
                Ok(seal) => sealed.push(seal),
                Err(error) => {
                    Self::fail_batch(batch, error);
                    return;
                }
            }
        }

        let mut senders = Vec::with_capacity(batch.len());
        let mut features = Vec::with_capacity(batch.len());
        let mut inputs = Vec::with_capacity(batch.len());
        for mut row in batch.drain(..) {
            senders.push(
                row.response
                    .take()
                    .expect("queued Granite Speech row has response channel"),
            );
            features.push(Some(row.features));
            inputs.push((
                row.request,
                row.geometry,
                row.retained_host_bytes,
                row.artifact_host_bytes,
            ));
        }
        let physical_model = model.clone();
        let result = self
            .coordinator
            .run_loaded_native_preparation_batch(sealed, contract, work, move |live| {
                let mut features = features;
                let selected = live
                    .iter()
                    .map(|index| {
                        Ok(GraniteSpeech5FeatureRow {
                            features: features[*index].take().ok_or_else(|| {
                                Error::InferenceError(
                                    "Granite Speech 5.0 batch row features were already used"
                                        .into(),
                                )
                            })?,
                            request: &inputs[*index].0,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?;
                crate::engine::metrics::record_asr_preparation_batch_rows(model_label, live.len());
                let encode_started = Instant::now();
                let prepared = physical_model
                    .prepare_granite_speech5_prompt_artifact_batch_from_features(selected)?;
                crate::engine::metrics::record_asr_device_phase(
                    model_label,
                    crate::engine::metrics::AsrPhase::Encoder,
                    encode_started,
                );
                if prepared.len() != live.len() {
                    return Err(Error::InferenceError(
                        "Granite Speech 5.0 preparation batch returned the wrong row count".into(),
                    ));
                }
                Ok(prepared
                    .into_iter()
                    .zip(live.iter().copied())
                    .map(|(artifact, index)| {
                        let geometry = inputs[index].1;
                        let resident_tensor_bytes = artifact.resident_tensor_bytes()?;
                        if artifact.prompt_tokens() != geometry.prompt_tokens
                            || artifact.audio_tokens() != geometry.audio_tokens
                            || artifact.resident_host_bytes() != inputs[index].3
                            || resident_tensor_bytes != geometry.retained_device_bytes
                        {
                            return Err(Error::InferenceError(
                                "Granite Speech 5.0 batch artifact drifted from admitted geometry"
                                    .into(),
                            ));
                        }
                        Ok(PreparationArtifact {
                            retained: JobResourceObservation {
                                host_bytes: inputs[index].2,
                                accelerator_bytes: resident_tensor_bytes,
                            },
                            value: artifact,
                        })
                    })
                    .collect::<Vec<Result<PreparationArtifact<
                        Arc<GraniteSpeech5PreparedPromptArtifact>,
                    >>>>())
            })
            .await;
        match result {
            Ok(outcomes) => {
                for (sender, outcome) in senders.into_iter().zip(outcomes) {
                    let _ = sender.send(outcome);
                }
            }
            Err(error) => {
                let message = error.to_string();
                for sender in senders {
                    let _ = sender.send(PreparationRowOutcome::Failed(Error::InferenceError(
                        message.clone(),
                    )));
                }
            }
        }
    }

    pub(super) fn fail_batch(batch: Vec<GraniteSpeech5EncoderPending>, error: Error) {
        let message = error.to_string();
        for row in batch {
            if let Some(response) = row.response {
                let _ = response.send(PreparationRowOutcome::Failed(Error::InferenceError(
                    message.clone(),
                )));
            }
        }
    }
}

impl RumbleEncoderBatcher {
    pub(super) fn new(coordinator: Arc<InferenceCoordinator>) -> Self {
        Self {
            coordinator,
            formation: EncoderBatchFormation::new(),
            outstanding: std::sync::Mutex::new(HashMap::new()),
        }
    }

    fn outstanding_rows(
        &self,
    ) -> std::sync::MutexGuard<
        '_,
        HashMap<RumbleEncoderQueueKey, Vec<std::sync::Weak<RumblePreparedPromptArtifact>>>,
    > {
        self.outstanding
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The key's encoded rows whose artifacts are still alive.
    fn outstanding(&self, key: &RumbleEncoderQueueKey) -> usize {
        let mut outstanding = self.outstanding_rows();
        let Some(rows) = outstanding.get_mut(key) else {
            return 0;
        };
        rows.retain(|row| row.strong_count() > 0);
        let count = rows.len();
        if count == 0 {
            outstanding.remove(key);
        }
        count
    }

    fn track(
        &self,
        key: &RumbleEncoderQueueKey,
        artifacts: impl IntoIterator<Item = std::sync::Weak<RumblePreparedPromptArtifact>>,
    ) {
        let mut outstanding = self.outstanding_rows();
        let rows = outstanding.entry(key.clone()).or_default();
        rows.retain(|row| row.strong_count() > 0);
        rows.extend(artifacts);
    }

    pub(super) async fn submit(
        self: &Arc<Self>,
        mut pending: RumbleEncoderPending,
    ) -> Result<RumbleEncoderOutcome> {
        let work = WorkUnit::PreSequencePreparation {
            kind: "asr.encoder.rumble".into(),
        };
        let binding = pending.contract.adapter_binding()?;
        let stage = binding.stage_for_work(&work)?;
        if stage.name != "asr.encoder.rumble" {
            return Err(Error::InvalidInput(
                "Rumble loaded contract did not select asr.encoder.rumble".into(),
            ));
        }
        let key = RumbleEncoderQueueKey {
            binding: binding.key_for_stage(stage.id)?,
        };
        let max_width = stage.max_batch_size.max(1);
        // On CUDA, where the encoder pass widens to 32 rows, rows queue in
        // front of the encoder while the decode is full
        // ([`rumble_encoder_pass_width`]).
        let paced_decode_width = (pending.contract.execution_profile.backend == BackendKind::Cuda)
            .then(|| {
                pending
                    .contract
                    .stages
                    .iter()
                    .find(|stage| {
                        stage.selector == crate::engine::StageWorkSelector::SequenceDecode
                    })
                    .map(|stage| stage.max_batch_size)
            })
            .flatten();
        let cancellation = pending.cancellation.clone();
        let (sender, receiver) = oneshot::channel();
        pending.response = Some(sender);
        // A row waits for the running encode and joins the next batch.
        if self.formation.push(key.clone(), pending) {
            let batcher = self.clone();
            tokio::spawn(async move {
                let run_batch = |batch| batcher.run_batch(&key, batch);
                match paced_decode_width {
                    Some(decode_width) => {
                        let max_wait = rumble_encoder_max_wait();
                        batcher
                            .formation
                            .run_paced(
                                &key,
                                max_width,
                                |queued, oldest_wait| {
                                    rumble_encoder_pass_width(
                                        queued,
                                        max_width,
                                        decode_width,
                                        batcher.outstanding(&key),
                                        oldest_wait,
                                        max_wait,
                                    )
                                },
                                run_batch,
                            )
                            .await;
                    }
                    None => batcher.formation.run(&key, max_width, run_batch).await,
                }
            });
        }

        let mut guard = PreparationCancellationGuard {
            cancellation,
            armed: true,
        };
        let outcome = receiver.await.map_err(|_| {
            Error::InferenceError("Rumble encoder worker stopped before reply".into())
        })?;
        guard.armed = false;
        Ok(outcome)
    }

    /// Encode the batch's features in one tower pass, each row into its own
    /// prompt artifact. Rows keep their own geometry: the stage is ragged,
    /// so every row is priced at exactly what it materializes.
    pub(super) async fn run_batch(
        &self,
        key: &RumbleEncoderQueueKey,
        mut batch: Vec<RumbleEncoderPending>,
    ) {
        let now = Instant::now();
        let mut live = Vec::with_capacity(batch.len());
        for mut row in batch.drain(..) {
            let terminal = if row.cancellation.is_cancelled() {
                Some(PreparationRowOutcome::Cancelled)
            } else if row
                .job
                .spec
                .deadline
                .is_some_and(|deadline| deadline <= now)
            {
                Some(PreparationRowOutcome::TimedOut)
            } else {
                None
            };
            if let Some(outcome) = terminal {
                if let Some(response) = row.response.take() {
                    let _ = response.send(outcome);
                }
            } else {
                live.push(row);
            }
        }
        batch = live;
        let Some(first) = batch.first() else {
            return;
        };
        let contract = first.contract.clone();
        let model = first.model.clone();
        let model_label = first.model_label;
        let work = WorkUnit::PreSequencePreparation {
            kind: "asr.encoder.rumble".into(),
        };
        // The host stage recorded the request bytes plus its features, which
        // the encode consumes; each row's commit records only what its
        // artifact keeps. Restore the features' claim to pending first: usage
        // may only rise through an observation, and the reservation still
        // covers the features until the batch ends.
        let mut sealed = Vec::with_capacity(batch.len());
        for row in &batch {
            let seal = row
                .job
                .prepare_materialized_release(JobResourceObservation::host(row.retained_host_bytes))
                .and_then(|()| row.geometry.work_cost())
                .and_then(|cost| {
                    self.coordinator.seal_preparation_row(
                        row.job.clone(),
                        &row.contract,
                        &work,
                        cost,
                        cost.tensor_elements,
                        row.cancellation.clone(),
                    )
                });
            match seal {
                Ok(seal) => sealed.push(seal),
                Err(error) => {
                    drop(sealed);
                    Self::fail_batch(batch, error);
                    return;
                }
            }
        }

        // The sealed rows hold the admission leases from here: the handoff
        // refuses a second holder, so each row's own lease drops with it.
        let mut senders = Vec::with_capacity(batch.len());
        let mut features = Vec::with_capacity(batch.len());
        let mut inputs = Vec::with_capacity(batch.len());
        for mut row in batch.drain(..) {
            senders.push(
                row.response
                    .take()
                    .expect("queued Rumble row has response channel"),
            );
            features.push(row.features);
            inputs.push((
                row.request,
                row.geometry,
                row.retained_host_bytes,
                row.artifact_host_bytes,
            ));
        }
        let result = self
            .coordinator
            .run_loaded_native_preparation_batch(sealed, contract, work, move |live| {
                // The features drop when the encode returns.
                let features = features;
                if live.is_empty() {
                    return Ok(Vec::new());
                }
                let selected = live
                    .iter()
                    .map(|index| (&features[*index], &inputs[*index].0))
                    .collect::<Vec<_>>();
                crate::engine::metrics::record_asr_preparation_batch_rows(model_label, live.len());
                let encode_started = Instant::now();
                let prepared =
                    model.prepare_rumble_prompt_artifact_batch_from_features(&selected)?;
                crate::engine::metrics::record_asr_device_phase(
                    model_label,
                    crate::engine::metrics::AsrPhase::Encoder,
                    encode_started,
                );
                if prepared.len() != live.len() {
                    return Err(Error::InferenceError(
                        "Rumble preparation batch returned the wrong row count".into(),
                    ));
                }
                Ok(prepared
                    .into_iter()
                    .zip(live.iter().copied())
                    .map(|(artifact, index)| {
                        let (_, geometry, retained_host_bytes, artifact_host_bytes) =
                            &inputs[index];
                        let resident_tensor_bytes = artifact.resident_tensor_bytes()?;
                        if artifact.prompt_tokens() != geometry.prompt_tokens
                            || artifact.audio_tokens() != geometry.audio_tokens
                            || artifact.resident_host_bytes() != *artifact_host_bytes
                            || resident_tensor_bytes != geometry.retained_device_bytes
                        {
                            return Err(Error::InferenceError(
                                "Rumble artifact drifted from admitted geometry".into(),
                            ));
                        }
                        Ok(PreparationArtifact {
                            retained: JobResourceObservation {
                                host_bytes: *retained_host_bytes,
                                accelerator_bytes: resident_tensor_bytes,
                            },
                            value: artifact,
                        })
                    })
                    .collect::<Vec<Result<PreparationArtifact<Arc<RumblePreparedPromptArtifact>>>>>())
            })
            .await;
        match result {
            Ok(outcomes) => {
                // Counted before a row's submitter can see (or drop) it.
                self.track(
                    key,
                    outcomes.iter().filter_map(|outcome| match outcome {
                        PreparationRowOutcome::Committed { artifact, .. } => {
                            Some(Arc::downgrade(&artifact.value))
                        }
                        _ => None,
                    }),
                );
                for (sender, outcome) in senders.into_iter().zip(outcomes) {
                    let _ = sender.send(outcome);
                }
            }
            Err(error) => {
                let message = error.to_string();
                for sender in senders {
                    let _ = sender.send(PreparationRowOutcome::Failed(Error::InferenceError(
                        message.clone(),
                    )));
                }
            }
        }
    }

    pub(super) fn fail_batch(batch: Vec<RumbleEncoderPending>, error: Error) {
        let message = error.to_string();
        for row in batch {
            if let Some(response) = row.response {
                let _ = response.send(PreparationRowOutcome::Failed(Error::InferenceError(
                    message.clone(),
                )));
            }
        }
    }
}

impl QwenAsrEncoderBatcher {
    pub(super) fn new(coordinator: Arc<InferenceCoordinator>) -> Self {
        Self {
            coordinator,
            formation: EncoderBatchFormation::new(),
        }
    }

    pub(super) async fn submit(
        self: &Arc<Self>,
        pending: QwenAsrEncoderPending,
    ) -> Result<QwenAsrEncoderOutcome> {
        let work = WorkUnit::PreSequencePreparation {
            kind: "asr.encoder.audio".to_string(),
        };
        let binding = pending.contract.adapter_binding()?;
        let stage = binding.stage_for_work(&work)?;
        if stage.name != "asr.encoder.audio" {
            return Err(Error::InvalidInput(
                "Qwen3 ASR loaded contract did not select asr.encoder.audio".to_string(),
            ));
        }
        let key = QwenAsrEncoderQueueKey {
            binding: binding.key_for_stage(stage.id)?,
            // The loaded padded-stage contract allows at most 100% padding.
            // Power-of-two duration buckets keep every admitted row within a
            // factor of two while preserving ragged logical lengths.
            mel_frame_bucket: pending
                .geometry
                .mel_frames
                .checked_next_power_of_two()
                .ok_or_else(|| {
                    Error::Overloaded("Qwen3 ASR mel-frame bucket overflow".to_string())
                })?,
        };
        let max_width = stage.max_batch_size.max(1);
        let cancellation = pending.cancellation.clone();
        let (response, receiver) = oneshot::channel();
        let mut pending = pending;
        pending.response = Some(response);
        // A row waits for its bucket's running batch and joins the next one,
        // so requests that arrive while the device is busy still batch.
        if self.formation.push(key.clone(), pending) {
            let batcher = self.clone();
            tokio::spawn(async move {
                batcher
                    .formation
                    .run(&key, max_width, |batch| batcher.run_batch(batch))
                    .await;
            });
        }

        let mut guard = PreparationCancellationGuard {
            cancellation,
            armed: true,
        };
        let outcome = receiver.await.map_err(|_| {
            Error::InferenceError("Qwen3 ASR encoder batch worker stopped before reply".to_string())
        })?;
        guard.armed = false;
        Ok(outcome)
    }

    pub(super) async fn run_batch(&self, mut batch: Vec<QwenAsrEncoderPending>) {
        let Some(first) = batch.first() else {
            return;
        };
        let contract = first.contract.clone();
        let model = first.model.clone();
        let model_label = first.model_label;
        let geometries = batch.iter().map(|row| row.geometry).collect::<Vec<_>>();
        let batch_geometry = match model.audio_preparation_batch_geometry(&geometries) {
            Ok(geometry) => geometry,
            Err(error) => {
                Self::fail_batch(batch, error);
                return;
            }
        };
        let materialized_per_row = match batch_geometry
            .padded_mel_elements_per_row
            .checked_add(batch_geometry.padded_output_elements_per_row)
        {
            Some(value) => value,
            None => {
                Self::fail_batch(
                    batch,
                    Error::Overloaded("Qwen3 ASR padded work accounting overflow".to_string()),
                );
                return;
            }
        };
        let work = WorkUnit::PreSequencePreparation {
            kind: "asr.encoder.audio".to_string(),
        };
        // The host stage recorded the request bytes plus its features, which
        // the encode consumes; each row's commit records only the request
        // bytes and its encoder output. Restore the features' claim to
        // pending first: usage may only rise through an observation, and the
        // reservation still covers the features until the batch ends.
        for row in &batch {
            if let Err(error) = row
                .job
                .prepare_materialized_release(JobResourceObservation::host(row.retained_host_bytes))
            {
                Self::fail_batch(batch, error);
                return;
            }
        }
        let mut sealed = Vec::with_capacity(batch.len());
        for (index, row) in batch.iter().enumerate() {
            let cost = match model.audio_preparation_row_cost_for_batch(
                index,
                &geometries,
                &batch_geometry,
            ) {
                Ok(cost) => cost,
                Err(error) => {
                    Self::fail_batch(batch, error);
                    return;
                }
            };
            match self.coordinator.seal_preparation_row(
                row.job.clone(),
                &row.contract,
                &work,
                cost,
                materialized_per_row,
                row.cancellation.clone(),
            ) {
                Ok(seal) => sealed.push(seal),
                Err(error) => {
                    Self::fail_batch(batch, error);
                    return;
                }
            }
        }
        // The sealed rows now own the only JobLease clones used by the
        // physical transaction. Drop the queue-owned originals before the
        // runner converts successful jobs into unique admission bridges.
        let mut senders = Vec::with_capacity(batch.len());
        let mut inputs = Vec::with_capacity(batch.len());
        for mut row in batch.drain(..) {
            senders.push(
                row.response
                    .take()
                    .expect("queued Qwen3 ASR row has a response channel"),
            );
            inputs.push((row.features, row.retained_host_bytes));
        }
        let physical_model = model.clone();
        let result = self
            .coordinator
            .run_loaded_native_preparation_batch(sealed, contract, work, move |live| {
                let selected = live
                    .iter()
                    .map(|index| &inputs[*index].0)
                    .collect::<Vec<_>>();
                crate::engine::metrics::record_asr_preparation_batch_rows(model_label, live.len());
                let encode_started = Instant::now();
                let prepared = physical_model.prepare_qwen3_audio_tower_from_features(&selected)?;
                crate::engine::metrics::record_asr_device_phase(
                    model_label,
                    crate::engine::metrics::AsrPhase::Encoder,
                    encode_started,
                );
                Ok(prepared
                    .into_iter()
                    .zip(live.iter())
                    .map(|(artifact, index)| {
                        Ok(PreparationArtifact {
                            retained: JobResourceObservation {
                                host_bytes: inputs[*index].1,
                                accelerator_bytes: artifact.resident_tensor_bytes()?,
                            },
                            value: artifact,
                        })
                    })
                    .collect::<Vec<Result<PreparationArtifact<Qwen3AsrPreparedAudio>>>>())
            })
            .await;
        match result {
            Ok(outcomes) => {
                for (sender, outcome) in senders.into_iter().zip(outcomes) {
                    let _ = sender.send(outcome);
                }
            }
            Err(error) => {
                let message = error.to_string();
                for sender in senders {
                    let _ = sender.send(PreparationRowOutcome::Failed(Error::InferenceError(
                        message.clone(),
                    )));
                }
            }
        }
    }

    pub(super) fn fail_batch(batch: Vec<QwenAsrEncoderPending>, error: Error) {
        let message = error.to_string();
        for row in batch {
            if let Some(response) = row.response {
                let _ = response.send(PreparationRowOutcome::Failed(Error::InferenceError(
                    message.clone(),
                )));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    use tokio::sync::Notify;

    use super::{EncoderBatchFormation, EncoderBatchRow, QueuedEncoderRow, ENCODER_MAX_YIELD};
    use crate::engine::WorkloadClass;

    type Batches = Arc<Mutex<Vec<Vec<usize>>>>;

    /// Rows of the earlier tests share one class. A row from 1000 up is a
    /// real-time request and one from 2000 up a streamed one.
    impl EncoderBatchRow for usize {
        fn workload_class(&self) -> WorkloadClass {
            match *self {
                0..1000 => WorkloadClass::Batch,
                1000..2000 => WorkloadClass::Realtime,
                _ => WorkloadClass::Streaming,
            }
        }
    }

    /// Drains `key` with a runner whose first batch waits for `release`
    /// after signalling `started`; every batch is recorded in order.
    fn start_runner(
        formation: &Arc<EncoderBatchFormation<u32, usize>>,
        key: u32,
        max_width: usize,
        started: &Arc<Notify>,
        release: &Arc<Notify>,
    ) -> (Batches, tokio::task::JoinHandle<()>) {
        let batches = Batches::default();
        let (formation, recorded) = (formation.clone(), batches.clone());
        let (started, release) = (started.clone(), release.clone());
        let runner = tokio::spawn(async move {
            formation
                .run(&key, max_width, |batch| {
                    let first = {
                        let mut recorded = recorded.lock().unwrap();
                        recorded.push(batch);
                        recorded.len() == 1
                    };
                    let (started, release) = (started.clone(), release.clone());
                    async move {
                        if first {
                            started.notify_one();
                            release.notified().await;
                        }
                    }
                })
                .await;
        });
        (batches, runner)
    }

    /// Rows submitted together form one batch, and rows that arrive while
    /// it runs wait and form the next one instead of running alone.
    #[tokio::test]
    async fn rows_arriving_while_a_batch_runs_form_the_next_batch() {
        let formation = Arc::new(EncoderBatchFormation::new());
        let (started, release) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
        assert!(formation.push(7, 0));
        let (batches, runner) = start_runner(&formation, 7, 8, &started, &release);
        for row in 1..5 {
            assert!(!formation.push(7, row));
        }
        started.notified().await;
        for row in 5..8 {
            assert!(!formation.push(7, row));
        }
        release.notify_one();
        runner.await.unwrap();
        assert_eq!(
            *batches.lock().unwrap(),
            vec![vec![0, 1, 2, 3, 4], vec![5, 6, 7]]
        );
        // The drained key is retired: its next row starts a new runner.
        assert!(formation.push(7, 8));
    }

    /// A key's queue drains in batches of at most its width, oldest first,
    /// while another key runs beside it.
    #[tokio::test]
    async fn batches_hold_at_most_the_width_and_keys_run_apart() {
        let formation = Arc::new(EncoderBatchFormation::new());
        let (started, release) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
        assert!(formation.push(1, 0));
        assert!(formation.push(2, 100));
        let (batches, runner) = start_runner(&formation, 1, 4, &started, &release);
        for row in 1..10 {
            assert!(!formation.push(1, row));
        }
        release.notify_one();
        runner.await.unwrap();
        assert_eq!(
            *batches.lock().unwrap(),
            vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7], vec![8, 9]]
        );
        let (other, runner) = start_runner(&formation, 2, 4, &started, &release);
        release.notify_one();
        runner.await.unwrap();
        assert_eq!(*other.lock().unwrap(), vec![vec![100]]);
    }

    /// A real-time row queued behind a backlog of batch rows is encoded in
    /// the next batch; rows of one class keep their arrival order, and the
    /// batch holds its rows in arrival order.
    #[tokio::test]
    async fn the_next_batch_takes_the_heaviest_classes_then_the_oldest_rows() {
        let formation = Arc::new(EncoderBatchFormation::new());
        let (started, release) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
        assert!(formation.push(1, 0));
        let (batches, runner) = start_runner(&formation, 1, 4, &started, &release);
        started.notified().await;
        for row in [1, 2, 3, 4, 5, 2000, 6, 1000, 1001] {
            assert!(!formation.push(1, row));
        }
        release.notify_one();
        runner.await.unwrap();
        assert_eq!(
            *batches.lock().unwrap(),
            vec![
                vec![0],
                // Both real-time rows and the streamed one, then the oldest
                // batch row.
                vec![1, 2000, 1000, 1001],
                vec![2, 3, 4, 5],
                vec![6]
            ]
        );
    }

    /// A long file's row stands behind live rows, but not for ever.
    #[test]
    fn an_online_row_is_passed_over_only_for_so_long() {
        struct Classed(u32, WorkloadClass);
        impl EncoderBatchRow for Classed {
            fn workload_class(&self) -> WorkloadClass {
                self.1
            }
        }
        let now = Instant::now();
        let queued = |id, class, waited| QueuedEncoderRow {
            row: Classed(id, class),
            queued_at: now.checked_sub(waited).unwrap(),
        };
        let taken = |file_row_waited| {
            let mut queue = VecDeque::from([
                queued(0, WorkloadClass::Batch, ENCODER_MAX_YIELD * 2),
                queued(1, WorkloadClass::Online, file_row_waited),
                queued(2, WorkloadClass::Interactive, Duration::ZERO),
                queued(3, WorkloadClass::Interactive, Duration::ZERO),
            ]);
            EncoderBatchFormation::<u8, _>::take(&mut queue, 2)
                .into_iter()
                .map(|row| row.0)
                .collect::<Vec<_>>()
        };
        assert_eq!(taken(Duration::ZERO), vec![2, 3]);
        assert_eq!(taken(ENCODER_MAX_YIELD), vec![1, 2]);
    }

    struct Row(Arc<AtomicUsize>);

    impl EncoderBatchRow for Row {
        fn workload_class(&self) -> WorkloadClass {
            WorkloadClass::Online
        }
    }

    impl Drop for Row {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    /// A runner that panics drops the rows waiting on its key, so their
    /// submitters fail instead of hanging, and frees the key.
    #[tokio::test]
    async fn a_failed_runner_drops_its_waiting_rows_and_frees_the_key() {
        let formation = Arc::new(EncoderBatchFormation::<u32, Row>::new());
        let dropped = Arc::new(AtomicUsize::new(0));
        let (started, release) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
        assert!(formation.push(3, Row(dropped.clone())));
        let runner = {
            let (formation, started, release) =
                (formation.clone(), started.clone(), release.clone());
            tokio::spawn(async move {
                formation
                    .run(&3, 8, |batch| {
                        let (started, release) = (started.clone(), release.clone());
                        async move {
                            started.notify_one();
                            release.notified().await;
                            drop(batch);
                            panic!("encoder batch failed");
                        }
                    })
                    .await;
            })
        };
        started.notified().await;
        assert!(!formation.push(3, Row(dropped.clone())));
        assert!(!formation.push(3, Row(dropped.clone())));
        release.notify_one();
        assert!(runner.await.is_err());
        assert_eq!(dropped.load(Ordering::SeqCst), 3);
        assert!(formation.push(3, Row(dropped.clone())));
    }

    /// A paced runner takes the width its policy chooses, waits while the
    /// policy says so, and retires the key once the queue drains.
    #[tokio::test]
    async fn a_paced_runner_waits_until_its_policy_takes_the_rows() {
        let formation = Arc::new(EncoderBatchFormation::<u32, usize>::new());
        assert!(formation.push(5, 0));
        let batches = Batches::default();
        let looks = Arc::new(AtomicUsize::new(0));
        let runner = {
            let (formation, recorded, looks) = (formation.clone(), batches.clone(), looks.clone());
            tokio::spawn(async move {
                formation
                    .run_paced(
                        &5,
                        4,
                        |queued, _oldest_wait| {
                            looks.fetch_add(1, Ordering::SeqCst);
                            // Hold the first row until three wait, then take
                            // more than the width allows.
                            (queued >= 3 || !recorded.lock().unwrap().is_empty()).then_some(9)
                        },
                        |batch| {
                            recorded.lock().unwrap().push(batch);
                            async {}
                        },
                    )
                    .await;
            })
        };
        while looks.load(Ordering::SeqCst) < 2 {
            tokio::task::yield_now().await;
        }
        assert!(batches.lock().unwrap().is_empty(), "one row waits");
        for row in 1..7 {
            assert!(!formation.push(5, row));
        }
        runner.await.unwrap();
        assert_eq!(
            *batches.lock().unwrap(),
            vec![vec![0, 1, 2, 3], vec![4, 5, 6]]
        );
        assert!(formation.push(5, 7));
    }

    /// A bound runner asks for the device first and takes its batch when
    /// it has it, so rows that arrive while it waits for the device share
    /// the pass; a batch taken when the runner starts would hold one row.
    #[tokio::test]
    async fn a_bound_runner_takes_its_batch_after_the_device_turn() {
        let formation = Arc::new(EncoderBatchFormation::<u32, usize>::new());
        let (asked, device) = (Arc::new(Notify::new()), Arc::new(Notify::new()));
        assert!(formation.push(9, 0));
        let batches = Arc::new(Mutex::new(Vec::<(Vec<usize>, usize)>::new()));
        let turns = Arc::new(AtomicUsize::new(0));
        let runner = {
            let (formation, recorded) = (formation.clone(), batches.clone());
            let (asked, device, turns) = (asked.clone(), device.clone(), turns.clone());
            tokio::spawn(async move {
                formation
                    .run_bound(
                        &9,
                        4,
                        |_demand| true,
                        |demand| {
                            let (asked, device) = (asked.clone(), device.clone());
                            let turn = turns.fetch_add(1, Ordering::SeqCst);
                            async move {
                                if turn == 0 {
                                    asked.notify_one();
                                    device.notified().await;
                                }
                                // The rows that asked for the turn.
                                demand.rows
                            }
                        },
                        |batch, asked_rows| {
                            recorded.lock().unwrap().push((batch, asked_rows));
                            async {}
                        },
                    )
                    .await;
            })
        };
        asked.notified().await;
        for row in 1..6 {
            assert!(!formation.push(9, row));
        }
        device.notify_one();
        runner.await.unwrap();
        // One row asked for the first turn; four shared its pass, and the
        // two left asked for the next.
        assert_eq!(
            *batches.lock().unwrap(),
            vec![(vec![0, 1, 2, 3], 1), (vec![4, 5], 2)]
        );
        assert!(formation.push(9, 6));
    }

    /// A bound runner whose policy holds its rows back does not ask for the
    /// device until the policy lets them go.
    #[tokio::test]
    async fn a_bound_runner_waits_while_its_policy_holds_the_rows() {
        let formation = Arc::new(EncoderBatchFormation::<u32, usize>::new());
        assert!(formation.push(4, 1000));
        let batches = Batches::default();
        let (looks, turns) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let runner = {
            let (formation, recorded) = (formation.clone(), batches.clone());
            let (looks, turns) = (looks.clone(), turns.clone());
            tokio::spawn(async move {
                formation
                    .run_bound(
                        &4,
                        8,
                        |demand| {
                            looks.fetch_add(1, Ordering::SeqCst);
                            // The heaviest waiting class is real time.
                            assert_eq!(demand.weight, WorkloadClass::Realtime.service_weight());
                            assert_eq!(demand.deadline, None);
                            demand.rows >= 3
                        },
                        |_demand| {
                            turns.fetch_add(1, Ordering::SeqCst);
                            async {}
                        },
                        |batch, ()| {
                            recorded.lock().unwrap().push(batch);
                            async {}
                        },
                    )
                    .await;
            })
        };
        while looks.load(Ordering::SeqCst) < 2 {
            tokio::task::yield_now().await;
        }
        assert_eq!(turns.load(Ordering::SeqCst), 0, "held rows ask for no turn");
        assert!(!formation.push(4, 1));
        assert!(!formation.push(4, 2));
        runner.await.unwrap();
        assert_eq!(*batches.lock().unwrap(), vec![vec![1000, 1, 2]]);
        assert_eq!(turns.load(Ordering::SeqCst), 1);
    }

    /// A paced pass runs at once unless enough encoded rows are still
    /// decoding to keep the device busy; then it waits for a full pass, for
    /// the decode's share of the device after the last pass, or for its
    /// oldest row's limit.
    #[test]
    fn encoder_pacing_holds_a_pass_only_while_the_decode_is_busy() {
        use super::EncoderPacing;
        use std::time::Duration;
        let ms = Duration::from_millis;
        let pacing = EncoderPacing {
            max_wait: ms(100),
            hold_rows: 8,
            owed_percent: 100,
        };
        let just_ran = Some((ms(5), ms(40)));
        // One request alone, or a decode with few rows: at once.
        assert!(pacing.ready(1, 8, ms(0), 0, None));
        assert!(pacing.ready(1, 8, ms(0), 7, just_ran));
        // A busy decode right after a 40 ms pass: the row waits.
        assert!(!pacing.ready(1, 8, ms(0), 8, just_ran));
        assert!(!pacing.ready(7, 8, ms(20), 30, Some((ms(39), ms(40)))));
        // The decode has had the pass's time, or half of it at 50%.
        assert!(pacing.ready(1, 8, ms(0), 30, Some((ms(40), ms(40)))));
        let half = EncoderPacing {
            owed_percent: 50,
            ..pacing
        };
        assert!(half.ready(1, 8, ms(0), 30, Some((ms(20), ms(40)))));
        assert!(!half.ready(1, 8, ms(0), 30, Some((ms(19), ms(40)))));
        // A full pass and an overdue row never wait; nor does a first pass.
        assert!(pacing.ready(8, 8, ms(0), 30, just_ran));
        assert!(pacing.ready(1, 8, ms(100), 30, just_ran));
        assert!(pacing.ready(1, 8, ms(0), 30, None));
        // A zero limit never holds a row back.
        assert!(EncoderPacing::OFF.ready(1, 8, ms(0), 30, just_ran));
    }

    /// A binding's queues share its pacing: while one queue's pass holds
    /// the device another's rows wait for their own turn, encoded rows
    /// count as decoding until their artifacts drop, and a binding with
    /// none left is forgotten.
    #[test]
    fn an_encoder_pacer_owes_the_decode_its_share_after_each_pass() {
        use super::{EncoderPacing, EncoderPassPacer, EncoderQueueDemand};
        use std::time::Duration;
        let ms = Duration::from_millis;
        let pacing = EncoderPacing {
            max_wait: ms(10_000),
            hold_rows: 2,
            owed_percent: 100,
        };
        let demand = |rows, waited| EncoderQueueDemand {
            rows,
            oldest_wait: ms(waited),
            weight: 1,
            deadline: None,
        };
        let pacer = EncoderPassPacer::<u32, usize>::new();
        // Nothing decodes: the first pass is claimed at once, and a second
        // queue waits behind it unless its rows are overdue.
        assert!(pacer.claim_pass(&1, pacing, demand(1, 0), 4));
        assert!(!pacer.claim_pass(&1, pacing, demand(4, 0), 4));
        assert!(pacer.claim_pass(&1, pacing, demand(1, 10_000), 4));
        // Another binding paces apart.
        assert!(pacer.claim_pass(&2, pacing, demand(1, 0), 4));
        let rows = [Arc::new(0usize), Arc::new(1), Arc::new(2)];
        for row in &rows {
            pacer.track(&1, WorkloadClass::Background, row);
        }
        // The pass ran for an hour: with three rows decoding the next one
        // waits unless it is full.
        pacer.finish_pass(&1, Duration::from_secs(3600));
        assert!(!pacer.claim_pass(&1, pacing, demand(1, 0), 4));
        assert!(pacer.claim_pass(&1, pacing, demand(4, 0), 4));
        pacer.finish_pass(&1, Duration::from_secs(3600));
        // Two rows finish: one decoding row is below the hold.
        let mut rows = rows.into_iter();
        let kept = rows.next().unwrap();
        drop(rows);
        assert!(pacer.claim_pass(&1, pacing, demand(1, 0), 4));
        pacer.finish_pass(&1, Duration::from_secs(3600));
        assert!(pacer.bindings().contains_key(&1));
        drop(kept);
        pacer.finish_pass(&1, Duration::ZERO);
        assert!(!pacer.bindings().contains_key(&1));
        // Pacing that is off claims nothing and holds nothing.
        assert!(pacer.claim_pass(&3, EncoderPacing::OFF, demand(1, 0), 4));
        assert!(!pacer.bindings().contains_key(&3));
    }

    /// A long file's chunks hold back each other's next pass, not a short
    /// request's: neither their decode nor their claimed pass is ahead of
    /// it. Short requests still pace each other.
    #[test]
    fn a_short_request_is_not_paced_behind_a_long_file() {
        use super::{EncoderPacing, EncoderPassPacer, EncoderQueueDemand};
        use std::time::Duration;
        let pacing = EncoderPacing {
            max_wait: Duration::from_secs(10),
            hold_rows: 2,
            owed_percent: 100,
        };
        let one = |class: WorkloadClass| EncoderQueueDemand {
            rows: 1,
            oldest_wait: Duration::ZERO,
            weight: class.service_weight(),
            deadline: None,
        };
        let (short, chunk) = (WorkloadClass::Interactive, WorkloadClass::Online);
        let pacer = EncoderPassPacer::<u32, usize>::new();
        let chunks = [Arc::new(0usize), Arc::new(1)];
        for row in &chunks {
            pacer.track(&1, chunk, row);
        }
        pacer.finish_pass(&1, Duration::from_secs(3600));
        assert!(!pacer.claim_pass(&1, pacing, one(chunk), 4));
        assert!(pacer.claim_pass(&1, pacing, one(short), 4));
        // The short request's pass is ahead of the file's and of another's.
        assert!(!pacer.claim_pass(&1, pacing, one(chunk), 4));
        assert!(!pacer.claim_pass(&1, pacing, one(short), 4));
        // The file's claimed pass is not ahead of a short request.
        pacer.finish_pass(&1, Duration::ZERO);
        assert!(pacer.claim_pass(&1, pacing, one(chunk), 4));
        assert!(pacer.claim_pass(&1, pacing, one(short), 4));
        // Live rows decoding hold back the next live pass, as before,
        // whichever of the live classes they are.
        let shorts = [Arc::new(2usize), Arc::new(3)];
        for row in &shorts {
            pacer.track(&1, WorkloadClass::Streaming, row);
        }
        pacer.finish_pass(&1, Duration::from_secs(3600));
        assert!(!pacer.claim_pass(&1, pacing, one(short), 4));
    }

    /// Rumble's encoder pass runs at once while the decode has free rows;
    /// once it is full, rows wait until the budget takes half a pass (or
    /// every queued row), or the oldest row has waited its limit.
    #[test]
    fn rumble_encoder_passes_wait_for_width_only_while_the_decode_is_full() {
        use super::rumble_encoder_pass_width as width;
        use std::time::Duration;
        let (fresh, waited, limit) = (
            Duration::ZERO,
            Duration::from_millis(40),
            Duration::from_millis(40),
        );
        // Light load: free decode rows, the pass runs now at full width.
        assert_eq!(width(1, 32, 64, 0, fresh, limit), Some(1));
        assert_eq!(width(40, 32, 64, 63, fresh, limit), Some(32));
        // Decode full (64 outstanding): the budget is 32 rows of one pass.
        assert_eq!(width(5, 32, 64, 64, fresh, limit), Some(5));
        assert_eq!(width(40, 32, 64, 64, fresh, limit), Some(32));
        // 84 outstanding leave 12 rows of budget: below half a pass of 40
        // queued rows, so they wait for rows to finish.
        assert_eq!(width(40, 32, 64, 84, fresh, limit), None);
        // ...but every queued row fits, so 10 rows go.
        assert_eq!(width(10, 32, 64, 84, fresh, limit), Some(10));
        // The oldest row waited its limit: the pass takes what fits, at
        // least one row.
        assert_eq!(width(40, 32, 64, 84, waited, limit), Some(12));
        assert_eq!(width(40, 32, 64, 200, waited, limit), Some(1));
        assert_eq!(width(40, 32, 64, 200, fresh, limit), None);
        // A zero limit never holds a row back.
        assert_eq!(width(40, 32, 64, 200, fresh, Duration::ZERO), Some(1));
    }

    /// Concurrent Nemotron clips of one power-of-two length bucket share a
    /// queue and form one batch of up to the stage's width; a longer clip
    /// queues apart, and with batching off (or a width-1 stage) every clip
    /// encodes alone.
    #[tokio::test]
    async fn concurrent_nemotron_clips_of_one_bucket_form_one_batch() {
        use crate::catalog::ModelVariant;
        use crate::engine::{ExecutionGroupId, ModelInstanceId, WorkUnit};
        use crate::models::architectures::nemotron::asr::{
            NemotronHostFeatures, NEMOTRON_ENCODER_STAGE,
        };
        use crate::runtime::{CapabilityKind, LoadedModelBundleDraft, RuntimeAdapterRegistry};

        let draft = LoadedModelBundleDraft::build(
            &RuntimeAdapterRegistry::built_in_with_execution_limits(4, 4).unwrap(),
            ExecutionGroupId::new(3),
            ModelInstanceId::new(9),
            ModelVariant::Nemotron35AsrStreaming06B,
            crate::backends::BackendKind::Cpu,
        )
        .unwrap();
        let contract = draft
            .execution_contracts(CapabilityKind::Asr)
            .unwrap()
            .into_iter()
            .find(|contract| contract.stages.len() == 3)
            .expect("the retained-row graph");
        let binding = contract.adapter_binding().unwrap();
        let stage = binding
            .stage_for_work(&WorkUnit::PreSequencePreparation {
                kind: NEMOTRON_ENCODER_STAGE.into(),
            })
            .unwrap();
        assert_eq!(stage.max_batch_size, 4);
        // 10, 8 and 6 s clips (126, 101 and 76 encoder frames) bucket to
        // 128; a 20 s clip (251 frames) to 256.
        let features =
            [1_000usize, 800, 600, 2_000, 900].map(NemotronHostFeatures::silent_for_test);
        let keys = features
            .iter()
            .map(|features| {
                super::NemotronEncoderBatcher::queue_key(&binding, stage, features, true)
                    .unwrap()
                    .expect("batched key")
            })
            .collect::<Vec<_>>();
        assert_eq!(
            keys.iter()
                .map(|key| key.encoded_len_bucket)
                .collect::<Vec<_>>(),
            [128, 128, 128, 256, 128]
        );
        assert!(
            super::NemotronEncoderBatcher::queue_key(&binding, stage, &features[0], false)
                .unwrap()
                .is_none()
        );
        let mut solo_stage = stage.clone();
        solo_stage.max_batch_size = 1;
        assert!(super::NemotronEncoderBatcher::queue_key(
            &binding,
            &solo_stage,
            &features[0],
            true
        )
        .unwrap()
        .is_none());

        let formation = Arc::new(EncoderBatchFormation::new());
        let mut runners = Vec::new();
        for (row, key) in keys.iter().enumerate() {
            if formation.push(key.clone(), row) {
                runners.push(key.clone());
            }
        }
        assert_eq!(runners.len(), 2, "one runner per key");
        let batches = Batches::default();
        for key in runners {
            let recorded = batches.clone();
            formation
                .run(&key, stage.max_batch_size, |batch| {
                    recorded.lock().unwrap().push(batch);
                    async {}
                })
                .await;
        }
        assert_eq!(*batches.lock().unwrap(), vec![vec![0, 1, 2, 4], vec![3]]);
    }
}

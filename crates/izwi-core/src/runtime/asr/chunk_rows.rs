//! A long file transcribed as concurrent chunk rows.
//!
//! A long file used to run its chunks one after another inside one request
//! (some families inside one dispatch that holds the device), so a file never
//! used the decode batch width and other users waited behind it: on an H100,
//! four concurrent 10-minute files gained 13% over one (Qwen3-ASR 32 → 35
//! audio s/s). Here the runtime decodes and plans the file once, as the
//! request route would, and submits each chunk's samples as an ordinary
//! single-pass request (a chunk row), as many at once as [`ChunkRowGate`]
//! lets it: most of the decode width while nobody else is waiting, the
//! engine row width otherwise. Rows
//! batch with each other and with other users' requests and may finish in
//! any order; their texts commit in plan order through the sequential chunk
//! route's merge, so the transcript, word timings and per-chunk diagnostics
//! are built alike. Text streams a committed chunk at a time, and dropping
//! the parent cancels every row in flight. Rows are internal: the parent
//! counts once in the request metrics.

use std::collections::{BTreeMap, VecDeque};
use std::future::{ready, Future, Ready};
use std::time::Instant;

use futures::future::{join, AbortHandle, Abortable, FutureExt, Join};
use futures::stream::{FuturesUnordered, StreamExt};
use izwi_asr_toolkit::SpeechScores;
use serde_json::json;

use super::speaker_attribution::samples_to_seconds_f64;
use super::*;
use crate::engine::metrics::{record_asr_file_stage, AsrFileStage};
use crate::engine::{
    timestamp_words_json, AsrChunkTranscription, AsrRouteCapabilities, AudioOutput, ChunkedAsrRun,
    ChunkedAsrTranscription, ExecutorOutput, LatencyBreakdown, NativeExecutor, OutputProcessor,
    PlannedAsrChunks, WorkloadClass,
};
use crate::runtime::asr_no_speech::AsrNoSpeechGate;
use crate::runtime::audio_io::MAX_PUBLISHED_SAMPLES_ON_CUDA;

/// Kill switch for chunk rows (on by default), read once per process; off,
/// a long file's chunks run one after another in one request.
pub(crate) const LONG_FORM_FANOUT_ENV: &str = "IZWI_ASR_LONG_FORM_FANOUT";

fn long_form_fanout_enabled() -> bool {
    static ENABLED: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or(LONG_FORM_FANOUT_ENV, true));
    ENABLED.get()
}

/// Kill switch for early rows (on by default), read once per process; off, a
/// long file's first chunk waits for the whole file to be decoded.
const LONG_FORM_EARLY_ROWS_ENV: &str = "IZWI_ASR_LONG_FORM_EARLY_ROWS";

fn long_form_early_rows_enabled() -> bool {
    static ENABLED: crate::env::ReadOnce<bool> =
        crate::env::ReadOnce::new(|| crate::env::flag_or(LONG_FORM_EARLY_ROWS_ENV, true));
    ENABLED.get()
}

/// The rows one file keeps in flight while the runtime holds no live request:
/// by default three quarters of the model's decode width, up to
/// [`MAX_DEFAULT_FILE_ROWS`]. `0` keeps every file at the engine row width, in
/// the class of its request, as before.
pub(crate) const LONG_FORM_ROWS_ENV: &str = "IZWI_ASR_LONG_FORM_ROWS";

/// The default share stops here: on an L40S a file at 32 rows finished 0.3 s
/// before one at 24, of 15.
const MAX_DEFAULT_FILE_ROWS: usize = 24;

fn long_form_rows_setting() -> Option<usize> {
    static ROWS: crate::env::ReadOnce<Option<usize>> = crate::env::ReadOnce::new(|| {
        crate::env::value(LONG_FORM_ROWS_ENV).and_then(|raw| raw.parse().ok())
    });
    ROWS.get()
}

/// The share a file may take while nobody else is waiting. The default leaves
/// a quarter of the model's `decode_width` rows free (the scheduler's
/// real-time reserve), so a short request that arrives meanwhile decodes at
/// once. It is never below the `narrow` share.
fn wide_row_share(
    setting: Option<usize>,
    decode_width: usize,
    narrow: RowShare,
    max_queued_requests: usize,
) -> RowShare {
    let file = setting
        .unwrap_or((decode_width - decode_width / 4).min(MAX_DEFAULT_FILE_ROWS))
        .min(decode_width)
        .max(narrow.file);
    RowShare {
        file,
        total: chunk_row_permit_count(file, max_queued_requests).max(narrow.total),
    }
}

/// The class a file's rows run in: behind the short requests of callers who
/// wait for them, since the file has many rows and they have one. Batch work
/// keeps its class.
fn chunk_row_class(class: WorkloadClass) -> WorkloadClass {
    if class.is_latency_sensitive() {
        WorkloadClass::Online
    } else {
        class
    }
}

/// Chunk rows in flight across every file at once: two batches of `row_width`
/// rows (one decoding while the next encodes or queues), and never more than
/// half the coordinator's queue, so files fanned out side by side cannot fill
/// it and refuse other requests. Each file keeps at most one batch of its own
/// in flight; past the shared limit its rows wait for a free place.
pub(crate) fn chunk_row_permit_count(row_width: usize, max_queued_requests: usize) -> usize {
    row_width
        .max(1)
        .saturating_mul(2)
        .min(max_queued_requests / 2)
        .max(1)
}

/// Families whose single-pass request is their ordinary short-clip route,
/// so a chunk row runs exactly as a short clip does and transcribes its
/// audio with the model call the sequential chunk route makes:
/// - Qwen3-ASR, Whisper and Cohere Transcribe 2: a batched encoder, then a
///   retained decode row;
/// - Nemotron ASR: a batched encoder and batched RNNT rows;
/// - Voxtral: a chunk within the realtime session ceiling encoded once, then
///   a retained row whose frames decode batched across rows;
/// - SOV-Transcribe-1: a retained row of one 30 s window, its encoder and
///   prefill packed with the other rows';
/// - Rumble: a batched encoder, then a retained decode row where its retained
///   route is on (CUDA by default); elsewhere one atomic invocation, the call
///   its sequential chunk route makes per chunk.
///
/// Not the others: Parakeet, VibeVoice and Nemotron 3.5 Transcribe cover a
/// long file in one pass; Granite 4.1 can replay earlier text into a chunk
/// and Granite 5.0 re-decodes chunks, both until their continuous decode;
/// the LFM audio models run long files on their own executors.
fn chunk_rows_family(family: ModelFamily) -> bool {
    matches!(
        family,
        ModelFamily::Qwen3Asr
            | ModelFamily::WhisperAsr
            | ModelFamily::CohereTranscribe2Asr
            | ModelFamily::NemotronAsr
            | ModelFamily::Voxtral
            | ModelFamily::SovTranscribeAsr
            | ModelFamily::RumbleAsr
    )
}

/// Whether a long `variant` transcription for `task` runs as chunk rows with
/// the switch `enabled`. A speaker-attributed or translated transcript keeps
/// its own route.
fn chunk_rows_apply(variant: ModelVariant, task: &AsrTaskOptions, enabled: bool) -> bool {
    enabled
        && chunk_rows_family(variant.family())
        && !task.speaker_attribution
        && task.translate_to.is_none()
}

/// The parent request as the request route would build it, without its
/// audio: route planning reads its decode budget and timestamp option, and
/// the request metrics its identity and scheduling class.
#[allow(clippy::too_many_arguments)]
fn chunk_rows_parent_request(
    variant: ModelVariant,
    task: &AsrTaskOptions,
    max_tokens: Option<usize>,
    correlation_id: Option<&str>,
    runtime_context: RuntimeRequestContext,
    streaming: bool,
    native_word_timestamps: bool,
) -> EngineCoreRequest {
    let mut request = EngineCoreRequest::asr_bytes(Vec::new());
    request.model_variant = Some(variant);
    request.correlation_id = correlation_id.map(str::to_string);
    request.asr_task = task.clone();
    request.asr_native_word_timestamps = native_word_timestamps;
    apply_asr_max_tokens(&mut request, variant, max_tokens);
    request.streaming = streaming;
    request.workload_class = if streaming && runtime_context.workload_class == WorkloadClass::Online
    {
        WorkloadClass::Streaming
    } else {
        runtime_context.workload_class
    };
    request.tenant_key = runtime_context.tenant_key;
    request.priority = runtime_context.priority;
    request.admission_ms = runtime_context.admission_ms;
    request.deadline = runtime_context.deadline;
    request
}

/// What one row's engine work adds to its parent's request metrics.
#[derive(Debug, Clone, Copy, Default)]
struct ChunkRowWork {
    prompt_tokens: usize,
    generated_tokens: usize,
    prefill_ms: f64,
    decode_ms: f64,
    /// When the engine first scheduled the row, in milliseconds since the
    /// parent started.
    scheduled_ms: Option<f64>,
}

/// One transcribed chunk row.
struct ChunkRow {
    text: String,
    diagnostics: Option<serde_json::Value>,
    /// The row's time from submission to its output.
    transcribe_ms: f64,
    work: ChunkRowWork,
}

impl ChunkRow {
    /// A row's output, submitted `submitted_ms` and finished `finished_ms`
    /// after its parent started.
    fn from_output(output: EngineOutput, submitted_ms: f64, finished_ms: f64) -> Self {
        let latency = output.latency_breakdown.as_ref();
        Self {
            text: output.text.unwrap_or_default(),
            diagnostics: output.asr_diagnostics,
            transcribe_ms: finished_ms - submitted_ms,
            work: ChunkRowWork {
                prompt_tokens: output.token_stats.prompt_tokens,
                generated_tokens: output.token_stats.generated_tokens,
                prefill_ms: latency.map_or(0.0, |latency| latency.prefill_ms),
                decode_ms: latency.map_or(0.0, |latency| latency.decode_ms),
                scheduled_ms: latency.map(|latency| {
                    submitted_ms + latency.pre_engine_ms.unwrap_or(0.0) + latency.queue_wait_ms
                }),
            },
        }
    }
}

/// The language a finished row reports in its diagnostics.
fn detected_language(diagnostics: Option<&serde_json::Value>) -> Option<String> {
    let language = diagnostics?.get("language")?.as_str()?.trim();
    (!language.is_empty()).then(|| language.to_string())
}

/// The first chunk's answer to the rows waiting for the file's language.
/// Dropped without an answer (the chunk failed or was cancelled), it tells
/// them there is none, so each detects its own.
struct FirstChunkLanguage<'a> {
    tx: Option<&'a tokio::sync::watch::Sender<Option<Option<String>>>>,
}

impl FirstChunkLanguage<'_> {
    fn send(mut self, language: Option<String>) {
        if let Some(tx) = self.tx.take() {
            tx.send_replace(Some(language));
        }
    }
}

impl Drop for FirstChunkLanguage<'_> {
    fn drop(&mut self) {
        if let Some(tx) = self.tx.take() {
            tx.send_replace(Some(None));
        }
    }
}

/// A chunk plan run as rows: its transcript, each row's engine work, and
/// when the first chunk committed (milliseconds since `started`).
struct ChunkRowsRun {
    transcription: ChunkedAsrTranscription,
    work: Vec<ChunkRowWork>,
    first_commit_ms: Option<f64>,
}

fn elapsed_ms(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1000.0
}

/// A chunk cut from a file that is still being decoded.
struct EarlyChunk {
    chunk: AudioChunk,
    samples: Arc<[f32]>,
}

/// A long file, planned.
struct PlannedFile {
    samples: Arc<[f32]>,
    plan: PlannedAsrChunks,
    audio_decode_ms: f64,
    /// From the end of the decode to the plan.
    plan_ms: f64,
}

/// The audio a long file is planned from.
enum PlanAudio {
    Ready(OwnedAsrAudioInput),
    Decoding(DecodingAudio),
}

/// Chunks at the end of an early plan that the rest of the file may still
/// move: the one that ends with the audio so far, and the one before it,
/// which could take in a short remainder.
const UNSETTLED_CHUNKS: usize = 2;

/// Plan a long file on a blocking thread, or `None` when it runs as one
/// request (its audio fits one pass, holds no speech with `gate`, or does not
/// decode, which is the request route's to report). While the file is still
/// being decoded, `early` gets the chunks its beginning already settles.
fn plan_long_file(
    audio: PlanAudio,
    capabilities: &AsrRouteCapabilities,
    streaming: bool,
    gate: bool,
    early: &tokio::sync::mpsc::UnboundedSender<Vec<EarlyChunk>>,
) -> Option<PlannedFile> {
    let sample_rate = CANONICAL_SPEECH_SAMPLE_RATE;
    let mut scores = SpeechScores::default();
    let mut so_far = Vec::new();
    let (samples, audio_decode_ms) = match audio {
        PlanAudio::Ready(audio) => {
            let decode_started = Instant::now();
            (audio.into_samples().ok()?, elapsed_ms(decode_started))
        }
        PlanAudio::Decoding(audio) => {
            let ahead = long_form_early_rows_enabled() && capabilities.plans_ahead(streaming);
            let mut sent = 0;
            while ahead && !early.is_closed() && audio.wait_for_more(&mut so_far) {
                let plan = crate::engine::asr_route_plan_scored(
                    &mut scores,
                    &so_far,
                    sample_rate,
                    capabilities,
                    streaming,
                );
                let settled = plan.chunks.len().saturating_sub(UNSETTLED_CHUNKS);
                if settled > sent {
                    let chunks = plan.chunks[sent..settled]
                        .iter()
                        .map(|chunk| EarlyChunk {
                            chunk: *chunk,
                            samples: so_far[chunk.start_sample..chunk.end_sample].into(),
                        })
                        .collect();
                    let _ = early.send(chunks);
                    sent = settled;
                }
            }
            if early.is_closed() {
                return None;
            }
            let (samples, decode_time) = audio.wait_for_whole().ok()?;
            AsrAudioInput::Samples(&samples)
                .validate_retained_size()
                .ok()?;
            (samples, decode_time.as_secs_f64() * 1000.0)
        }
    };
    let plan_started = Instant::now();
    // The scores hold only for audio that begins with what they scored.
    if !same_samples(&so_far, samples.get(..so_far.len()).unwrap_or_default()) {
        scores = SpeechScores::default();
    }
    drop(so_far);
    let plan = crate::engine::asr_route_plan_scored(
        &mut scores,
        &samples,
        sample_rate,
        capabilities,
        streaming,
    );
    if plan.chunks.len() < 2 || (gate && AsrNoSpeechGate::evaluate(&samples, sample_rate).is_some())
    {
        return None;
    }
    Some(PlannedFile {
        samples,
        plan,
        audio_decode_ms,
        plan_ms: elapsed_ms(plan_started),
    })
}

fn same_samples(left: &[f32], right: &[f32]) -> bool {
    left.len() == right.len()
        && left
            .iter()
            .zip(right)
            .all(|(left, right)| left.to_bits() == right.to_bits())
}

/// A file's rows, by chunk index: at most `limit` run at once, and finished
/// ones wait here for their turn to commit.
struct FileChunkRows<Fut: Future> {
    limit: usize,
    /// Rows started before the whole file was planned, in plan order.
    early: Vec<EarlyChunk>,
    /// Their successors, waiting for a place.
    queued: VecDeque<EarlyChunk>,
    running: FuturesUnordered<Abortable<Join<Ready<usize>, Fut>>>,
    cancel: Vec<AbortHandle>,
    finished: BTreeMap<usize, Result<ChunkRow>>,
}

impl<Fut: Future<Output = Result<ChunkRow>>> FileChunkRows<Fut> {
    fn new(limit: usize) -> Self {
        Self {
            limit: limit.max(1),
            early: Vec::new(),
            queued: VecDeque::new(),
            running: FuturesUnordered::new(),
            cancel: Vec::new(),
            finished: BTreeMap::new(),
        }
    }

    fn has_room(&self) -> bool {
        self.running.len() < self.limit
    }

    fn start(&mut self, index: usize, row: Fut) {
        let (row, cancel) = futures::future::abortable(join(ready(index), row));
        self.running.push(row);
        self.cancel.push(cancel);
    }

    /// Start chunks of a file whose decode has not ended.
    fn start_early<S>(&mut self, chunks: Vec<EarlyChunk>, submit: &mut S)
    where
        S: FnMut(usize, Arc<[f32]>) -> Fut,
    {
        self.queued.extend(chunks);
        while self.has_room() {
            let Some(chunk) = self.queued.pop_front() else {
                break;
            };
            self.start(
                self.early.len(),
                submit(self.early.len(), chunk.samples.clone()),
            );
            self.early.push(chunk);
        }
    }

    /// Keep the early rows that `plan`, the whole file's, begins with, and
    /// cancel the rest. Returns how many it kept; with none, no early row is
    /// left, not even to be cancelled.
    fn settle(&mut self, plan: &PlannedAsrChunks, samples: &[f32]) -> usize {
        let kept = self
            .early
            .iter()
            .zip(&plan.chunks)
            .take_while(|(early, chunk)| {
                early.chunk.start_sample == chunk.start_sample
                    && early.chunk.end_sample == chunk.end_sample
                    && samples
                        .get(chunk.start_sample..chunk.end_sample)
                        .is_some_and(|samples| same_samples(&early.samples, samples))
            })
            .count();
        for row in self.cancel.drain(kept..) {
            row.abort();
        }
        if kept == 0 {
            self.running = FuturesUnordered::new();
        }
        // A cancelled row gives up its place now, not when the next row ends.
        while let Some(Some(ended)) = self.running.next().now_or_never() {
            if let Ok((index, row)) = ended {
                self.finished.insert(index, row);
            }
        }
        self.finished.retain(|index, _| *index < kept);
        self.early.clear();
        self.queued.clear();
        kept
    }

    /// Wait for the next row to finish; its index, or `None` with none left.
    async fn advance(&mut self) -> Option<usize> {
        loop {
            // A cancelled row only leaves.
            if let Ok((index, row)) = self.running.next().await? {
                self.finished.insert(index, row);
                return Some(index);
            }
        }
    }
}

/// Run `plan`'s chunks as rows of `rows`, whose first `kept` ones have
/// started: `submit` starts chunk `index`'s row on its samples, and a finished
/// row frees its place even while an earlier one runs. Their texts commit in
/// plan order however they finish; deltas (when `stream_holdback` is set) and
/// chunk progress follow the commits. A failed row fails the run at once, and
/// dropping the run's future drops, and so cancels, every row in flight.
#[allow(clippy::too_many_arguments)]
async fn run_chunk_rows<S, Fut, F, P>(
    plan: &PlannedAsrChunks,
    samples: &[f32],
    mut rows: FileChunkRows<Fut>,
    kept: usize,
    stream_holdback: Option<usize>,
    started: Instant,
    mut submit: S,
    on_delta: &mut F,
    on_progress: &mut P,
) -> Result<ChunkRowsRun>
where
    S: FnMut(usize, Arc<[f32]>) -> Fut,
    Fut: Future<Output = Result<ChunkRow>>,
    F: FnMut(String),
    P: FnMut(AsrProgress),
{
    let chunks = plan.chunks.as_slice();
    let (input_samples, sample_rate) = (plan.input_samples, plan.sample_rate);
    let mut run = ChunkedAsrRun::new(&plan.config);
    on_progress(NativeExecutor::asr_processing_progress(chunks, sample_rate));
    let mut next = kept;
    if let Some(failed) = rows
        .finished
        .iter()
        .find_map(|(index, row)| row.is_err().then_some(*index))
    {
        if let Some(Err(error)) = rows.finished.remove(&failed) {
            return Err(error);
        }
    }
    let mut work = Vec::with_capacity(chunks.len());
    let mut first_commit_ms = None;
    let mut index = 0;
    while index < chunks.len() {
        while rows.has_room() && next < chunks.len() {
            // A chunk outside the audio is skipped, as the sequential run
            // skips it.
            if ChunkedAsrRun::chunk_in_bounds(&chunks[next], input_samples) {
                let chunk = samples[chunks[next].start_sample..chunks[next].end_sample].into();
                rows.start(next, submit(next, chunk));
            }
            next += 1;
        }
        let chunk = &chunks[index];
        let row = if index < next && !ChunkedAsrRun::chunk_in_bounds(chunk, input_samples) {
            None
        } else if let Some(row) = rows.finished.remove(&index) {
            Some(row?)
        } else {
            let Some(finished) = rows.advance().await else {
                if next < chunks.len() {
                    // Only cancelled rows were left; their places are free.
                    continue;
                }
                return Err(Error::InferenceError(format!(
                    "ASR chunk row {index} ended without a result"
                )));
            };
            if rows.finished.get(&finished).is_some_and(Result::is_err) {
                if let Some(Err(error)) = rows.finished.remove(&finished) {
                    return Err(error);
                }
            }
            continue;
        };
        let (transcription, transcribe_ms) = match row {
            Some(row) => {
                for phase in [
                    AsrProgressPhase::ChunkStarted,
                    AsrProgressPhase::ChunkFinished,
                ] {
                    on_progress(NativeExecutor::asr_chunk_progress(
                        phase,
                        index,
                        chunk,
                        chunks,
                        sample_rate,
                    ));
                }
                work.push(row.work);
                let transcription = AsrChunkTranscription {
                    text: row.text,
                    diagnostics: row.diagnostics,
                };
                (transcription, row.transcribe_ms)
            }
            None => (
                AsrChunkTranscription {
                    text: String::new(),
                    diagnostics: None,
                },
                0.0,
            ),
        };
        if let Some(delta) = run.commit_chunk(
            chunks,
            input_samples,
            sample_rate,
            transcription,
            transcribe_ms,
            stream_holdback,
        ) {
            on_delta(delta);
        }
        first_commit_ms.get_or_insert_with(|| elapsed_ms(started));
        index += 1;
    }
    if stream_holdback.is_some() {
        let tail = run.final_delta();
        if !tail.is_empty() {
            on_delta(tail);
        }
    }
    on_progress(NativeExecutor::asr_complete_progress(chunks, sample_rate));
    Ok(ChunkRowsRun {
        transcription: run.into_transcription(),
        work,
        first_commit_ms,
    })
}

/// The parent's terminal output for its request metrics: the whole file's
/// transcript and duration, its rows' tokens and engine time, queued until
/// its first row was scheduled and first answering when its first chunk
/// committed.
fn chunk_rows_parent_output(
    request_id: &str,
    transcription: &AsrTranscription,
    work: &[ChunkRowWork],
    first_commit_ms: Option<f64>,
    audio_decode_ms: f64,
    total_ms: f64,
) -> EngineOutput {
    let mut output = OutputProcessor::new(CANONICAL_SPEECH_SAMPLE_RATE).process(
        ExecutorOutput {
            audio: Some(AudioOutput {
                samples: Vec::new(),
                sample_rate: CANONICAL_SPEECH_SAMPLE_RATE,
                duration_secs: transcription.duration_secs,
                streamed_samples: None,
            }),
            text: Some(transcription.text.clone()),
            ..ExecutorOutput::terminal(request_id.to_string())
        },
        0,
        std::time::Duration::from_secs_f64(total_ms.max(0.0) / 1000.0),
    );
    let prefill_ms = work.iter().map(|row| row.prefill_ms).sum::<f64>();
    let decode_ms = work.iter().map(|row| row.decode_ms).sum::<f64>();
    output.token_stats.prompt_tokens = work.iter().map(|row| row.prompt_tokens).sum();
    output.token_stats.generated_tokens = work.iter().map(|row| row.generated_tokens).sum();
    output.token_stats.prefill_time_ms = prefill_ms as f32;
    output.token_stats.decode_time_ms = decode_ms as f32;
    output.num_tokens = output.token_stats.generated_tokens;
    output.input_audio_duration_secs = Some(transcription.duration_secs);
    output.latency_breakdown = Some(LatencyBreakdown {
        pre_engine_ms: Some(0.0),
        queue_wait_ms: work
            .iter()
            .filter_map(|row| row.scheduled_ms)
            .reduce(f64::min)
            .unwrap_or(0.0),
        media_decode_ms: Some(audio_decode_ms),
        normalization_ms: None,
        prefill_ms,
        decode_ms,
        decode_wall_ms: None,
        decode_tokens: None,
        post_first_token_ms: None,
        sampling_ms: None,
        codec_ms: None,
        postprocess_ms: None,
        ttft_ms: first_commit_ms,
        total_ms,
        prefill_steps: 0,
        decode_steps: 0,
    });
    output
}

impl RuntimeService {
    /// Route capabilities of `variant` for `request`, as its route preparation
    /// plans with them, or `None` when the model is not resident.
    async fn chunk_row_capabilities(
        &self,
        variant: ModelVariant,
        request: &EngineCoreRequest,
    ) -> Option<AsrRouteCapabilities> {
        let family = variant.family();
        if family == ModelFamily::Voxtral {
            return self
                .model_registry
                .try_get_voxtral_lease(variant)
                .map(|model| model.asr_route_capabilities());
        }
        let model = self.model_registry.get_asr_lease(variant).await?;
        let effective_context = self.model_registry.effective_context(variant);
        // Qwen3-ASR, Whisper and Cohere Transcribe 2 preparation refuse a
        // model without one.
        if effective_context.is_none()
            && matches!(
                family,
                ModelFamily::Qwen3Asr | ModelFamily::WhisperAsr | ModelFamily::CohereTranscribe2Asr
            )
        {
            return None;
        }
        AsrRouteCapabilities::for_native_model(&model, variant, request, effective_context).ok()
    }

    /// A long transcription run as chunk rows (see the module docs), or
    /// `None` when it runs as one request: its family or task keeps its own
    /// route, the switch is off, its model is not resident, its audio fits one
    /// pass or holds no speech. Every case that returns `None` leaves the
    /// request, its errors and its metrics to the request route.
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn transcribe_in_chunk_rows<F, P>(
        &self,
        variant: ModelVariant,
        audio: AsrAudioSource<'_>,
        language: Option<&str>,
        prompt: Option<&str>,
        task: &AsrTaskOptions,
        max_tokens: Option<usize>,
        correlation_id: Option<&str>,
        runtime_context: RuntimeRequestContext,
        streaming: bool,
        native_word_timestamps: bool,
        on_delta: &mut F,
        on_progress: &mut P,
    ) -> Result<Option<AsrTranscription>>
    where
        F: FnMut(String) + Send,
        P: FnMut(AsrProgress) + Send,
    {
        if !chunk_rows_apply(variant, task, long_form_fanout_enabled()) {
            return Ok(None);
        }
        let started = Instant::now();
        // Rows plan against the resident model; the lease keeps it resident
        // for them. A model still loading takes the request route.
        let Some(residency) = self.model_lifecycle.try_acquire_ready_lease(variant) else {
            return Ok(None);
        };
        let parent = chunk_rows_parent_request(
            variant,
            task,
            max_tokens,
            correlation_id,
            runtime_context,
            streaming,
            native_word_timestamps,
        );
        let Some(capabilities) = self.chunk_row_capabilities(variant, &parent).await else {
            return Ok(None);
        };
        // Audio known to fit one pass needs no planning to say so.
        let Some(single_pass_secs) = capabilities.single_pass_limit_secs() else {
            return Ok(None);
        };
        if let AsrAudioSource::Ready(audio) = audio {
            if audio
                .known_duration_secs()
                .is_some_and(|secs| secs <= single_pass_secs)
            {
                return Ok(None);
            }
        }
        validate_asr_language(variant, language)?;
        validate_asr_task(variant, language, prompt, task)?;
        let source = match audio {
            AsrAudioSource::Ready(audio) => {
                audio.validate_retained_size()?;
                PlanAudio::Ready(audio.into_owned())
            }
            AsrAudioSource::Decoding(audio) => {
                if self.backend_router.context().backend_kind == BackendKind::Cuda {
                    audio.publish_up_to(MAX_PUBLISHED_SAMPLES_ON_CUDA);
                }
                PlanAudio::Decoding(audio.clone())
            }
        };
        let gate = variant.family().hallucinates_on_non_speech();
        let (early_tx, mut early_rx) = tokio::sync::mpsc::unbounded_channel();
        let planning = tokio::task::spawn_blocking(move || {
            plan_long_file(source, &capabilities, streaming, gate, &early_tx)
        });
        let setting = long_form_rows_setting();
        let narrow = self.asr_chunk_rows.narrow();
        let decode_width = self
            .model_registry
            .asr_decode_width(variant)
            .unwrap_or(narrow.file);
        let wide = wide_row_share(
            setting,
            decode_width,
            narrow,
            self.config.max_queued_requests,
        );
        let file_rows = self.asr_chunk_rows.open_file(wide);
        let rows_in_flight = file_rows.max_in_flight();
        let row_context = RuntimeRequestContext {
            workload_class: if setting == Some(0) {
                runtime_context.workload_class
            } else {
                chunk_row_class(runtime_context.workload_class)
            },
            ..runtime_context
        };
        let parent_id = parent.id.as_str();
        let model = variant.dir_name();
        // A file is transcribed in one language. With none requested, the
        // first chunk detects it and the others wait for that answer, where
        // each would otherwise detect its own and a noisy stretch could come
        // back in another language.
        let reuse_language =
            language.is_none() && variant.family().asr_long_form_reuses_detected_language();
        let (language_tx, language_rx) = tokio::sync::watch::channel(None::<Option<String>>);
        let language_tx = &language_tx;
        let mut submit = |index: usize, chunk_samples: Arc<[f32]>| {
            let task = task.clone();
            let file_rows = &file_rows;
            let mut language_rx = language_rx.clone();
            async move {
                let detected = if reuse_language && index > 0 {
                    // A closed channel means the first chunk is gone; this
                    // row then detects for itself.
                    language_rx
                        .wait_for(Option::is_some)
                        .await
                        .ok()
                        .and_then(|answer| answer.clone().flatten())
                } else {
                    None
                };
                let language = detected.as_deref().or(language);
                // Whatever happens to the first chunk, the others must not
                // wait for it for ever.
                let announce = FirstChunkLanguage {
                    tx: (reuse_language && index == 0).then_some(language_tx),
                };
                let waiting = Instant::now();
                let permit = file_rows.acquire();
                let _permit = match runtime_context.deadline {
                    Some(deadline) => tokio::time::timeout_at(deadline.into(), permit)
                        .await
                        .map_err(|_| Error::Timeout(parent_id.to_string()))?,
                    None => permit.await,
                };
                record_asr_file_stage(model, AsrFileStage::RowWait, elapsed_ms(waiting));
                let submitted_ms = elapsed_ms(started);
                let admitted = self
                    .build_asr_request(
                        variant,
                        AsrAudioInput::Samples(&chunk_samples),
                        language,
                        prompt,
                        task,
                        max_tokens,
                        correlation_id,
                        row_context,
                        false,
                        native_word_timestamps,
                    )
                    .await?;
                drop(chunk_samples);
                let output = self
                    .run_admitted_request(admitted.into_asr_chunk_row())
                    .await?;
                announce.send(detected_language(output.asr_diagnostics.as_ref()));
                Ok(ChunkRow::from_output(
                    output,
                    submitted_ms,
                    elapsed_ms(started),
                ))
            }
        };
        let mut rows = FileChunkRows::new(rows_in_flight);
        // The planner closes the channel when it has the whole plan.
        loop {
            tokio::select! {
                early = early_rx.recv() => match early {
                    Some(chunks) => rows.start_early(chunks, &mut submit),
                    None => break,
                },
                Some(_) = rows.advance() => rows.start_early(Vec::new(), &mut submit),
            }
        }
        let planned = planning.await.map_err(|error| {
            Error::InferenceError(format!("chunk row planning stopped: {error}"))
        })?;
        let Some(PlannedFile {
            samples,
            plan,
            audio_decode_ms,
            plan_ms,
        }) = planned
        else {
            return Ok(None);
        };
        let early_rows = rows.early.len();
        let kept_rows = rows.settle(&plan, &samples);
        if kept_rows == 0 {
            // A discarded first chunk does not speak for the file.
            language_tx.send_replace(None);
        }
        let sample_rate = plan.sample_rate;
        let duration_secs = samples_to_seconds_f64(samples.len(), sample_rate);
        tracing::info!(
            %variant,
            chunks = plan.chunks.len(),
            rows_in_flight,
            early_rows,
            kept_rows,
            audio_secs = duration_secs,
            "transcribing a long file as chunk rows"
        );
        let metrics = self
            .begin_composite_request_metrics(&parent, streaming)
            .await?;
        let stream_holdback = streaming
            .then(|| NativeExecutor::asr_chunk_stream_options().stable_text_holdback_chars);
        let mut streamed = String::new();
        let mut emit = |delta: String| {
            streamed.push_str(&delta);
            on_delta(delta);
        };
        let ChunkRowsRun {
            transcription: chunked,
            work,
            first_commit_ms,
        } = match run_chunk_rows(
            &plan,
            &samples,
            rows,
            kept_rows,
            stream_holdback,
            started,
            submit,
            &mut emit,
            on_progress,
        )
        .await
        {
            Ok(rows) => rows,
            Err(error) => {
                metrics.fail(&error).await;
                return Err(error);
            }
        };
        // The diagnostics of the sequential chunk route, which also records
        // how many rows ran at once.
        let mut diagnostics = plan.diagnostics_with_chunk_transcriptions(chunked.chunk_diagnostics);
        if let Some(chunking) = diagnostics
            .get_mut("chunking")
            .and_then(serde_json::Value::as_object_mut)
        {
            chunking.insert("rows_in_flight".to_string(), json!(rows_in_flight));
            // Rows started before the file was all decoded, and how many of
            // them the plan of the whole file kept.
            chunking.insert("early_rows".to_string(), json!(early_rows));
            chunking.insert("early_rows_kept".to_string(), json!(kept_rows));
        }
        if let Some(root) = diagnostics.as_object_mut() {
            if let Some(words) = chunked.timestamp_words.as_deref() {
                root.insert("timestamp_words".to_string(), timestamp_words_json(words));
            }
            root.insert(
                "timings_ms".to_string(),
                json!({ "audio_decode": audio_decode_ms }),
            );
        }
        let text = asr_transcript_text(&chunked.text);
        if streaming {
            if let Some(tail) = unstreamed_transcript_tail(&streamed, &text) {
                on_delta(tail.to_string());
            }
        }
        let transcription = AsrTranscription {
            text,
            language: asr_response_language(language, None, Some(&diagnostics)),
            duration_secs: duration_secs as f32,
            asr_diagnostics: Some(diagnostics),
        };
        for (stage, stage_ms) in [
            (AsrFileStage::Decode, audio_decode_ms),
            (AsrFileStage::Plan, plan_ms),
            (AsrFileStage::FirstChunk, first_commit_ms.unwrap_or(0.0)),
            (AsrFileStage::Total, elapsed_ms(started)),
        ] {
            record_asr_file_stage(model, stage, stage_ms);
        }
        let output = chunk_rows_parent_output(
            &parent.id,
            &transcription,
            &work,
            first_commit_ms,
            audio_decode_ms,
            elapsed_ms(started),
        );
        metrics.complete(&output).await;
        drop(residency);
        Ok(Some(transcription))
    }
}

#[cfg(test)]
#[path = "chunk_rows_tests.rs"]
mod tests;

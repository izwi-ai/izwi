# Izwi Inference Engine

> **Comprehensive reference** — architecture, component deep-dive, configuration, and extension guide.

---

For the current Voice AI Runtime boundary contract and migration invariants, see
[Voice AI Runtime Architecture](./VOICE_AI_RUNTIME_ARCHITECTURE.md).

---

## Table of Contents

1. [Overview & Design Goals](#1-overview--design-goals)
2. [High-Level Architecture](#2-high-level-architecture)
3. [Module Layout](#3-module-layout)
4. [Layer-by-Layer Breakdown](#4-layer-by-layer-breakdown)
   - 4.1 [Runtime Orchestration (`runtime/`)](#41-runtime-orchestration-runtime)
   - 4.2 [Model Catalog (`catalog/`)](#42-model-catalog-catalog)
   - 4.3 [Backend Router (`backends/`)](#43-backend-router-backends)
   - 4.4 [Model Families (`families/`)](#44-model-families-families)
   - 4.5 [Shared Model Infrastructure (`models/shared/`)](#45-shared-model-infrastructure-modelsshared)
   - 4.6 [Model Architectures (`models/architectures/`)](#46-model-architectures-modelsarchitectures)
   - 4.7 [Codec Namespace (`codecs/`)](#47-codec-namespace-codecs)
5. [Engine Core (`engine/`)](#5-engine-core-engine)
   - 5.1 [Entry Points — `Engine`](#51-entry-points--engine)
   - 5.2 [Central Orchestrator — `EngineCore`](#52-central-orchestrator--enginecore)
   - 5.3 [Request Processor](#53-request-processor)
   - 5.4 [Scheduler](#54-scheduler)
   - 5.5 [Executor — `UnifiedExecutor` / `NativeExecutor`](#55-executor--unifiedexecutor--nativeexecutor)
   - 5.6 [KV Cache Manager](#56-kv-cache-manager)
   - 5.7 [Output Processor](#57-output-processor)
   - 5.8 [Signal Frontend](#58-signal-frontend)
6. [Request Lifecycle](#6-request-lifecycle)
   - 6.1 [Prefill Phase](#61-prefill-phase)
   - 6.2 [Decode Phase](#62-decode-phase)
   - 6.3 [Chunked Prefill](#63-chunked-prefill)
7. [Attention Mechanisms](#7-attention-mechanisms)
8. [Metal / Apple Silicon Optimisations](#8-metal--apple-silicon-optimisations)
9. [Configuration Reference](#9-configuration-reference)
10. [API Surface](#10-api-surface)
    - 10.1 [OpenAI-Compatible Endpoints](#101-openai-compatible-endpoints)
    - 10.2 [Admin Endpoints](#102-admin-endpoints)
11. [Unimplemented / Planned Features](#11-unimplemented--planned-features)
12. [Extension Points](#12-extension-points)
13. [Optimisation Opportunities & Recommendations](#13-optimisation-opportunities--recommendations)

---

## 1. Overview & Design Goals

Izwi is a **multi-modal audio inference server** built in Rust. Its inference engine is inspired by [vLLM](https://github.com/vllm-project/vllm) and targets **Apple Silicon (Metal/MPS)** as the primary compute substrate, while remaining backend-agnostic through a pluggable executor model.

| Goal | Mechanism |
|---|---|
| High throughput | Continuous batching, chunked prefill |
| Low latency | Paged KV-cache, streaming output |
| Memory efficiency | Block-level KV-cache with reference counting |
| Hardware flexibility | `BackendRouter` selects CPU / Metal / CUDA at runtime |
| OpenAI compatibility | Drop-in replacement for `/v1/audio/*`, `/v1/chat/*` |
| Extensibility | Trait-based model executor, pluggable scheduler policies |

---

## 2. High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        izwi-server                              │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │                    Axum HTTP Layer                       │   │
│  │   /v1/audio/*   /v1/chat/*   /v1/admin/*   /v1/models   │   │
│  └──────────────────────┬───────────────────────────────────┘   │
└─────────────────────────│───────────────────────────────────────┘
                          │ Arc<RuntimeService>
┌─────────────────────────▼───────────────────────────────────────┐
│                       izwi-core                                 │
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐    │
│  │               Runtime Layer (runtime/)                  │    │
│  │   RuntimeService → broker/adapters/pipelines → EngineCore│   │
│  └──────────────────────┬──────────────────────────────────┘    │
│                         │                                       │
│  ┌──────────────────────▼──────────────────────────────────┐    │
│  │              Engine Core (engine/)                      │    │
│  │                                                         │    │
│  │  RequestProcessor → Scheduler → UnifiedExecutor         │    │
│  │                              ↘ ManagedKvCacheManager    │    │
│  │                    OutputProcessor ←────────────────────│    │
│  └──────────────────────┬──────────────────────────────────┘    │
│                         │                                       │
│  ┌──────────────────────▼──────────────────────────────────┐    │
│  │            Backend Router (backends/)                   │    │
│  │   CandleNative │ CandleMetal │ CandleCuda               │    │
│  └──────────────────────┬──────────────────────────────────┘    │
│                         │                                       │
│  ┌──────────────────────▼──────────────────────────────────┐    │
│  │          Model Catalog + Families (catalog/, families/) │    │
│  │   ModelVariant → ModelFamily → ModelTask                │    │
│  └─────────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. Module Layout

```
crates/izwi-core/src/
├── engine/
│   ├── mod.rs               # Engine public API
│   ├── core.rs              # EngineCore — central inference loop
│   ├── config.rs            # EngineCoreConfig
│   ├── scheduler.rs         # Scheduler, SchedulingPolicy
│   ├── executor.rs          # UnifiedExecutor, NativeExecutor, ModelExecutor trait
│   ├── cache/               # Physical arenas, transactions, prefix/window tables
│   ├── request_processor.rs # Tokenisation, prompt validation
│   └── output_processor.rs  # Token sampling, streaming output assembly
├── runtime/
│   ├── mod.rs               # Runtime module exports
│   ├── service.rs           # RuntimeService — top-level orchestrator
│   ├── adapters.rs          # Capability-to-model adapter metadata
│   ├── capabilities/        # Executable capability planning contracts
│   ├── broker.rs            # Rollout-aware routing/broker shadow gate
│   ├── pipeline.rs          # Multi-stage voice graph contracts
│   ├── asr.rs               # ASR runtime handlers
│   ├── tts.rs               # TTS runtime handlers
│   ├── chat.rs              # Chat runtime handlers
│   ├── speech_to_speech.rs  # Speech-to-speech runtime handlers
│   ├── diarization.rs       # Speaker diarization runtime handler
│   └── kokoro.rs            # Kokoro direct-model TTS handler
├── catalog/
│   └── variant.rs           # ModelVariant, ModelFamily, ModelTask, InferenceBackendHint
├── backends/
│   ├── mod.rs               # ExecutionBackend, BackendRouter
│   └── kv/                  # CPU reference and Metal/CUDA direct-page runtimes
├── families/
│   └── …                    # Per-family model loading helpers
├── models/
│   ├── shared/
│   │   ├── attention/
│   │   │   ├── batched.rs   # Batched attention kernel
│   │   │   └── paged.rs     # Paged attention kernel
│   │   └── …
│   └── architectures/       # Concrete model implementations
└── codecs/                  # Audio codec wrappers (Encodec, DAC, …)
```

---

## 4. Layer-by-Layer Breakdown

### 4.1 Runtime Orchestration (`runtime/`)

The runtime layer is the **top-level owner of all engine state**. `RuntimeService` holds the `CoreEngine`, `BackendRouter`, rollout-aware `InferenceBroker`, runtime adapter registry, model manager, model registry, codec state, residency tracking, and telemetry collector. It exposes the unified interface consumed by the HTTP layer.

Sub-modules handle task-specific orchestration:

| Module | Responsibility |
|---|---|
| `service.rs` | Lifecycle management, backend selection, telemetry, broker observation, model residency, and task dispatch |
| `adapters.rs` | Capability metadata for ASR, realtime ASR, TTS, streaming TTS, chat, audio chat, speech-to-speech, diarization, forced alignment, VAD, endpointing, and tokenizers |
| `capabilities/` | Capability execution planning and validation against adapter metadata |
| `broker.rs` | Shadow/on rollout gate for routing validation before execution cutover |
| `pipeline.rs` | Contract graphs for modular voice turns, unified voice turns, and diarization transcripts |
| `asr.rs`, `tts.rs`, `chat.rs`, `speech_to_speech.rs`, `diarization.rs`, `kokoro.rs` | Task-specific orchestration and direct-model paths |

The server also owns a durable batch runtime in `crates/izwi-server/src/batch_runtime`. Current ASR and TTS product routes create durable jobs, input artifacts, and one queued executable stage each. Multi-stage graph materialization is being introduced as a routing/runtime foundation before broader worker cutover.

### 4.2 Model Catalog (`catalog/`)

`variant.rs` is the single source of truth for **model identity and capability mapping**.

```rust
pub enum ModelFamily { Whisper, Qwen, Lfm2, Dia, … }
pub enum ModelTask   { Asr, Tts, Chat, Diarization, … }
pub enum InferenceBackendHint { CandleNative }
```

`ModelVariant` implements:
- `family()` — maps variant string to `ModelFamily`
- `primary_task()` — maps variant to `ModelTask`
- `backend_hint()` — advises `BackendRouter` on preferred backend

The `parse_model_variant` function and task-specific resolvers (`resolve_tts_variant`, `resolve_asr_variant`, etc.) handle string-to-variant parsing from API requests and config files.

### 4.3 Backend Router (`backends/`)

`BackendRouter` selects the concrete `ExecutionBackend` at model-load time:

```rust
pub enum ExecutionBackend {
    CandleNative,   // CPU via candle
    CandleMetal,    // Apple GPU via candle + Metal
    CandleCuda,     // NVIDIA GPU via candle + CUDA
}
```

Selection logic: `ModelVariant` → `InferenceBackendHint` → device availability check → `ExecutionBackend`.

CUDA is an active backend in the runtime. Linux and Windows native release artifacts are CPU-only; source builds and the Docker `production-cuda` target remain the CUDA development, validation, and shipping paths.

### 4.4 Model Families (`families/`)

Per-family modules contain weight-loading helpers, tokeniser wrappers, and family-specific configuration parsing. They sit between the catalog (identity) and the architecture implementations (compute).

### 4.5 Shared Model Infrastructure (`models/shared/`)

Reusable building blocks shared across model architectures:

- **`attention/batched.rs`** — standard batched multi-head attention
- **`attention/paged.rs`** — paged attention over KV-cache blocks
- Positional encodings, layer normalisations, feed-forward helpers

### 4.6 Model Architectures (`models/architectures/`)

Concrete model graph implementations (Whisper encoder-decoder, Qwen transformer, LFM-2, Dia, etc.). Each architecture implements the `ModelExecutor` trait consumed by `NativeExecutor`.

### 4.7 Codec Namespace (`codecs/`)

Audio codec wrappers (Encodec, DAC, and others) used by TTS and speech-to-speech pipelines to convert between discrete audio tokens and waveforms.

---

## 5. Engine Core (`engine/`)

### 5.1 Entry Points — `Engine`

`Engine` (`engine/mod.rs`) is the **public API** for inference. It owns an `Arc<EngineCore>`, a `RequestProcessor`, and an `OutputProcessor`.

```
Engine
 ├── generate(request)          → blocking, returns complete output
 ├── generate_streaming(request) → returns async Stream of chunks
 └── run()                      → drives the EngineCore event loop
```

### 5.2 Central Orchestrator — `EngineCore`

`EngineCore` (`engine/core.rs`) coordinates all sub-systems in a tight **step loop**:

```
EngineCore::step()
  1. Scheduler::schedule()             → produces model-neutral work
  2. ManagedKvCacheManager::prepare()  → reserves physical pages and slot maps
  3. UnifiedExecutor::execute()        → writes/attends directly over pages
  4. ManagedKvCacheManager::finalize() → commits or aborts the transaction
  5. OutputProcessor::process()        → samples tokens, emits chunks
```

`EngineCore` owns one managed cache coordinator. A loaded adapter publishes an
ABI-v2 `InferenceStateCapability`: `Managed` binds backend-owned physical state,
while `Stateless` declares that no mutable state survives the invocation.
Managed negotiation is mandatory; there is no managed-to-model-owned fallback.
See [ADR 0001](./adr/0001-inference-state-abi-v2.md) for the ownership contract.

**Device execution note:** every device operation runs on that device's own
thread, one job at a time (§5.9), so a step's prefill and decode never race on
a Metal command buffer or a CUDA stream.

### 5.3 Request Processor

Handles the ingestion side:
- Tokenises text prompts / encodes audio inputs
- Validates sequence lengths against `max_model_len`
- Constructs `EngineCoreRequest` objects placed into the scheduler queue

### 5.4 Scheduler

`Scheduler` (`engine/scheduler/mod.rs`) implements a **continuous-batching** scheduler with three policies:

```rust
pub enum SchedulingPolicy {
    Fcfs,         // First-come, first-served
    Priority,     // Priority queue with preemption
    WeightedFair, // Workload-class weighted fairness (default)
}
```

Key `SchedulerConfig` parameters (all tunable via `EngineCoreConfig`):

| Parameter | Default | Description |
|---|---|---|
| `max_batch_size` | 8 | Maximum logical rows scheduled per step |
| `max_tokens_per_step` | 2,048 on CUDA, 384 on CPU/Metal | Token budget per scheduler step (`IZWI_MAX_TOKENS_PER_STEP`; 0 or unset is the backend default) |
| `max_seq_len` | model-dependent | Maximum sequence length |
| `enable_chunked_prefill` | false | Split long chat prefills across scheduler steps (opt-in) |
Physical managed-cache capacity is enforced during transactional batch
preparation. Work that cannot reserve its pages is deferred without creating a
second scheduler-side block table. VAD-triggered interruption remains separate
from KV ownership.

### 5.5 Executor — `UnifiedExecutor` / `NativeExecutor`

```
UnifiedExecutor
  └── Arc<RwLock<Box<dyn ModelExecutor>>>
        └── NativeExecutor   (current concrete implementation)
```

**Continuous chat decode semantics.** Qwen3, Qwen3.5, Qwen3.8, LFM2, and
Gemma3 expose retained scheduler-owned state and a tensor-continuous adapter.
Dense families share stacked projections and ragged paged attention. Hybrid
families additionally partition recurrent state per row while sharing their
compatible projections, MLPs, and attention calls. Sampling policy and RNG
remain request-owned after the shared tensor forward. Qwen3.8 MTP remains a
solo-row optimization; a multi-row transaction uses the target model's batched
decode path. `tensor_continuous_multirow_batches_total` proves physical
multi-row dispatch, while model call counters distinguish true model batching
from scalar-envelope fallback. Retained exact-SHA evidence is still required
before making backend-specific throughput claims.

For loaded CUDA Qwen3.8 adapters, an isolated request retains its preferred MTP
quantum after a soft scheduling SLA expires. Waiting or running peers still
reduce the grant to one token, and hard deadlines and output budgets remain
authoritative. `runtime.performance.cuda.mtp_quantum = "off"` restores the
previous soft-SLA behavior. Scheduler debug events named `Decode quantum
granted` include the requested/granted width and reason for scalar grants.

`UnifiedExecutor` provides an async-safe wrapper around any `ModelExecutor` implementation. `NativeExecutor` is the current concrete backend and manages per-task decode state:

| Decode State Struct | Task |
|---|---|
| `ActiveChatDecode` | Chat / LLM |
| `ActiveAsrDecode` | Automatic Speech Recognition |
| `ActiveQwenTtsDecode` | Qwen TTS |
| `ActiveLfm2TtsDecode` | LFM-2 TTS |
| `ActiveSpeechToSpeechDecode` | Speech-to-speech |

**Parallel execution (CPU):** `NativeExecutor::execute_requests_parallel` uses `thread::scope` to fan out a scalar envelope's rows across CPU threads. Only CPU rows do (`backends::policy::can_parallelize_requests`): Metal shares one command queue and CUDA one device stream.

### 5.9 Device Execution and Multi-User Serving

**One knob.** `max_num_seqs` (`IZWI_MAX_NUM_SEQS`, `--max-num-seqs`) is the
number of users served at once. Unset is the single-user profile on CPU and
Metal: the app's own parallel calls (title generation, voice stages) still
batch, and the portable KV pool holds one context. Set above 1 it is the
multi-user profile: scheduler rows, the decode width (clamped to the family's
certified width, `catalog/batch_width.rs`), retained sessions, the realtime
ASR session cap and the worker's in-flight invocations follow it, chunked
prefill turns on unless set explicitly, and the portable chat KV pool plans a
context per sequence (`max(context, seqs × min(context, 8,192))` tokens).
`runtime.concurrency` in `/v1/health` reports the resolved values. On CUDA
with no width fixed, the ASR families with a batched decode (Qwen3-ASR,
VibeVoice-ASR, Parakeet, Nemotron ASR) decode up to 32 rows, and Rumble,
Cohere Transcribe 2 and Whisper up to 64, while their encoders and prefill
keep the engine's eight; `asr_row_width` reports that ceiling and each loaded
model's `asr_decode_width` the width its memory fit chose.

**Device thread.** One OS thread per device runs every device operation
(`backends/device_thread.rs`). Control jobs (KV page operations, loads, frees)
run first, in order. Model work carries a flow (its loaded model) and a weight
(its workload class): the backlogged flow with the least weighted device time
runs next. A running job is never preempted.

**Physical admission.** Metal and CUDA admit one dispatch per device at a
time (`PhysicalExecutionAdmission`, `runtime/coordinator.rs`). Loaded models
sharing a device take turns in weighted-fair order, the device thread's
policy: each is charged its hold time divided by its class weight
(`runtime/coordinator/fair_permits.rs`). Direct runtime stages (encoders,
realtime pushes, diarization) are weighed the same way rather than queueing
as control jobs. Long work is chunked so it gives the device back:
long-form ASR runs one audio window per dispatch.

**Queue pools.** The coordinator admits jobs from two permit pools
(`runtime/coordinator.rs`). Realtime-class jobs, which include each real-time
session's lease for its whole life, take from the real-time pool; every other
class takes from the general pool of `IZWI_MAX_QUEUED_REQUESTS`. The real-time
pool holds the larger of that figure and the real-time ASR session cap. A full
general queue therefore cannot refuse a call, and an open session takes
nothing from the general queue. Memory admission and device arbitration are
shared by both pools.

**Execution lanes.** Each loaded model is one lane, and a step fences only its
own lane. `IZWI_LANE_STEP_DRIVERS=1` runs one step driver per lane instead of
one for the engine. It is off by default: a mixed chat, ASR, TTS and realtime
soak on an M1 Pro gave better TTS latency and a smaller worst chat gap with it
on, but worse chat TTFT, typical inter-token latency and realtime lag
(`SERVING_BENCHMARK.md`).

**Real-time reserve.** While a lane has live demand (a Realtime or Streaming
request waiting or running, or a real-time session operation, in the last
30 seconds), the scheduler starts Batch and Background requests only up to
`rows - R`, where `rows` is the model's decode rows bounded by the retained
sequences and `R` is `IZWI_REALTIME_ROW_RESERVE` or a quarter of the rows, at
least one. Requests already running are not stopped; held requests keep their
queue order and are charged no service. A one-row model reserves nothing, and
batch work always keeps one sequence. With no live demand batch work fills
every decode row, but a lane that retains more sequences than a dispatch
decodes starts Batch and Background requests only up to `sequences - R`
(never fewer than its rows, `R` then a quarter of the sequences): a sequence
cannot be taken back from a running request, and parked ones add no
throughput, so they stay free for the next live request. Under KV pressure the replay victim is
the request of the lightest workload class, then lowest priority, then
youngest. Long-form speech asks for the same limit before it fans out its
segments. `izwi_engine_scheduler_reserve_deferrals_total` counts the requests
the reserve held back.

**Long files.** A recording longer than a model's window is planned once and
each chunk runs as an ordinary single-pass request (a chunk row,
`runtime/asr/chunk_rows.rs`), so a file batches with itself and with other
requests; the texts commit in plan order. Four rules keep a file fast without
slowing short requests:

- *One decode.* The decode that validates an upload is the one the model
  reads (`DecodedAudioPayload`). A file of 1 MiB or more is decoded and
  resampled on up to `IZWI_AUDIO_DECODE_THREADS` threads, to the same samples
  bit for bit; all files together share half the cores.
- *Early rows.* While a long upload is still being decoded, its first settled
  chunks already run. The plan that counts is made from the whole file, and an
  early row is kept only if that plan holds the same chunk of the same
  samples (`early_rows` and `early_rows_kept` in the `chunking` diagnostics;
  `IZWI_ASR_LONG_FORM_EARLY_ROWS`). The planner follows the first two hours
  of a file on CUDA, which works through half an hour of audio before a
  longer file is decoded, and the first half hour elsewhere.
- *Row share.* While the runtime holds no Realtime, Interactive or Streaming
  request, and has held none for 2 seconds, a file takes up to three quarters
  of the model's decode rows (48 of 64); otherwise it keeps to the engine
  row width.
  Chunk rows run as Online work, behind short requests
  (`runtime/asr/chunk_row_gate.rs`, `IZWI_ASR_LONG_FORM_ROWS`).
- *Admission.* An interactive or streaming transcription longer than two
  minutes also takes one of `IZWI_MAX_LONG_AUDIO_REQUESTS` places (half the
  request limit), so a burst of recordings cannot hold every request permit.
  A recording that has to wait drops its decoded samples and is decoded again
  once admitted. Batch recordings are bounded by their class limit.

`izwi_asr_long_file_seconds{model,stage}` times a file's decode, plan, row
waits, first committed chunk and total.

**Bounded batch dispatches.** The same live demand bounds batch work that
runs outside the scheduler. A long Parakeet recording encodes its windows in
one pre-sequence preparation job; while its lane has live demand, a Batch or
Background recording ends that job after each window group and continues in a
new one, so the lane's live work waits for one group at most. The groups and
the stitched output are those of the single job, and with no live demand the
encode runs as one job. `izwi_engine_asr_encoder_live_yields_total` counts
the jobs ended this way. Chunked families (Whisper, Qwen3-ASR, Granite
Speech, LFM audio) already run one chunk per dispatch. VibeVoice-ASR and
Nemotron 3.5 Transcribe read the whole recording in one context and are not
split (see the runbook).

**Direct-route streams.** Kokoro streams its planned chunks on the
coordinator's direct route, one chunk per device job, while buffered Kokoro
runs in the engine as one atomic dispatch that joins its chunks; the engine
path cannot emit a chunk's audio before the dispatch commits. Each chunk job
takes the device at the weight of the request's workload class, as an engine
dispatch does, and a Realtime or Streaming stream is recorded as its model's
live demand before each chunk. The real-time reserve and the bounded batch
dispatches above therefore apply to a model whose only live work is a direct
stream. Within one model, chunk jobs and engine dispatches take turns in
arrival order.

**Stream pacing.** The runtime measures how far each engine speech stream is
ahead of real time where it hands audio to the transport: the audio handed on
less the time since the first of it. Past `IZWI_STREAM_LEAD_SECS` (3 by
default, 0 disables) the scheduler serves the request from the Batch class's
share of service until the lead has fallen to half the threshold, which it
does on the clock even if the stream produces nothing meanwhile. Only the
share changes: the request keeps its admission, deadlines, decode quanta,
capacity rank and device weight, the real-time reserve neither holds it nor
counts it as batch work, and while paced it is not live demand. Nothing is
throttled, so a paced stream on an idle device runs at full speed.
`izwi_engine_scheduler_stream_pacing_transitions_total` counts the times a
stream was lowered. Long-form speech synthesizes segments ahead of the one
being sent, and each segment is paced by its own lead at its hand-off to the
in-order relay. Kokoro's direct-route stream is not paced.

**Mixed steps.** A chat family certified in `catalog/mixed_step.rs` runs
prefill spans beside decode rows in one model call. None is certified yet; the
measurements are in the support matrix (`IZWI_MIXED_STEP=0|1` overrides).

**Capacity replay.** When managed KV cannot hold every running request, the
scheduler suspends the lowest-priority, youngest claim holder and replays it
later from its prompt and the tokens it already produced. A request is
replayed at most three times (`MAX_CAPACITY_REPLAYS`); after that the
claim-deadlock breaker decides.

**Batch invariance.** A request's output should not depend on which other
requests share its step. The Metal GQA decode kernel splits each row's context
from that row's length alone, so a row sums its attention in the same order
in any batch. Seeded requests (`seed` ≥ 1; seed 0 means a clock seed) then
repeat their solo output under load, which
`scripts/bench/run-audio-load.py` checks per request.

**Realtime ASR.** Nemotron sessions push their audio through one batcher per
runtime: pushes that arrive while a batch runs go out together in the next
one, through one device job and one cohort model call
(`runtime/asr/realtime_push.rs`). A session over the native stream cap falls
back to re-transcribing a rolling window and is told so.

### 5.6 Physical KV Cache and Paged Attention

Managed models publish their layer/head/dtype/window requirements through a
typed cache contract. Backend negotiation resolves page geometry and creates
the physical arenas. The coordinator owns generation-safe page references,
request tables, prefix references, sliding-window offsets, execution pins, and
reserve/prepare/finalize transactions.

CPU is the reference implementation. Metal uses native MSL slot-write and
block-table-aware attention kernels. CUDA uses device page operations plus
FlashAttention's paged variable-length path. All three consume packed tables
and slot mappings directly; they do not reconstruct model-level cache pages or
expand GQA KV heads with `repeat_kv`.

Prefix reuse publishes only committed full pages and performs physical
copy-on-write when a shared tail must diverge. Runtime telemetry is derived
from the same physical arenas and coordinator counters.

### 5.7 Output Processor

Converts raw logits from the executor into user-facing output:
- Token sampling (greedy / top-p / top-k)
- Stop-sequence detection
- Streaming chunk assembly and back-pressure management
- Audio token → waveform decoding (via `codecs/`)

### 5.8 Voice Activity Detection

VAD lives in the `izwi-vad` crate, outside the engine. Earshot scores 16 ms frames at 16 kHz, and a noise-floor tracker adds each frame's energy above the quietest smoothed energy of the last 3 s (SNR). Earshot normalizes every frame by its own level, so the SNR is what tells steady noise (pink, white, fan, hum) from a voice. Its consumers:
- **No-speech gate** (`runtime/asr_no_speech.rs` → `izwi-asr-toolkit::scan_speech_presence`): skips the model for hallucinating ASR families unless one second of input holds 200 ms of frames that clear both the score threshold and a 6 dB SNR margin.
- **Whisper long-form planner** (`engine/executor/audio.rs`): speech regions may only start on an SNR-qualified frame.
- **Realtime endpointing and barge-in** (`izwi-server` `voice_realtime.rs`): an utterance starts on raw frame SNR ≥ 6 dB and continues while smoothed SNR ≥ 3 dB.
- **Sortformer diarization mask**: score only, unchanged.
- **Native realtime ASR noise gate** (`runtime/asr.rs` `realtime_noise_gate`, `izwi_vad::NoiseGate`): for families that hallucinate on non-speech (Voxtral), input is held for a 500 ms lookahead and everything outside confirmed speech (the realtime endpointing rule above) is replaced with digital silence before the model sees it. Sample count and timing are unchanged.

---

## 6. Request Lifecycle

```
HTTP Request
    │
    ▼
RequestProcessor
    │  tokenise / encode audio
    ▼
Scheduler queue
    │
    ├─── Prefill phase ──────────────────────────────────────────┐
    │    • Allocate KV blocks for prompt tokens                  │
    │    • Run full forward pass over prompt                     │
    │    • Emit first token                                      │
    │                                                            │
    └─── Decode phase ───────────────────────────────────────────┤
         • Allocate one new KV block per step (if needed)        │
         • Run single-token forward pass                         │
         • Sample → emit token chunk → check stop condition      │
         • Loop until EOS or max_tokens                          │
                                                                 │
OutputProcessor ◄────────────────────────────────────────────────┘
    │
    ▼
HTTP Response (streaming or complete)
```

### 6.1 Prefill Phase

All prompt tokens are processed in a **single forward pass** (or across multiple chunked steps — see §6.3). KV vectors for every prompt position are written into allocated blocks. The first output token is produced at the end of prefill.

### 6.2 Decode Phase

Each decode step:
1. Reads KV vectors from the block table (paged attention)
2. Runs a single-token forward pass
3. Samples the next token
4. Appends the new KV vector to the current block (or allocates a new block when the current one is full)
5. Checks stop conditions (EOS token, max length, stop strings)

### 6.3 Chunked Prefill

When `enable_chunked_prefill = true`, long prompts for chat models with an
explicit span-resumable contract (Qwen3, Qwen3.5, Qwen3.8, LFM2, and Gemma3)
are split into chunks of at most `chunked_prefill_threshold` tokens (512 on
CUDA, 192 on CPU/Metal; the chunk does not shrink while other rows decode).
CUDA always chunks; CPU and Metal run whole prompts unless chunking is
enabled or the multi-user profile (`max_num_seqs` above 1) turns it on. This
allows the scheduler to interleave prefill chunks with decode steps, reducing
time-to-first-token for concurrent requests. The flag is exposed to operators
via TOML/env (`IZWI_ENABLE_CHUNKED_PREFILL`, `IZWI_CHUNKED_PREFILL_THRESHOLD`,
`IZWI_MAX_TOKENS_PER_STEP`).

---

## 7. Attention Mechanisms

Two attention kernels are available under `models/shared/attention/`:

| Kernel | File | Use case |
|---|---|---|
| Batched attention | `batched.rs` | Standard multi-head attention for prefill |
| Paged attention | `paged.rs` | Block-table-based attention for decode |

**Paged attention** is the key enabler of the KV-cache design: instead of a contiguous KV tensor per sequence, the kernel reads from a block table that maps logical positions to physical block slots. This allows:
- Non-contiguous memory allocation
- Block sharing between sequences (prefix caching, beam search)
- Fine-grained eviction and swapping

**Flash Attention** integration is listed as an optimisation opportunity (see §13).

---

## 8. Metal / Apple Silicon Optimisations

Izwi is designed with Apple Silicon as the primary target. Several subsystems have Metal-specific code paths:

### Unified Memory Awareness

Metal managed arenas allocate their real K/V backing on the selected Candle
device and account it through the shared physical resource authority. There is
no separate logical Metal cache manager.

### Page and Layout Negotiation

Page size, storage dtype, head geometry, and layout are negotiated from the
loaded model contract and Metal kernel capabilities rather than selected from
an engine-wide hard-coded geometry.

### One Thread per Metal Device

Candle's Metal device shares command-buffer state between the threads that use
it, so every Metal operation runs on the device's own thread (§5.9). Model
rows never fan out over request threads on Metal.

### Backend Selection

CPU managed KV is always compiled. macOS CLI/server builds include Metal by
default. CUDA product features include the direct paged FlashAttention runtime.
A managed capability fails closed at model load or request admission when the
selected build cannot provide its direct-page runtime.

### VibeVoice ASR Verification Status

The native Rust/Candle VibeVoice ASR path now has processor parity,
request-scoped text generation controls, structured transcript parsing, and
60-second tokenizer streaming chunks. See
[VibeVoice ASR Verification Notes](./VIBEVOICE_ASR_VERIFICATION.md) for the
backend smoke commands, the current CPU smoke evidence, CUDA host validation
steps, and the profiling gates for future tokenizer, connector, attention, or
KV-cache kernels.

---

## 9. Configuration Reference

All engine parameters are centralised in `EngineCoreConfig` (`engine/config.rs`).

| Parameter | Type | Default | Description |
|---|---|---|---|
| `models_dir` | `PathBuf` | platform data directory | Model weights directory |
| `max_num_seqs` | `Option<usize>` | `None` | Users served at once; sets rows, widths, KV sizing and chunked prefill (§5.9) |
| `max_batch_size` | `usize` | 8 | Maximum inference batch size |
| `max_seq_len` | `usize` | 4096 | Maximum sequence length |
| `max_tokens_per_step` | `usize` | 384 | Scheduler token budget per step |
| `block_size` | `usize` | 64 | Requested KV page size in tokens |
| `kv_cache_dtype` | `String` | `float16` | Requested dense KV dtype; Int8/Q4 fail before readiness |
| `max_blocks` | `usize` | 1024 | Aggregate physical page capacity |
| `enable_prefix_caching` | `bool` | `false` | Opt in to committed prefix reuse |
| `managed_prefix_cache_salt` | `Option<String>` | `None` | Required isolation namespace when prefix reuse is enabled |
| `max_prefix_cache_pages` | `Option<usize>` | `None` | Prefix page bound, clamped to preserve request capacity; `None` is 128 pages, or a quarter of a CUDA KV arena allocated in full at load |
| `enable_chunked_prefill` | `bool` | `false` | Split long prefills across scheduler steps |
| `chunked_prefill_threshold` | `usize` | 192 | Prompt threshold for chunked prefill |
| `backend` | `enum` | `auto` | Backend preference (`auto`, `cpu`, `metal`, `cuda`) |
| `scheduling_policy` | `SchedulingPolicy` | `Fcfs` | Scheduler policy |

`WorkerConfig` is derived from `EngineCoreConfig` and passed to `NativeExecutor` at construction time.

---

## 10. API Surface

The HTTP layer is implemented in `crates/izwi-server/src/api/`. The main router (`router.rs`) nests a mixed first-party and compatibility surface under `/v1`:

```
/v1
 ├── (internal)
 ├── first-party persisted resources and realtime APIs
 ├── openai-compatible endpoints
 └── admin
```

Static UI assets are served from the same router.

### 10.1 First-Party Persisted Resource Endpoints

These routes back the desktop UI's saved history and reusable assets. Canonical routes follow plural resource naming.

| Method | Path | Description |
|---|---|---|
| `GET, POST` | `/v1/speech-to-text/jobs` | Canonical list/create for saved transcription + diarization jobs |
| `GET, PATCH, PUT, DELETE` | `/v1/speech-to-text/jobs/:id` | Canonical fetch/update/delete for saved transcription + diarization jobs |
| `GET` | `/v1/speech-to-text/jobs/:id/audio` | Canonical stored source-audio fetch for speech-text jobs |
| `POST` | `/v1/speech-to-text/jobs/:id/reruns` | Canonical diarization rerun trigger for saved jobs |
| `POST` | `/v1/speech-to-text/jobs/:id/cancel` | Canonical diarization cancel trigger for in-flight jobs |
| `POST` | `/v1/speech-to-text/jobs/:id/summary/regenerate` | Canonical summary regeneration for both job kinds |
| `GET, POST` | `/v1/diarizations` | List or create saved diarization records |
| `GET, PATCH, PUT, DELETE` | `/v1/diarizations/:id` | Fetch, update, or delete a saved diarization record |
| `GET` | `/v1/diarizations/:id/audio` | Fetch stored diarization source audio |
| `POST` | `/v1/diarizations/:id/reruns` | Re-run diarization from a saved record's source audio |
| `POST` | `/v1/diarizations/:id/cancel` | Cancel an in-flight diarization rerun |
| `POST` | `/v1/diarizations/:id/summary/regenerate` | Regenerate a diarization summary |
| `GET, POST` | `/v1/text-to-speech` | List or create saved TTS records |
| `GET, DELETE` | `/v1/text-to-speech/:id` | Fetch or delete a saved TTS record |
| `GET` | `/v1/text-to-speech/:id/audio` | Fetch generated TTS audio |
| `GET, POST` | `/v1/voice-designs` | List or create saved voice design records |
| `GET, DELETE` | `/v1/voice-designs/:id` | Fetch or delete a saved voice design record |
| `GET` | `/v1/voice-designs/:id/audio` | Fetch generated voice design audio |
| `GET, POST` | `/v1/voice-clones` | List or create saved voice clone records |
| `GET, DELETE` | `/v1/voice-clones/:id` | Fetch or delete a saved voice clone record |
| `GET` | `/v1/voice-clones/:id/audio` | Fetch generated voice clone audio |
| `GET, POST` | `/v1/voices` | List or create reusable saved voices |
| `GET, DELETE` | `/v1/voices/:voice_id` | Fetch or delete a saved voice |
| `GET` | `/v1/voices/:voice_id/audio` | Fetch saved voice reference audio |
| `GET, POST` | `/v1/studio/projects` | List or create persisted Studio projects |
| `GET, PATCH, DELETE` | `/v1/studio/projects/:project_id` | Fetch, update, or delete a Studio project |
| `GET` | `/v1/studio/projects/:project_id/audio` | Fetch combined Studio project audio |
| `GET, PATCH` | `/v1/studio/projects/:project_id/meta` | Fetch or update Studio project metadata |
| `GET, POST` | `/v1/studio/projects/:project_id/pronunciations` | List or create Studio project pronunciation overrides |
| `DELETE` | `/v1/studio/projects/:project_id/pronunciations/:pronunciation_id` | Delete a Studio project pronunciation override |
| `GET, POST` | `/v1/studio/projects/:project_id/snapshots` | List or create Studio project snapshots |
| `POST` | `/v1/studio/projects/:project_id/snapshots/:snapshot_id/restore` | Restore a Studio project from a snapshot |
| `GET, POST` | `/v1/studio/projects/:project_id/render-jobs` | List Studio render jobs or queue segments for the render worker |
| `PATCH` | `/v1/studio/projects/:project_id/render-jobs/:job_id` | Cancel a Studio render job |
| `POST` | `/v1/studio/projects/:project_id/segments` | Create a Studio project segment |
| `GET, PATCH, DELETE` | `/v1/studio/projects/:project_id/segments/:segment_id` | Fetch, update, or delete a Studio project segment |
| `POST` | `/v1/studio/projects/:project_id/segments/:segment_id/split` | Split a Studio project segment |
| `POST` | `/v1/studio/projects/:project_id/segments/:segment_id/merge-next` | Merge a Studio project segment with the next segment |
| `PATCH` | `/v1/studio/projects/:project_id/segments/reorder` | Reorder Studio project segments |
| `POST` | `/v1/studio/projects/:project_id/segments/bulk-delete` | Bulk delete Studio project segments |
| `POST` | `/v1/studio/projects/:project_id/segments/:segment_id/render` | Queue one Studio project segment for rendering |
| `GET` | `/v1/studio/projects/:project_id/segments/:segment_id/audio` | Fetch one Studio segment's audio |
| `GET, POST` | `/v1/studio/folders` | List or create Studio project folders |
| `GET, POST` | `/v1/chat/threads` | List or create durable local chat threads |
| `GET, PATCH, DELETE` | `/v1/chat/threads/:thread_id` | Fetch, update, or delete a chat thread |
| `GET, POST` | `/v1/chat/threads/:thread_id/messages` | List messages or send a thread message |
| `GET, PATCH` | `/v1/voice/profile` | Fetch or update voice profile settings |
| `GET, DELETE` | `/v1/voice/observations` | List or clear voice memory observations |
| `DELETE` | `/v1/voice/observations/:observation_id` | Delete one voice memory observation |
| `GET` | `/v1/voice/sessions` | List persisted voice sessions |
| `GET` | `/v1/voice/sessions/:session_id` | Fetch one persisted voice session |
| `GET` | `/v1/media/{*path}` | Serve persisted local media by relative path |
| `GET` | `/v1/onboarding` | Fetch first-run onboarding state |
| `POST` | `/v1/onboarding/complete` | Mark first-run onboarding complete |
| `GET` | `/v1/preferences` | Fetch user preferences |
| `PUT` | `/v1/preferences/analytics` | Update analytics opt-in preference |
| `GET` | `/v1/speech-to-text/realtime/ws` | Preview realtime transcription WebSocket |
| `GET` | `/v1/voice/realtime/ws` | Preview realtime voice WebSocket |

### 10.2 OpenAI-Compatible And OpenAI-Style Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/v1/audio/speech` | Text-to-speech synthesis |
| `POST` | `/v1/audio/transcriptions` | Speech-to-text (Whisper) |
| `POST` | `/v1/chat/completions` | Chat / LLM completions |
| `GET` | `/v1/models` | List available models |
| `GET` | `/v1/models/:model` | Fetch one available model |
| `POST` | `/v1/responses` | Structured response generation; preview process-local response-object storage |
| `GET, DELETE` | `/v1/responses/:response_id` | Fetch or delete a process-local stored response object |
| `POST` | `/v1/responses/:response_id/cancel` | Preview lifecycle route for process-local response records |
| `GET` | `/v1/responses/:response_id/input_items` | Fetch input items for a process-local stored response object |

Sub-routers: `audio`, `chat`, `models`, `responses` (defined in `api/openai/mod.rs`).

Responses object storage is a compatibility convenience, not a durable product
store. Stored response objects are retained in bounded process memory and can be
evicted or lost on server restart. Durable local history is provided by the
SQLite-backed first-party chat and voice stores.

Current preview retention rules:

- `store: false` skips even process-local response retention.
- Stored response records are capped by `IZWI_MAX_RESPONSE_STORE_ENTRIES` and default to 512 entries.
- When the cap is exceeded, the oldest response records by `created_at` are evicted.
- Streaming response records are stored only after terminal completion or failure, not as a durable in-progress lifecycle object.
- `GET`, `DELETE`, `cancel`, and `input_items` operate only on currently retained process-local records.

### 10.3 Admin Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/v1/admin/models` | List all known model variants |
| `POST` | `/v1/admin/models/:variant/download` | Download model weights |
| `GET` | `/v1/admin/models/:variant/download/progress` | Stream model download progress events |
| `POST` | `/v1/admin/models/:variant/download/cancel` | Cancel an active model download |
| `POST` | `/v1/admin/models/:variant/load` | Load model into engine |
| `POST` | `/v1/admin/models/:variant/unload` | Unload model from engine |
| `GET` | `/v1/admin/models/:variant` | Get model info |
| `DELETE` | `/v1/admin/models/:variant` | Delete model weights |

### 10.4 Internal And Operator Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/livez` | Root liveness probe |
| `GET` | `/readyz` | Root readiness probe |
| `GET` | `/openapi.json` | Generated OpenAPI document for the stable compatibility contract and probes |
| `GET` | `/docs` | Local Scalar OpenAPI reference |
| `GET` | `/v1/live` | Versioned liveness probe |
| `GET` | `/v1/ready` | Versioned readiness probe |
| `GET` | `/v1/health` | Rich runtime/backend status payload |
| `GET` | `/v1/metrics` | JSON runtime telemetry snapshot |
| `GET` | `/v1/metrics/prometheus` | Prometheus runtime telemetry |
| `GET` | `/internal/*` | Compatibility aliases for the internal health/metrics routes |

---

## 11. Unimplemented / Planned Features

The following features are scaffolded or partially implemented but not yet active:

| Feature | Status | Notes |
|---|---|---|
| **Speculative Decoding** | Stub only | Draft model infrastructure not wired |
| **KV Cache Quantization (Int8/Q4)** | Unsupported | Legacy values parse for diagnostics, then fail before readiness; dense fallback is forbidden |
| **Paged FlashAttention** | Conditional | CUDA `flash-attn` builds promote only compatible, certified resolved cells; other cells use Portable |
| **Prefix Caching** | Opt-in | Namespaced committed-page reuse with copy-on-write and an independent capacity bound |
| **Beam Search** | Planned | Sampling infrastructure supports it; beam expansion logic pending |
| **CUDA hardware certification** | Partial | CUDA routing, native paged operations, and conditional FlashAttention exist; device numerical/model/soak evidence remains a release gate |
| **ROCm Backend** | Planned | No active ROCm execution path is wired yet |

---

## 12. Extension Points

### Adding a New Model Family

1. Add a variant to `ModelFamily` and `ModelTask` in `catalog/variant.rs` (the
   accelerator-free `izwi-model-catalog` crate, which izwi-core re-exports).
2. Implement `family()`, `primary_task()`, and `backend_hint()` arms for the new variant.
3. Create a loader in `families/<new_family>/`.
4. Implement `ModelExecutor` for the new architecture in `models/architectures/`.
5. Add an `Active*Decode` state struct in `executor.rs` if the model has incremental decode state.
6. Wire a runtime handler in `runtime/` if task-specific orchestration is needed.

### Adding a New Scheduler Policy

1. Add a variant to `SchedulingPolicy` in `scheduler.rs`.
2. Implement the scheduling logic in `Scheduler::schedule()`.
3. Expose the new policy via `EngineCoreConfig`.

### Adding a New Execution Backend

1. Add a variant to `ExecutionBackend` in `backends/mod.rs`.
2. Implement `BackendRouter` selection logic for the new backend.
3. Implement `ModelExecutor` for the backend in a new module.
4. Add device initialisation in the engine startup path.

---

## 13. Optimisation Opportunities & Recommendations

### Near-Term (High Impact)

| Opportunity | Expected Gain |
|---|---|
| **KV Int8 Quantization** | ~50% KV memory reduction; enable larger batches |
| **VAD Calibration** | Tune Earshot score thresholds and endpoint durations against production speech/noise captures |

### Medium-Term

| Opportunity | Notes |
|---|---|
| **Speculative Decoding** | Draft model must be same family; requires beam-compatible sampler |
| **Continuous Batching Tuning** | Profile `max_num_batched_tokens` vs. latency on target hardware |
| **Metal Kernel Fusion** | Fuse attention + softmax + projection into a single Metal kernel |

### Architecture Recommendations

- **Separate prefill and decode workers** — vLLM's "disaggregated prefill" pattern can further reduce head-of-line blocking for long prompts.
- **Quantized managed pages** — extend backend negotiation and direct kernels
  with validated Int8/FP8 layouts without reintroducing model-owned page
  materialization.
- **Async KV tiering** — add a physical transfer/residency contract with fences;
  do not model host/device movement with scheduler-only labels.
- **Metrics exposure** — expose `RuntimeTelemetrySnapshot` via a Prometheus-compatible `/metrics` endpoint for production observability.

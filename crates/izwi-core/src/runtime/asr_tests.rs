use super::*;
use crate::backends::BackendPreference;
use crate::config::EngineConfig;
use crate::engine::{EngineCoreRequest, ModelInstanceId, Priority, WorkloadClass};
use crate::runtime::adapters::{LoadedModelBundleDraft, RuntimeAdapterRegistry};
use crate::runtime::coordinator::JobSpec;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use uuid::Uuid;

/// The shared automatic ASR ceiling: prompt, one chunk of audio tokens and
/// the decode budget per sequence; one per retained row, under the native
/// context. Qwen3-ASR's 1,307 and VibeVoice's retained 1,938 come from it.
#[test]
fn shared_asr_ceiling_bounds_one_chunk_per_sequence() {
    assert_eq!(
        asr_sequence_ceiling(ASR_TEXT_PROMPT_TOKEN_RESERVE, 13.0, 30.0 / 0.95, 768),
        1_307
    );
    assert_eq!(
        asr_sequence_ceiling(
            512,
            7.5,
            60.0,
            crate::models::architectures::vibevoice::asr::vibevoice_auto_asr_max_tokens_for_duration(60.0)
        ),
        1_938
    );
    assert_eq!(asr_sequence_ceiling(128, 13.0, -1.0, 768), 896);
    assert_eq!(asr_automatic_context(65_536, 1_938, 8, 1), (1_938, 15_504));
    assert_eq!(asr_automatic_context(65_536, 1_938, 0, 1), (1_938, 1_938));
    assert_eq!(asr_automatic_context(1_024, 1_938, 8, 1), (1_024, 1_024));
    // In 64-token pages a 1,938-token sequence takes 31 pages.
    assert_eq!(
        asr_automatic_context(65_536, 1_938, 8, 64),
        (1_938, 8 * 1_984)
    );
    assert_eq!(asr_pool_sequence_tokens(1_938, 64), 1_984);
    assert_eq!(asr_pool_sequence_tokens(448, 64), 448);
    assert_eq!(asr_pool_sequence_tokens(448, 0), 448);
}

#[test]
fn offline_only_asr_models_stream_on_the_offline_route() {
    let adapters = RuntimeAdapterRegistry::built_in();
    for variant in [
        ModelVariant::ParakeetTdt06BV3,
        ModelVariant::Nemotron35AsrStreaming06B,
    ] {
        assert!(
            !asr_streams_natively(&adapters, variant),
            "{variant} has offline ASR only, so its streams take the offline route"
        );
    }
    let qwen = ModelVariant::Qwen3Asr06BGguf;
    assert!(asr_streams_natively(&adapters, qwen));
}

#[test]
fn stream_deltas_end_with_the_unstreamed_transcript_tail() {
    // Final-only: nothing streamed, the whole transcript is one delta.
    assert_eq!(
        unstreamed_transcript_tail("", "hello world"),
        Some("hello world")
    );
    assert_eq!(
        unstreamed_transcript_tail("hello ", "hello world"),
        Some("world")
    );
    assert_eq!(unstreamed_transcript_tail("hello", "hello"), None);
    assert_eq!(
        unstreamed_transcript_tail(" hello", "hello world"),
        Some(" world")
    );
    assert_eq!(unstreamed_transcript_tail("", ""), None);
    // Cleanup rewrote text already sent: appending cannot repair it.
    assert_eq!(unstreamed_transcript_tail("aaaaaaaa", "aaa b"), None);
}

fn env_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

/// SPK-F9: realtime sessions default to production limits (an 8-hour
/// lifetime instead of 10 minutes, a 90 s idle timeout instead of 30 s,
/// 16 sessions on CUDA), and the engine config overrides the
/// environment and the defaults.
#[test]
fn realtime_session_limits_default_for_production_and_follow_the_config() {
    // serve_runtime's tests set these variables under this lock.
    let _env = crate::env_test_lock()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let env_set = [
        ENV_ASR_REALTIME_MAX_SESSIONS,
        ENV_ASR_REALTIME_MAX_LIFETIME_SECS,
        ENV_ASR_REALTIME_IDLE_TIMEOUT_SECS,
    ]
    .iter()
    .any(|name| std::env::var_os(name).is_some());
    if !env_set {
        let resolve = |backend| {
            RealtimeAsrSessionLimits::resolve(RealtimeAsrSessionConfig::default(), backend)
                .unwrap()
        };
        let cuda = resolve(BackendKind::Cuda);
        assert_eq!(cuda.max_sessions, 16);
        assert_eq!(cuda.max_lifetime, Duration::from_secs(8 * 60 * 60));
        assert_eq!(cuda.idle_timeout, Duration::from_secs(90));
        for backend in [BackendKind::Cpu, BackendKind::Metal] {
            let limits = resolve(backend);
            assert_eq!(limits.max_sessions, 4, "{backend:?}");
            assert_eq!(limits.max_lifetime, cuda.max_lifetime);
            assert_eq!(limits.idle_timeout, cuda.idle_timeout);
        }
    }

    if !env_set {
        // `max_num_seqs` replaces the backend default; configuration wins.
        for backend in [BackendKind::Cpu, BackendKind::Metal, BackendKind::Cuda] {
            let limits = RealtimeAsrSessionLimits::resolve_for_sequences(
                RealtimeAsrSessionConfig::default(),
                backend,
                Some(6),
            )
            .unwrap();
            assert_eq!(limits.max_sessions, 6, "{backend:?}");
        }
        let configured = RealtimeAsrSessionLimits::resolve_for_sequences(
            RealtimeAsrSessionConfig {
                max_sessions: Some(2),
                ..Default::default()
            },
            BackendKind::Cuda,
            Some(6),
        )
        .unwrap();
        assert_eq!(configured.max_sessions, 2);
    }

    let configured = RealtimeAsrSessionLimits::resolve(
        RealtimeAsrSessionConfig {
            max_sessions: Some(9),
            max_lifetime_secs: Some(3_600),
            idle_timeout_secs: Some(120),
        },
        BackendKind::Metal,
    )
    .unwrap();
    assert_eq!(configured.max_sessions, 9);
    assert_eq!(configured.max_lifetime, Duration::from_secs(3_600));
    assert_eq!(configured.idle_timeout, Duration::from_secs(120));
    for zero in [
        RealtimeAsrSessionConfig {
            max_sessions: Some(0),
            ..Default::default()
        },
        RealtimeAsrSessionConfig {
            max_lifetime_secs: Some(0),
            ..Default::default()
        },
        RealtimeAsrSessionConfig {
            idle_timeout_secs: Some(0),
            ..Default::default()
        },
    ] {
        assert!(matches!(
            RealtimeAsrSessionLimits::resolve(zero, BackendKind::Cpu),
            Err(Error::ConfigError(_))
        ));
    }
}

fn saa_decode_policy(secs: f32) -> usize {
    (GRANITE_SAA_NEW_TOKEN_RESERVE
        + (secs * GRANITE_SAA_NEW_TOKENS_PER_SECOND).ceil() as usize)
        .clamp(GRANITE_SAA_MIN_NEW_TOKENS, GRANITE_SAA_MAX_NEW_TOKENS)
}

fn saa_demand_fits(context_tokens: usize, secs: f32) -> bool {
    let audio_tokens = (secs * 10.0).ceil() as usize;
    ASR_TEXT_PROMPT_TOKEN_RESERVE
        .saturating_add(audio_tokens)
        .saturating_add(saa_decode_policy(secs))
        <= context_tokens
}

#[test]
fn invocation_solver_bounds_chunk_seconds_to_context() {
    let InvocationAudioLimit::Limited(limit) =
        solve_invocation_audio_limit(4_096, 10.0, ASR_TEXT_PROMPT_TOKEN_RESERVE, saa_decode_policy)
    else {
        panic!("a 4096-token context must admit audio chunks");
    };
    assert!(
        (205.0..=207.0).contains(&limit),
        "unexpected solved limit {limit}"
    );
    assert!(saa_demand_fits(4_096, limit));
    assert!(!saa_demand_fits(4_096, limit + 0.5));

    // A 1024-token context cannot fit the 30 s family minimum: the solver
    // degrades to roughly 9.6 s so constrained hosts stay functional.
    let InvocationAudioLimit::Limited(small) =
        solve_invocation_audio_limit(1_024, 10.0, ASR_TEXT_PROMPT_TOKEN_RESERVE, saa_decode_policy)
    else {
        panic!("a 1024-token context must still admit minimal chunks");
    };
    assert!((9.0..=9.65).contains(&small), "unexpected limit {small}");
    assert!(small < GRANITE_SAA_MIN_CHUNK_SECS);
}

#[test]
fn invocation_solver_fails_closed_when_minimum_does_not_fit() {
    let outcome =
        solve_invocation_audio_limit(512, 10.0, ASR_TEXT_PROMPT_TOKEN_RESERVE, saa_decode_policy);
    assert_eq!(outcome, InvocationAudioLimit::Infeasible);
    let outcome = solve_invocation_audio_limit(4_096, 0.0, ASR_TEXT_PROMPT_TOKEN_RESERVE, saa_decode_policy);
    assert_eq!(outcome, InvocationAudioLimit::Infeasible);
}

#[test]
fn compose_keeps_hint_when_audio_never_reaches_the_decoder() {
    let composed = compose_invocation_audio_limit(Some(30.0), None, Some(1_024), saa_decode_policy)
        .expect("no-rate families compose to their hint");
    assert_eq!(composed, Some(30.0));

    let composed =
        compose_invocation_audio_limit(Some(30.0), Some(10.0), None, saa_decode_policy)
            .expect("no context resolves to the hint alone");
    assert_eq!(composed, Some(30.0));
}

#[test]
fn compose_applies_the_smaller_of_hint_and_context_budget() {
    let composed = compose_invocation_audio_limit(
        Some(540.0),
        Some(10.0),
        Some(4_096),
        saa_decode_policy,
    )
    .expect("feasible context composes");
    let InvocationAudioLimit::Limited(context_limit) =
        solve_invocation_audio_limit(4_096, 10.0, ASR_TEXT_PROMPT_TOKEN_RESERVE, saa_decode_policy)
    else {
        panic!("feasible context expected");
    };
    assert_eq!(composed, Some(540.0_f32.min(context_limit)));

    let error = compose_invocation_audio_limit(Some(540.0), Some(10.0), Some(512), saa_decode_policy)
        .expect_err("infeasible context must fail closed");
    assert!(error.to_string().contains("cannot fit even a minimal"));
}

#[test]
fn realtime_stream_variant_resolves_both_engine_backed_families() {
    assert_eq!(
        resolve_asr_realtime_stream_variant(Some("nvidia/nemotron-3.5-asr-streaming-0.6b",)),
        Some(ModelVariant::Nemotron35AsrStreaming06B)
    );
    assert_eq!(
        resolve_asr_realtime_stream_variant(Some("Nemotron 3.5 ASR Streaming 0.6B")),
        Some(ModelVariant::Nemotron35AsrStreaming06B)
    );
    assert_eq!(
        resolve_asr_realtime_stream_variant(Some("Voxtral-Mini-4B-Realtime-2602")),
        Some(ModelVariant::VoxtralMini4BRealtime2602)
    );
    assert_eq!(
        realtime_asr_execution_path(ModelVariant::Nemotron35AsrStreaming06B),
        RealtimeAsrPath::Direct
    );
    assert_eq!(
        realtime_asr_execution_path(ModelVariant::VoxtralMini4BRealtime2602),
        RealtimeAsrPath::Engine
    );
    assert_eq!(
        realtime_asr_execution_path(ModelVariant::WhisperLargeV3Turbo),
        RealtimeAsrPath::Direct
    );

    assert_eq!(resolve_asr_realtime_stream_variant(None), None);
    assert_eq!(
        resolve_asr_realtime_stream_variant(Some("Qwen3-ASR-1.7B")),
        None
    );
    assert_eq!(
        resolve_asr_realtime_stream_variant(Some("Whisper-Large-v3-Turbo")),
        None
    );
    assert_eq!(
        resolve_asr_realtime_stream_variant(Some("Parakeet-TDT-0.6B-v3")),
        None
    );
    assert_eq!(
        resolve_asr_realtime_stream_variant(Some("not-a-real-model")),
        None
    );
}

#[tokio::test]
async fn nemotron_public_push_and_finish_select_the_direct_native_path() {
    let runtime = RuntimeService::new(EngineConfig {
        backend: BackendPreference::Cpu,
        ..Default::default()
    })
    .unwrap();
    let now = Instant::now();
    let resources = Arc::new(StdMutex::new(RuntimeAsrRealtimeResources {
        model: None,
        state: None,
        execution_contract: None,
        residency_lease: None,
        job: None,
        session_lease: None,
        engine_session: None,
        engine_model: None,
        absolute_deadline: now + Duration::from_secs(60),
        idle_timeout: Duration::from_secs(60),
        last_activity: now,
        active_operations: 0,
        closed: false,
        timeout_reason: None,
    }));
    let mut stream = RuntimeAsrRealtimeStream {
        variant: ModelVariant::Nemotron35AsrStreaming06B,
        noise_gate: None,
        resources,
        activity: Arc::new(Notify::new()),
        operation_gate: Arc::new(tokio::sync::Mutex::new(())),
        max_samples: 16,
        committed_samples: 0,
        engine_sample_rate: None,
        engine_text: String::new(),
        engine_chunk_index: 0,
        segment: RealtimeEngineSegment::default(),
        lfm3: None,
    };

    // Nemotron routes to the direct native streaming path: the fixture
    // omits its loaded model, so both operations fail closed there.
    let push = runtime
        .push_asr_realtime_samples(&mut stream, &[0.0], 16_000)
        .await
        .expect_err("fixture intentionally omits the native stream model");
    assert!(push
        .to_string()
        .contains("realtime ASR stream model is unavailable"));
    assert!(!push.to_string().contains("Engine realtime ASR session"));

    let finish = runtime
        .finish_asr_realtime_stream(&mut stream)
        .await
        .expect_err("fixture intentionally omits the native stream model");
    assert!(finish
        .to_string()
        .contains("realtime ASR stream model is unavailable"));
    assert!(!finish.to_string().contains("Engine realtime ASR session"));
}

/// Only a model that hallucinates on non-speech pays the gate's lookahead:
/// Voxtral is gated, the Nemotron transducer is not.
#[test]
fn realtime_noise_gate_covers_hallucinating_families_only() {
    let gate = realtime_noise_gate(ModelVariant::VoxtralMini4BRealtime2602)
        .expect("Voxtral realtime is gated");
    assert_eq!(gate.lookahead_ms(), izwi_vad::DEFAULT_NOISE_GATE_LOOKAHEAD_MS);
    assert!(realtime_noise_gate(ModelVariant::Nemotron35AsrStreaming06B).is_none());
}

fn fixture_realtime_stream(
    max_samples: usize,
    session_lease: Option<Arc<RealtimeAsrSessionLease>>,
) -> RuntimeAsrRealtimeStream {
    let now = Instant::now();
    let resources = Arc::new(StdMutex::new(RuntimeAsrRealtimeResources {
        model: None,
        state: None,
        execution_contract: None,
        residency_lease: None,
        job: None,
        session_lease,
        engine_session: None,
        engine_model: None,
        absolute_deadline: now + Duration::from_secs(60),
        idle_timeout: Duration::from_secs(60),
        last_activity: now,
        active_operations: 0,
        closed: false,
        timeout_reason: None,
    }));
    RuntimeAsrRealtimeStream {
        variant: ModelVariant::VoxtralMini4BRealtime2602,
        noise_gate: None,
        resources,
        activity: Arc::new(Notify::new()),
        operation_gate: Arc::new(tokio::sync::Mutex::new(())),
        max_samples,
        committed_samples: 0,
        engine_sample_rate: None,
        engine_text: String::new(),
        engine_chunk_index: 0,
        segment: RealtimeEngineSegment::new(Some("en"), None),
        lfm3: None,
    }
}

fn text_output(text: &str, is_final: bool) -> StreamingOutput {
    let mut output = StreamingOutput::new("rollover".to_string(), 0, Vec::new(), 16_000);
    output.text = Some(text.to_string());
    output.is_final = is_final;
    output
}

/// SPK-F1: Voxtral prepares at most 30 s per session. Drive 70 s of
/// synthetic speech with pauses, then 70 s without any, through the
/// segment clock: no segment may exceed the ceiling, a segment ends in a
/// pause when the speaker leaves one near the ceiling, and continuous
/// speech still rolls over exactly at the ceiling.
#[test]
fn realtime_segment_clock_rolls_over_at_a_pause_or_the_ceiling() {
    const RATE: u32 = 16_000;
    const MAX: usize = 480_000;
    const FRAME: usize = 320;
    let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
    let mut speech = move || {
        (0..FRAME)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.6
            })
            .collect::<Vec<f32>>()
    };
    let silence = vec![0.0_f32; FRAME];
    let pause_samples = (RATE as usize) * REALTIME_SEGMENT_PAUSE_MS as usize / 1_000;
    let soft_start = MAX - MAX / REALTIME_SEGMENT_SOFT_ROLLOVER_DIVISOR;

    let run = |pattern: &mut dyn FnMut(usize) -> Vec<f32>| {
        let (mut committed, mut quiet, mut boundaries) = (0_usize, 0_usize, Vec::new());
        for frame_index in 0..(70 * RATE as usize / FRAME) {
            let frame = pattern(frame_index);
            if realtime_segment_rollover_due(committed, frame.len(), quiet, MAX, RATE) {
                boundaries.push((committed, quiet));
                committed = 0;
                quiet = 0;
            }
            committed += frame.len();
            assert!(committed <= MAX, "a segment exceeded the session ceiling");
            quiet = realtime_trailing_quiet_samples(quiet, &frame);
        }
        boundaries
    };

    // 1.6 s of speech, then 0.4 s of silence, repeated.
    let paused = run(&mut |index| {
        if index % 100 < 80 {
            speech()
        } else {
            silence.clone()
        }
    });
    assert_eq!(paused.len(), 2, "70 s of audio spans three segments");
    for (committed, quiet) in paused {
        assert!(committed >= soft_start && committed < MAX);
        assert!(quiet >= pause_samples, "the boundary must fall in a pause");
    }

    let continuous = run(&mut |_| speech());
    assert_eq!(continuous, vec![(MAX, 0), (MAX, 0)]);
}

#[test]
fn realtime_segment_clock_never_rolls_over_an_empty_segment() {
    let due = |committed, incoming, quiet| {
        realtime_segment_rollover_due(committed, incoming, quiet, 480_000, 16_000)
    };
    assert!(!due(0, 480_000, 0));
    assert!(!due(0, 320, 1_000_000));
    // Quiet audio before the soft window is not a boundary.
    assert!(!due(100_000, 320, 16_000));
    assert!(due(479_900, 320, 0));
}

/// A rollover keeps one continuous transcript: chunk numbering carries
/// over, the segment flush is not reported as the stream's final event,
/// and a missing word separator is restored at the boundary.
#[tokio::test]
async fn engine_segment_continuation_keeps_one_transcript_and_quota_slot() {
    let policy = RealtimeAsrSessionPolicy::new(RealtimeAsrSessionLimits {
        max_sessions: 1,
        max_lifetime: Duration::from_secs(60),
        idle_timeout: Duration::from_secs(60),
    })
    .expect("session policy");
    let lease = policy.try_acquire().expect("session slot");
    let mut stream = fixture_realtime_stream(480_000, Some(lease));
    stream.committed_samples = 480_000;
    stream.engine_sample_rate = Some(16_000);
    stream.segment.trailing_quiet_samples = 3_200;

    let first = stream.map_engine_outputs(vec![
        text_output("Hello", false),
        text_output(" world", false),
    ]);
    assert_eq!(first[1].text, "Hello world");

    let (session_lease, _, _) = stream.segment_authorities().expect("open stream");
    release_realtime_asr_cleanup(stream.detach())
        .await
        .expect("release the finished segment");
    assert!(stream.is_closed());
    assert_eq!(
        policy.permits.available_permits(),
        0,
        "the session keeps its quota slot across the rollover"
    );

    let mut next = fixture_realtime_stream(240_000, Some(session_lease));
    stream.continue_on(&mut next);
    drop(next);
    assert!(!stream.is_closed());
    assert_eq!(stream.max_samples, 240_000);
    assert_eq!(stream.committed_samples, 0);
    assert_eq!(stream.engine_sample_rate, None);
    assert_eq!(stream.segment.trailing_quiet_samples, 0);
    assert_eq!(stream.segment.language.as_deref(), Some("en"));
    assert_eq!(policy.permits.available_permits(), 0);

    let second = stream.map_engine_outputs(vec![
        text_output("", false),
        text_output("again", false),
        text_output(" today", true),
    ]);
    assert_eq!(second[1].delta, " again");
    assert_eq!(second[2].text, "Hello world again today");
    assert_eq!(second[2].chunk_index, 4);
    assert!(second[2].is_final);

    drop(stream);
    tokio::time::timeout(Duration::from_secs(1), async {
        while policy.permits.available_permits() != 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("closing the stream releases its one slot");
}

/// SPK-F1 regression: a push past the Engine session ceiling used to be
/// rejected while the stream stayed open, so every later frame failed
/// the same way. It must now roll over, or end the stream if the
/// rollover cannot run (this fixture has no Engine session to finish).
#[tokio::test]
async fn push_past_the_engine_ceiling_never_leaves_a_stream_that_rejects_every_frame() {
    let runtime = RuntimeService::new(EngineConfig {
        backend: BackendPreference::Cpu,
        ..Default::default()
    })
    .unwrap();
    let policy = RealtimeAsrSessionPolicy::new(RealtimeAsrSessionLimits {
        max_sessions: 1,
        max_lifetime: Duration::from_secs(60),
        idle_timeout: Duration::from_secs(60),
    })
    .expect("session policy");
    let mut stream =
        fixture_realtime_stream(16, Some(policy.try_acquire().expect("session slot")));
    stream.committed_samples = 16;
    stream.engine_sample_rate = Some(16_000);

    let error = runtime
        .push_asr_realtime_samples(&mut stream, &[0.25; 4], 16_000)
        .await
        .expect_err("the fixture cannot open a new segment");
    assert!(
        !error.to_string().contains("exceeds the stream reservation"),
        "the ceiling must trigger a rollover, not a per-frame rejection: {error}"
    );
    assert!(stream.is_closed(), "a failed rollover must end the stream");
}

#[test]
fn realtime_stream_reservation_routes_to_backend_memory_domains() {
    let cpu = realtime_stream_resource_vector(BackendKind::Cpu, 11, 29).unwrap();
    let metal = realtime_stream_resource_vector(BackendKind::Metal, 11, 29).unwrap();
    let cuda = realtime_stream_resource_vector(BackendKind::Cuda, 11, 29).unwrap();

    assert_eq!(cpu.host_bytes, ResourceAmount::Known(40));
    assert_eq!(cpu.device_bytes, ResourceAmount::Known(0));
    assert_eq!(cpu.unified_bytes, ResourceAmount::Known(0));
    assert_eq!(metal.host_bytes, ResourceAmount::Known(0));
    assert_eq!(metal.device_bytes, ResourceAmount::Known(0));
    assert_eq!(metal.unified_bytes, ResourceAmount::Known(40));
    assert_eq!(cuda.host_bytes, ResourceAmount::Known(11));
    assert_eq!(cuda.device_bytes, ResourceAmount::Known(29));
    assert_eq!(cuda.unified_bytes, ResourceAmount::Known(0));
}

#[test]
fn voxtral_operation_cost_uses_preparation_geometry_not_raw_samples() {
    let geometry = VoxtralRealtimePreparationGeometry {
        source_samples: 160,
        resampled_samples: 160,
        padded_samples: 320,
        mel_frames: 8,
        conv1_frames: 4,
        conv2_frames: 2,
        pooled_frames: 1,
        stable_frames: 1,
        embedding_elements: 32,
    };
    let batch = VoxtralRealtimePreparationBatchGeometry {
        width: 1,
        padded_mel_frames: 8,
        padded_conv_frames: 2,
        materialized_tensor_elements_per_row: 704,
        workspace_per_row_bytes: 4096,
    };
    let seal = VoxtralRealtimePreparationStageSeal {
        max_source_samples: 1_600,
        max_work_units: 1_600,
        max_materialized_tensor_elements_per_row: 1_024,
        max_workspace_bytes: 8192,
    };

    let cost = voxtral_realtime_preparation_cost_from_geometry(geometry, batch, seal).unwrap();

    assert_eq!(cost.logical_units, 160);
    assert_eq!(cost.tensor_elements, 704);
    assert_eq!(cost.workspace.temporary_bytes, ResourceAmount::Known(4096));
    assert_ne!(cost.tensor_elements, geometry.source_samples as u64);

    let undersized_seal = VoxtralRealtimePreparationStageSeal {
        max_materialized_tensor_elements_per_row: 703,
        ..seal
    };
    assert!(
        voxtral_realtime_preparation_cost_from_geometry(geometry, batch, undersized_seal)
            .is_err()
    );
}

#[test]
fn voxtral_committed_observation_excludes_transient_workspace() {
    let observed = voxtral_realtime_committed_observation(
        11,
        VoxtralRealtimePreparedResourceUsage {
            host_bytes: 40,
            tensor_bytes: 96,
        },
    )
    .unwrap();

    assert_eq!(observed, JobResourceObservation::new(62, 96));
}

#[test]
fn realtime_session_quota_is_held_until_all_in_flight_clones_exit() {
    let policy = RealtimeAsrSessionPolicy::new(RealtimeAsrSessionLimits {
        max_sessions: 1,
        max_lifetime: Duration::from_secs(60),
        idle_timeout: Duration::from_secs(10),
    })
    .expect("session policy");
    let stream_lease = policy.try_acquire().expect("first session");
    let in_flight_lease = stream_lease.clone();

    drop(stream_lease);
    assert!(matches!(policy.try_acquire(), Err(Error::Overloaded(_))));

    drop(in_flight_lease);
    assert!(policy.try_acquire().is_ok());
}

#[test]
fn realtime_session_policy_rejects_quota_that_would_panic_semaphore() {
    let result = RealtimeAsrSessionPolicy::new(RealtimeAsrSessionLimits {
        max_sessions: Semaphore::MAX_PERMITS + 1,
        max_lifetime: Duration::from_secs(60),
        idle_timeout: Duration::from_secs(10),
    });

    assert!(matches!(result, Err(Error::ConfigError(_))));
}

#[test]
fn realtime_session_expiration_distinguishes_idle_and_absolute_limits() {
    let started_at = Instant::now();
    let idle_deadline = started_at + Duration::from_secs(2);
    let absolute_deadline = started_at + Duration::from_secs(10);

    assert_eq!(
        realtime_asr_session_expiration(idle_deadline, absolute_deadline, idle_deadline, 0,),
        Some("realtime ASR stream exceeded its idle timeout")
    );
    assert_eq!(
        realtime_asr_session_expiration(idle_deadline, absolute_deadline, idle_deadline, 1,),
        None
    );
    assert_eq!(
        realtime_asr_session_expiration(absolute_deadline, absolute_deadline, idle_deadline, 1,),
        Some("realtime ASR stream exceeded its absolute lifetime")
    );
}

#[tokio::test(flavor = "current_thread")]
async fn realtime_watchdog_releases_idle_session_quota() {
    let policy = RealtimeAsrSessionPolicy::new(RealtimeAsrSessionLimits {
        max_sessions: 1,
        max_lifetime: Duration::from_secs(60),
        idle_timeout: Duration::from_millis(1),
    })
    .expect("session policy");
    let session_lease = policy.try_acquire().expect("first session");
    let now = Instant::now();
    let resources = Arc::new(StdMutex::new(RuntimeAsrRealtimeResources {
        model: None,
        state: None,
        execution_contract: None,
        residency_lease: None,
        job: None,
        session_lease: Some(session_lease),
        engine_session: None,
        engine_model: None,
        absolute_deadline: now + Duration::from_secs(60),
        idle_timeout: Duration::from_millis(1),
        last_activity: now - Duration::from_secs(1),
        active_operations: 0,
        closed: false,
        timeout_reason: None,
    }));
    let activity = Arc::new(Notify::new());
    spawn_realtime_asr_watchdog(&resources, activity);

    tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            let closed = resources.lock().expect("resource lock").closed;
            if closed && policy.permits.available_permits() == 1 {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("watchdog cleanup");

    let resources = resources.lock().expect("resource lock");
    assert_eq!(
        resources.timeout_reason,
        Some("realtime ASR stream exceeded its idle timeout")
    );
    assert!(resources.session_lease.is_none());
    drop(resources);
    assert!(policy.try_acquire().is_ok());
}

#[tokio::test(flavor = "current_thread")]
async fn realtime_stream_drop_releases_detached_session_quota() {
    let policy = RealtimeAsrSessionPolicy::new(RealtimeAsrSessionLimits {
        max_sessions: 1,
        max_lifetime: Duration::from_secs(60),
        idle_timeout: Duration::from_secs(60),
    })
    .expect("session policy");
    let session_lease = policy.try_acquire().expect("first session");
    let now = Instant::now();
    let resources = Arc::new(StdMutex::new(RuntimeAsrRealtimeResources {
        model: None,
        state: None,
        execution_contract: None,
        residency_lease: None,
        job: None,
        session_lease: Some(session_lease),
        engine_session: None,
        engine_model: None,
        absolute_deadline: now + Duration::from_secs(60),
        idle_timeout: Duration::from_secs(60),
        last_activity: now,
        active_operations: 0,
        closed: false,
        timeout_reason: None,
    }));
    let stream = RuntimeAsrRealtimeStream {
        variant: ModelVariant::VoxtralMini4BRealtime2602,
        noise_gate: None,
        resources,
        activity: Arc::new(Notify::new()),
        operation_gate: Arc::new(tokio::sync::Mutex::new(())),
        max_samples: 1,
        committed_samples: 0,
        engine_sample_rate: None,
        engine_text: String::new(),
        engine_chunk_index: 0,
        segment: RealtimeEngineSegment::default(),
        lfm3: None,
    };

    drop(stream);
    tokio::time::timeout(Duration::from_secs(1), async {
        while policy.permits.available_permits() != 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("drop cleanup");
    assert!(policy.try_acquire().is_ok());
}

#[tokio::test(flavor = "current_thread")]
async fn aborted_cleanup_task_retains_detached_authorities_fail_closed() {
    let policy = RealtimeAsrSessionPolicy::new(RealtimeAsrSessionLimits {
        max_sessions: 1,
        max_lifetime: Duration::from_secs(60),
        idle_timeout: Duration::from_secs(60),
    })
    .expect("session policy");
    let session_lease = policy.try_acquire().expect("first session");
    let cleanup = RealtimeAsrDetachedResources {
        state: None,
        model: None,
        execution_contract: None,
        residency_lease: None,
        job: None,
        session_lease: Some(session_lease),
        engine_session: None,
        engine_model: None,
    };
    let (entered_tx, entered_rx) = tokio::sync::oneshot::channel();
    let task = tokio::spawn(async move {
        let _guard = RealtimeAsrCleanupGuard::for_test(cleanup);
        let _ = entered_tx.send(());
        std::future::pending::<()>().await;
    });
    entered_rx.await.expect("cleanup task entered");

    task.abort();
    let _ = task.await;
    assert_eq!(policy.permits.available_permits(), 0);
    assert!(policy.try_acquire().is_err());
}

fn realtime_test_job(id: &str, backend: BackendKind, deadline: Option<Instant>) -> JobSpec {
    let mut resources = ResourceVector::zero();
    match backend {
        BackendKind::Cpu => resources.host_bytes = ResourceAmount::Known(1024 * 1024),
        BackendKind::Metal => resources.unified_bytes = ResourceAmount::Known(1024 * 1024),
        BackendKind::Cuda => {
            resources.host_bytes = ResourceAmount::Known(64 * 1024);
            resources.device_bytes = ResourceAmount::Known(1024 * 1024);
        }
    }
    JobSpec {
        request_id: id.to_string(),
        lane: CoordinatorLane::Realtime,
        priority: Priority::Normal,
        workload_class: WorkloadClass::Realtime,
        deadline,
        resources,
    }
}

fn realtime_test_contract(
    coordinator: &InferenceCoordinator,
    backend: BackendKind,
) -> LoadedExecutionContract {
    let draft = LoadedModelBundleDraft::build(
        &RuntimeAdapterRegistry::built_in(),
        coordinator.execution_group_id(),
        ModelInstanceId::new(1),
        ModelVariant::Nemotron35AsrStreaming06B,
        backend,
    )
    .expect("realtime test bundle draft");
    draft
        .execution_contracts(CapabilityKind::RealtimeAsr)
        .expect("realtime test contracts")
        .into_iter()
        .next()
        .expect("realtime adapter publishes a contract")
}

#[test]
fn oversized_realtime_packet_is_rejected_before_copy_or_model_work() {
    let side_effects = AtomicUsize::new(0);
    let result = validate_realtime_input_copy(4_801, 4_800).map(|()| {
        side_effects.fetch_add(1, Ordering::Relaxed);
        let _owned = vec![0.0_f32; 4_801];
        side_effects.fetch_add(1, Ordering::Relaxed);
    });

    assert!(matches!(result, Err(Error::InvalidInput(_))));
    assert_eq!(side_effects.load(Ordering::Relaxed), 0);
}

#[tokio::test(flavor = "current_thread")]
async fn realtime_blocking_work_respects_deadline_without_blocking_tokio() {
    let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 4));
    let job = coordinator
        .admit(realtime_test_job(
            "realtime-blocking-deadline",
            BackendKind::Cpu,
            Some(Instant::now() + std::time::Duration::from_millis(200)),
        ))
        .await
        .unwrap();
    let runner_job = job.clone();
    drop(job);
    let gate = Arc::new(tokio::sync::Mutex::new(()));
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let task_release = release.clone();
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let task_coordinator = coordinator.clone();
    let execution_contract = realtime_test_contract(&coordinator, BackendKind::Cpu);
    let runner = tokio::spawn(async move {
        run_realtime_blocking_operation(
            &task_coordinator,
            &runner_job,
            execution_contract,
            gate,
            "asr.realtime.test",
            move || {
                Ok(move || {
                    let _ = started_tx.send(());
                    let (lock, wake) = &*task_release;
                    let mut released = lock.lock().unwrap_or_else(|poison| poison.into_inner());
                    while !*released {
                        released = wake
                            .wait(released)
                            .unwrap_or_else(|poison| poison.into_inner());
                    }
                    Ok(())
                })
            },
        )
        .await
    });

    started_rx.await.unwrap();
    let heartbeat = tokio::time::timeout(
        std::time::Duration::from_millis(50),
        tokio::time::sleep(std::time::Duration::from_millis(5)),
    )
    .await;
    let result = tokio::time::timeout(std::time::Duration::from_secs(1), runner).await;
    let while_blocked = coordinator.snapshot();
    {
        let (lock, wake) = &*release;
        *lock.lock().unwrap_or_else(|poison| poison.into_inner()) = true;
        wake.notify_all();
    }
    tokio::time::timeout(std::time::Duration::from_secs(1), async {
        while coordinator.snapshot().active_executions != 0
            || coordinator.snapshot().active_jobs != 0
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();

    assert!(heartbeat.is_ok());
    assert!(matches!(
        result,
        Ok(Ok(Err(Error::Timeout(id)))) if id == "realtime-blocking-deadline"
    ));
    assert_eq!(while_blocked.active_executions, 1);
    assert_eq!(while_blocked.active_jobs, 1);
    assert_eq!(coordinator.snapshot().expired_total, 1);
}

#[tokio::test]
async fn cancelled_realtime_call_retains_stream_operation_order() {
    let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cuda, 2, 4));
    let job = coordinator
        .admit(realtime_test_job(
            "realtime-cancellation-order",
            BackendKind::Cuda,
            None,
        ))
        .await
        .unwrap();
    let gate = Arc::new(tokio::sync::Mutex::new(()));
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let stage = Arc::new(AtomicUsize::new(0));
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();

    let first_coordinator = coordinator.clone();
    let first_job = job.clone();
    let first_gate = gate.clone();
    let first_release = release.clone();
    let first_stage = stage.clone();
    let first_contract = realtime_test_contract(&coordinator, BackendKind::Cuda);
    let first = tokio::spawn(async move {
        run_realtime_blocking_operation(
            &first_coordinator,
            &first_job,
            first_contract,
            first_gate,
            "asr.realtime.test",
            move || {
                Ok(move || {
                    assert_eq!(first_stage.fetch_add(1, Ordering::SeqCst), 0);
                    let _ = started_tx.send(());
                    let (lock, wake) = &*first_release;
                    let mut released = lock.lock().unwrap_or_else(|poison| poison.into_inner());
                    while !*released {
                        released = wake
                            .wait(released)
                            .unwrap_or_else(|poison| poison.into_inner());
                    }
                    assert_eq!(first_stage.fetch_add(1, Ordering::SeqCst), 1);
                    Ok(())
                })
            },
        )
        .await
    });
    started_rx.await.unwrap();
    first.abort();
    assert!(first.await.unwrap_err().is_cancelled());

    let second_coordinator = coordinator.clone();
    let second_job = job.clone();
    let second_gate = gate.clone();
    let second_stage = stage.clone();
    let second_contract = realtime_test_contract(&coordinator, BackendKind::Cuda);
    let second = tokio::spawn(async move {
        run_realtime_blocking_operation(
            &second_coordinator,
            &second_job,
            second_contract,
            second_gate,
            "asr.realtime.test",
            move || {
                Ok(move || {
                    assert_eq!(second_stage.fetch_add(1, Ordering::SeqCst), 2);
                    Ok(())
                })
            },
        )
        .await
    });

    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    assert_eq!(stage.load(Ordering::SeqCst), 1);
    {
        let (lock, wake) = &*release;
        *lock.lock().unwrap_or_else(|poison| poison.into_inner()) = true;
        wake.notify_all();
    }
    tokio::time::timeout(std::time::Duration::from_secs(1), second)
        .await
        .unwrap()
        .unwrap()
        .unwrap();

    assert_eq!(stage.load(Ordering::SeqCst), 3);
    assert_eq!(coordinator.snapshot().active_executions, 0);
    drop(job);
    assert_eq!(coordinator.snapshot().active_jobs, 0);
}

#[test]
fn granite_auto_asr_budget_follows_the_ibm_reference_formula() {
    assert_eq!(granite_auto_asr_max_tokens_for_duration(0.0), 200);
    assert_eq!(granite_auto_asr_max_tokens_for_duration(3.0), 200);
    assert_eq!(granite_auto_asr_max_tokens_for_duration(27.303175), 200);
    assert_eq!(granite_auto_asr_max_tokens_for_duration(30.0), 200);
    assert_eq!(granite_auto_asr_max_tokens_for_duration(31.0), 207);
    assert_eq!(granite_auto_asr_max_tokens_for_duration(60.0), 400);
    assert_eq!(granite_auto_asr_max_tokens_for_duration(540.0), 3_600);
    assert_eq!(granite_auto_asr_max_tokens_for_duration(f32::NAN), 200);
}

#[test]
fn granite_planned_asr_budget_honours_the_request_ceiling() {
    let granite = ModelVariant::GraniteSpeech412BPlus;
    let mut auto = EngineCoreRequest::asr_bytes(vec![1]).with_model_variant(granite);
    apply_asr_max_tokens(&mut auto, granite, None);
    assert_eq!(granite_asr_planned_max_tokens(&auto, 3.0), 200);
    assert_eq!(granite_asr_planned_max_tokens(&auto, 60.0), 400);
    assert_eq!(
        granite_asr_planned_max_tokens(&auto, 540.0),
        GRANITE_ASR_AUTO_MAX_TOKENS
    );

    let mut explicit = EngineCoreRequest::asr_bytes(vec![1]).with_model_variant(granite);
    apply_asr_max_tokens(&mut explicit, granite, Some(96));
    assert_eq!(granite_asr_planned_max_tokens(&explicit, 60.0), 96);
}

#[test]
fn granite_timestamp_budget_covers_tagged_words_and_a_reserve() {
    assert_eq!(granite_timestamp_max_tokens_for_duration(0.0), 64);
    assert_eq!(granite_timestamp_max_tokens_for_duration(1.0), 90);
    assert_eq!(granite_timestamp_max_tokens_for_duration(30.0), 844);
    assert_eq!(granite_timestamp_max_tokens_for_duration(60.0), 1_624);
    assert_eq!(granite_timestamp_max_tokens_for_duration(f32::NAN), 64);
}

/// Only plus runs the timestamp task, so only plus gets its budget; a
/// base request asking for word timestamps keeps the ASR budget and is
/// timed by the aligner.
#[test]
fn granite_planned_budget_follows_the_task_the_request_runs() {
    let auto = |variant, word_timestamps| {
        let mut request = EngineCoreRequest::asr_bytes(vec![1])
            .with_model_variant(variant)
            .with_asr_native_word_timestamps(word_timestamps);
        apply_asr_max_tokens(&mut request, variant, None);
        request
    };
    let plus = ModelVariant::GraniteSpeech412BPlus;
    let base = ModelVariant::GraniteSpeech412B;
    assert_eq!(granite_asr_planned_max_tokens(&auto(plus, true), 30.0), 844);
    assert_eq!(
        granite_asr_planned_max_tokens(&auto(plus, true), 60.0),
        1_624
    );
    assert_eq!(
        granite_asr_planned_max_tokens(&auto(plus, true), 210.0),
        GRANITE_ASR_AUTO_MAX_TOKENS
    );
    assert_eq!(
        granite_asr_planned_max_tokens(&auto(plus, false), 30.0),
        200
    );
    assert_eq!(granite_asr_planned_max_tokens(&auto(base, true), 30.0), 200);

    let mut explicit = EngineCoreRequest::asr_bytes(vec![1])
        .with_model_variant(plus)
        .with_asr_native_word_timestamps(true);
    apply_asr_max_tokens(&mut explicit, plus, Some(300));
    assert_eq!(granite_asr_planned_max_tokens(&explicit, 60.0), 300);
}

#[test]
fn invocation_decode_room_matches_the_planner_demand_model() {
    // 30 s at 10 tokens/s: the 128-token text reserve and 300 audio tokens
    // leave 3,668 of 4,096 for decoding; a small context leaves none.
    assert_eq!(invocation_decode_room(4_096, 10.0, 30.0), 3_668);
    assert_eq!(invocation_decode_room(400, 10.0, 30.0), 0);

    // At the solved single-pass limit Granite's budget still fits the room.
    let InvocationAudioLimit::Limited(limit) = solve_invocation_audio_limit(
        4_096,
        10.0,
        ASR_TEXT_PROMPT_TOKEN_RESERVE,
        granite_auto_asr_max_tokens_for_duration,
    ) else {
        panic!("a 4096-token context must admit Granite audio");
    };
    assert!((237.0..=239.0).contains(&limit), "unexpected limit {limit}");
    assert!(
        granite_auto_asr_max_tokens_for_duration(limit)
            <= invocation_decode_room(4_096, 10.0, limit)
    );
}

#[test]
fn granite_auto_asr_request_uses_executor_adjusted_ceiling() {
    assert_eq!(
        granite_auto_asr_token_ceiling(ModelVariant::GraniteSpeech412BPlus),
        Some(GRANITE_ASR_AUTO_MAX_TOKENS)
    );
    assert_eq!(
        granite_auto_asr_token_ceiling(ModelVariant::WhisperLargeV3Turbo),
        None
    );
}

#[test]
fn single_window_and_chunked_transcripts_get_the_same_cleanup() {
    let raw = "  Total:   1000000000 units.............\n\nNext  line  ";
    let mut assembler =
        izwi_asr_toolkit::TranscriptAssembler::new(AsrLongFormConfig::default());
    assembler.push_chunk_text(raw);
    let chunked = assembler.finish();

    assert_eq!(
        asr_transcript_text(raw),
        "Total: 1000000000 units........\nNext line"
    );
    assert_eq!(asr_transcript_text(raw), chunked);
    assert_eq!(asr_transcript_text(&chunked), chunked);
}

#[test]
fn asr_response_language_prefers_the_hint_then_the_detected_language() {
    let detected = serde_json::json!({ "language": "de" });
    assert_eq!(
        asr_response_language(Some("en"), None, Some(&detected)).as_deref(),
        Some("en")
    );
    assert_eq!(
        asr_response_language(None, None, Some(&detected)).as_deref(),
        Some("de")
    );
    assert_eq!(asr_response_language(None, None, None), None);
    let undetected = serde_json::json!({ "language": null });
    assert_eq!(asr_response_language(None, None, Some(&undetected)), None);
    // A translation is in its target language.
    assert_eq!(
        asr_response_language(Some("fr"), Some("English"), Some(&detected)).as_deref(),
        Some("English")
    );
}

#[test]
fn only_a_model_with_style_options_takes_a_transcript_style() {
    use crate::engine::AsrTranscriptStyle;
    let words = AsrTaskOptions::default().with_style(AsrTranscriptStyle {
        digits: Some(false),
        ..AsrTranscriptStyle::default()
    });
    assert!(!words.style.is_default());
    validate_asr_task(ModelVariant::Rumble2Flash, None, None, &words).unwrap();
    validate_asr_task(
        ModelVariant::Rumble2Flash,
        Some("nl"),
        Some("Izwi"),
        &AsrTaskOptions::default(),
    )
    .unwrap();
    for variant in [
        ModelVariant::Qwen3Asr06BGguf,
        ModelVariant::WhisperLargeV3Turbo,
        ModelVariant::GraniteSpeech502B,
    ] {
        let error = validate_asr_task(variant, None, None, &words)
            .unwrap_err()
            .to_string();
        assert!(error.contains("transcript style"), "{variant}: {error}");
        validate_asr_task(variant, None, None, &AsrTaskOptions::default()).unwrap();
    }
    // Rumble takes none of the other task options, and a context prompt
    // has a bound.
    let keywords = AsrTaskOptions::new(None, vec!["Izwi".to_string()]);
    assert!(validate_asr_task(ModelVariant::Rumble2Flash, None, None, &keywords).is_err());
    let long = "word ".repeat(1_000);
    assert!(validate_asr_task(
        ModelVariant::Rumble2Flash,
        None,
        Some(&long),
        &AsrTaskOptions::default()
    )
    .is_err());
    // The style is part of what a prepared artifact is keyed on.
    assert_ne!(words, AsrTaskOptions::default());
}

#[test]
fn only_granite_speech_5_takes_a_translation_target_or_keywords() {
    let granite5 = ModelVariant::GraniteSpeech502B;
    let translate = AsrTaskOptions::new(Some("English".to_string()), Vec::new());
    let keywords = AsrTaskOptions::new(None, vec!["Izwi".to_string()]);

    validate_asr_task(granite5, Some("fr"), None, &translate).unwrap();
    validate_asr_task(granite5, None, None, &keywords).unwrap();
    validate_asr_task(granite5, None, None, &AsrTaskOptions::default()).unwrap();
    for variant in [
        ModelVariant::WhisperLargeV3Turbo,
        ModelVariant::GraniteSpeech412B,
    ] {
        validate_asr_task(variant, None, None, &AsrTaskOptions::default()).unwrap();
        assert!(matches!(
            validate_asr_task(variant, None, None, &translate),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            validate_asr_task(variant, None, None, &keywords),
            Err(Error::InvalidInput(_))
        ));
    }
    // 5.0's own limits: an unsupported pair and an oversized keyword.
    assert!(matches!(
        validate_asr_task(
            granite5,
            Some("ja"),
            None,
            &AsrTaskOptions::new(Some("German".to_string()), Vec::new()),
        ),
        Err(Error::InvalidInput(_))
    ));
    assert!(matches!(
        validate_asr_task(
            granite5,
            None,
            None,
            &AsrTaskOptions::new(None, vec!["x".repeat(129)]),
        ),
        Err(Error::InvalidInput(_))
    ));
}

#[test]
fn vibevoice_omitted_budget_is_admitted_at_the_ceiling_and_planned_by_duration() {
    let vibevoice = ModelVariant::VibeVoiceAsr;
    let mut auto = EngineCoreRequest::asr_bytes(vec![1]).with_model_variant(vibevoice);
    apply_asr_max_tokens(&mut auto, vibevoice, None);
    assert!(auto.asr_auto_max_tokens);
    assert_eq!(auto.params.max_tokens, 32_768);
    assert_eq!(vibevoice_asr_planned_max_tokens(&auto, 10.0), 512);
    assert_eq!(vibevoice_asr_planned_max_tokens(&auto, 60.0), 976);
    assert_eq!(vibevoice_asr_planned_max_tokens(&auto, 600.0), 7_456);
    assert_eq!(vibevoice_asr_planned_max_tokens(&auto, 3_600.0), 32_768);

    let mut explicit = EngineCoreRequest::asr_bytes(vec![1]).with_model_variant(vibevoice);
    apply_asr_max_tokens(&mut explicit, vibevoice, Some(200));
    assert!(!explicit.asr_auto_max_tokens);
    assert_eq!(vibevoice_asr_planned_max_tokens(&explicit, 600.0), 200);

    // The duration budget never exceeds what admission priced.
    auto.params.max_tokens = 700;
    assert_eq!(vibevoice_asr_planned_max_tokens(&auto, 60.0), 700);
}

#[test]
fn nemotron_transcribe_omitted_budget_is_admitted_at_the_card_and_planned_by_duration() {
    let transcribe = ModelVariant::Nemotron35Transcribe30BA4BFp8;
    let mut auto = EngineCoreRequest::asr_bytes(vec![1]).with_model_variant(transcribe);
    apply_asr_max_tokens(&mut auto, transcribe, None);
    assert!(auto.asr_auto_max_tokens);
    assert_eq!(auto.params.max_tokens, 16_384);
    // 16 tokens a second and 64 more, at most the card's 16,384.
    assert_eq!(nemotron_transcribe_asr_planned_max_tokens(&auto, 10.0), 224);
    assert_eq!(nemotron_transcribe_asr_planned_max_tokens(&auto, 30.0), 544);
    assert_eq!(
        nemotron_transcribe_asr_planned_max_tokens(&auto, 600.0),
        9_664
    );
    assert_eq!(
        nemotron_transcribe_asr_planned_max_tokens(&auto, 3_600.0),
        16_384
    );
    // A translation's budget is the same.
    auto.asr_task.translate_to = Some("de".into());
    assert_eq!(nemotron_transcribe_asr_planned_max_tokens(&auto, 30.0), 544);

    let mut explicit = EngineCoreRequest::asr_bytes(vec![1]).with_model_variant(transcribe);
    apply_asr_max_tokens(&mut explicit, transcribe, Some(16_384));
    assert!(!explicit.asr_auto_max_tokens);
    assert_eq!(
        nemotron_transcribe_asr_planned_max_tokens(&explicit, 30.0),
        16_384
    );
}

/// The engine's full-request admission of retained ASR rows into one shared
/// CPU pool of `pool_tokens` in the CUDA default's 64-token pages, with
/// `(retained, staged)` tensor-state rows. A row claims its prompt and
/// `max_tokens` in whole pages at its first prefill and holds one retained
/// tensor row (as Transcribe's Mamba state and Qwen3-ASR's prepared input
/// do) until its release. A one-head contract with a four-float tensor
/// keeps the arena small: claims count pages and rows, not bytes.
struct FullClaimPool {
    manager: crate::engine::ManagedKvCacheManager,
    runtime: std::sync::Arc<crate::engine::ManagedKvModelRuntime>,
    plans: u64,
}

impl FullClaimPool {
    fn new(pool_tokens: usize, (retained, staged): (u32, u32)) -> Self {
        use crate::kv::v2::{
            BoundedShape, CheckpointPolicy, KeyEncoding, PlacementPolicy, PrefixPolicy, ShapeAxis,
            ShapeDimension, ShapeExtent, StateClock, StateComponentId, StateDType,
            StateDomainHeader, StateDomainId, StateDomainSpec, StateGroupId, StateGroupSpec,
            StateScope, TensorComponentSpec, TensorRole, TensorStateDomainSpec,
        };
        let mut contract = crate::kv::test_contract();
        let StateDomainSpec::PagedAttention(domain) = &mut contract.domains[0] else {
            panic!("the test contract is paged attention");
        };
        for layer in &mut domain.layers {
            layer.query_heads = 1;
            layer.kv_heads = 1;
            layer.key_head_dim = 8;
            layer.value_head_dim = 8;
            layer.key_encoding = KeyEncoding::Rotary { rotary_dim: 8 };
        }
        contract
            .domains
            .push(StateDomainSpec::Tensor(TensorStateDomainSpec {
                header: StateDomainHeader {
                    id: StateDomainId::new(2),
                    scope: StateScope::Retained,
                    clock: StateClock::DecoderTokens,
                    placement: PlacementPolicy::BackendLocalWithHostOffload,
                    prefix: PrefixPolicy::Disabled,
                    checkpoint: CheckpointPolicy::Transactional,
                },
                components: vec![TensorComponentSpec {
                    id: StateComponentId::new(1),
                    role: TensorRole::RecurrentHidden,
                    shape: BoundedShape {
                        dimensions: vec![ShapeDimension {
                            axis: ShapeAxis::Hidden,
                            extent: ShapeExtent::Fixed { value: 4 },
                        }],
                    },
                    accepted_dtypes: vec![StateDType::F32],
                }],
            }));
        contract.groups = vec![StateGroupSpec {
            id: StateGroupId::new(1),
            domains: vec![StateDomainId::new(1), StateDomainId::new(2)],
            prefix_shareable: false,
        }];
        contract.validate().unwrap();
        let mut manager = crate::engine::ManagedKvCacheManager::default();
        let runtime = manager
            .bind_model_state_with_capacity(
                ModelInstanceId::new(7),
                BackendKind::Cpu,
                crate::engine::ManagedStateCapacityRequest {
                    total_paged_pages: 1 << 20,
                    logical_token_reach: Some(pool_tokens as u64),
                    retained_sequence_rows: retained,
                    staged_transaction_rows: staged,
                },
                64,
                &contract,
            )
            .unwrap();
        assert_eq!(runtime.plan().groups[0].page_tokens, 64);
        Self {
            manager,
            runtime,
            plans: 0,
        }
    }

    fn session(row: usize) -> crate::engine::SessionKey {
        crate::engine::SessionKey::new(format!("row-{row}"), 1)
    }

    /// Prefills `request`'s prompt as `row` and commits it; the row keeps
    /// its claim and tensor row until [`Self::release`].
    fn admit(&mut self, row: usize, request: &EngineCoreRequest) -> crate::error::Result<()> {
        use crate::backends::state::{PhysicalStateTransactionId, StateComponentValue};
        use crate::engine::{InputRange, SequencePhase, WorkUnit};
        self.plans += 1;
        let prompt = request.num_prompt_tokens();
        let work = WorkUnit::SequenceStep {
            phase: SequencePhase::Prefill,
            input: InputRange {
                start: 0,
                end: prompt,
            },
            max_output_steps: prompt,
            auxiliary_state: None,
        };
        let reservation = self
            .manager
            .prepare(
                &self.runtime,
                self.plans,
                &Self::session(row),
                &work,
                Some(request),
            )?
            .expect("a managed reservation");
        self.runtime.tensor_state().unwrap().stage_replace(
            PhysicalStateTransactionId::new(self.plans)?,
            crate::kv::v2::StateDomainId::new(2),
            0,
            prompt as u64,
            vec![StateComponentValue {
                component: crate::kv::v2::StateComponentId::new(1),
                tensor: Some(candle_core::Tensor::zeros(
                    4,
                    candle_core::DType::F32,
                    &candle_core::Device::Cpu,
                )?),
            }],
        )?;
        self.manager.finalize(
            &reservation,
            Some(&reservation.completed_write_receipt_for_test()),
            true,
        )
    }

    fn release(&mut self, row: usize) {
        self.manager.release_session(&Self::session(row)).unwrap();
    }

    /// How many of `requests` are admitted in order before the first
    /// refusal, and that refusal.
    fn admit_all(
        &mut self,
        requests: &[EngineCoreRequest],
    ) -> (usize, Option<crate::error::Error>) {
        for (row, request) in requests.iter().enumerate() {
            if let Err(error) = self.admit(row, request) {
                return (row, Some(error));
            }
        }
        (requests.len(), None)
    }
}

/// An automatic Nemotron 3.5 Transcribe row of `prompt` tokens over
/// `seconds` of audio, prepared as preparation prepares it (the card's
/// budget when `plan` is false, as before).
fn transcribe_row(prompt: usize, seconds: f32, plan: bool) -> EngineCoreRequest {
    use crate::models::architectures::nemotron_transcribe::MAX_CONTEXT_TOKENS;
    let transcribe = ModelVariant::Nemotron35Transcribe30BA4BFp8;
    let mut request = EngineCoreRequest::asr_bytes(vec![1]).with_model_variant(transcribe);
    apply_asr_max_tokens(&mut request, transcribe, None);
    if plan {
        request.params.max_tokens = nemotron_transcribe_asr_planned_max_tokens(&request, seconds);
    }
    request
        .install_prepared_sequence_input_tokens(prompt, MAX_CONTEXT_TOKENS)
        .unwrap();
    request
}

/// Nemotron 3.5 Transcribe rows share one 65,536-token pool and claim their
/// prompt and budget in full. The card's 16,384-token budget let three 30 s
/// rows in (decode widths of about 3 at 8 and 32 streams on the H100); the
/// planned budget admits 32, and 31 beside a 600 s row. A row that does not
/// fit beside the others waits for one to finish; it never fails.
#[test]
fn nemotron_transcribe_pool_admits_32_automatic_30s_rows() {
    use crate::models::architectures::nemotron_transcribe::MAX_CONTEXT_TOKENS;
    let backpressure = |error: Option<crate::error::Error>| {
        matches!(error, Some(crate::error::Error::Backpressure(_)))
    };
    // Prompts of the H100 matrix's 30 s (426-431 tokens) and 600 s (7,556)
    // clips.
    let short = || transcribe_row(431, 30.0, true);
    let long = || transcribe_row(7_556, 600.0, true);
    let row = short();
    assert_eq!(row.num_prompt_tokens() + row.params.max_tokens, 975);

    let rows = (0..32).map(|_| short()).collect::<Vec<_>>();
    let mut pool = FullClaimPool::new(MAX_CONTEXT_TOKENS, (64, 64));
    assert_eq!(pool.admit_all(&rows).0, 32);

    // A 600 s row (17,220 tokens) and 31 short ones take 766 of 1,024
    // pages; a second 600 s row waits until the first finishes.
    let mut mixed = vec![long()];
    mixed.extend((0..31).map(|_| short()));
    let mut pool = FullClaimPool::new(MAX_CONTEXT_TOKENS, (64, 64));
    assert_eq!(pool.admit_all(&mixed).0, 32);
    assert!(backpressure(pool.admit(32, &long()).err()));
    pool.release(0);
    pool.admit(32, &long()).unwrap();

    let card = (0..8)
        .map(|_| transcribe_row(431, 30.0, false))
        .collect::<Vec<_>>();
    let (admitted, refusal) = FullClaimPool::new(MAX_CONTEXT_TOKENS, (8, 8)).admit_all(&card);
    assert_eq!(admitted, 3);
    assert!(backpressure(refusal));
}

/// A Nemotron 3.5 Transcribe load holds 8 retained rows on CUDA (its decode
/// width; 8 more stage): a ninth concurrent request waits for a row instead
/// of failing, and binds once a row is released.
#[test]
fn nemotron_transcribe_requests_beyond_the_rows_wait_for_one() {
    use crate::models::architectures::nemotron_transcribe::MAX_CONTEXT_TOKENS;
    let rows = (0..9)
        .map(|_| transcribe_row(431, 30.0, true))
        .collect::<Vec<_>>();
    let mut pool = FullClaimPool::new(MAX_CONTEXT_TOKENS, (8, 8));
    let (admitted, refusal) = pool.admit_all(&rows);
    assert_eq!(admitted, 8);
    assert!(
        matches!(&refusal, Some(crate::error::Error::Backpressure(reason)) if reason.contains("sequence capacity")),
        "{refusal:?}"
    );
    pool.release(3);
    pool.admit(8, &rows[8]).unwrap();
}

/// Every automatic Qwen3-ASR request claims its whole sequence (the 2,048
/// default budget clamped to the 1,307-token context): 21 pages of 64. The
/// pool held 32 unrounded sequences, 654 pages, so 31 rows fit and the H100
/// deferred 18-130 steps for capacity at 32 streams. It now holds 32 rows.
#[test]
fn qwen3_asr_pool_admits_its_certified_width_of_automatic_30s_rows() {
    for variant in [ModelVariant::Qwen3Asr06BGguf, ModelVariant::Qwen3Asr17BGguf] {
        let width = crate::catalog::certified_decode_width(variant.family(), BackendKind::Cuda);
        assert_eq!(width, 32);
        let ceiling =
            crate::runtime::lifecycle::asr_envelope::minimum_sequence_tokens(variant).unwrap();
        let ceiling = usize::try_from(ceiling).unwrap();
        assert_eq!(ceiling, 1_307);
        let (sequence, pool) = asr_automatic_context(65_536, ceiling, width, 64);
        // A 30 s clip's prompt: 390 audio tokens and the text prompt (403
        // tokens at 29.8 s in the H100 matrix's B shape).
        let rows = (0..width)
            .map(|_| {
                let mut request = EngineCoreRequest::asr_bytes(vec![1]).with_model_variant(variant);
                apply_asr_max_tokens(&mut request, variant, None);
                request
                    .install_prepared_sequence_input_tokens(405, sequence)
                    .unwrap();
                request
            })
            .collect::<Vec<_>>();
        assert_eq!(
            rows[0].num_prompt_tokens() + rows[0].params.max_tokens,
            1_307
        );
        // The family's retained rows on the H100: 32 retained and staged.
        let rows_32 = (32, 32);
        assert_eq!(FullClaimPool::new(pool, rows_32).admit_all(&rows).0, width);
        let (admitted, refusal) = FullClaimPool::new(width * ceiling, rows_32).admit_all(&rows);
        assert_eq!(admitted, width - 1);
        assert!(matches!(
            refusal,
            Some(crate::error::Error::Backpressure(_))
        ));
    }
}

#[test]
fn asr_transcription_duration_prefers_prepared_input_over_executor_audio() {
    let mut output = crate::engine::OutputProcessor::new(16_000).process(
        crate::engine::ExecutorOutput {
            audio: Some(crate::engine::AudioOutput::new(Vec::new(), 16_000)),
            ..crate::engine::ExecutorOutput::terminal("asr-duration".to_string())
        },
        1,
        Duration::from_millis(300),
    );
    assert_eq!(output.audio.duration_secs, 0.0);
    output.input_audio_duration_secs = Some(1.5);
    assert_eq!(asr_transcription_duration_secs(&output), 1.5);

    // Families without preparation report the decoded input themselves.
    output.input_audio_duration_secs = None;
    output.audio.duration_secs = 2.0;
    assert_eq!(asr_transcription_duration_secs(&output), 2.0);
}

#[test]
fn omitted_asr_max_tokens_is_automatic_and_explicit_budget_is_kept() {
    let default_max_tokens = EngineCoreRequest::asr_bytes(vec![1]).params.max_tokens;
    let lfm = ModelVariant::Lfm25Audio15BGguf;

    let mut omitted = EngineCoreRequest::asr_bytes(vec![1]).with_model_variant(lfm);
    apply_asr_max_tokens(&mut omitted, lfm, None);
    assert!(omitted.asr_auto_max_tokens);
    assert_eq!(omitted.params.max_tokens, default_max_tokens);

    let mut explicit = EngineCoreRequest::asr_bytes(vec![1]).with_model_variant(lfm);
    apply_asr_max_tokens(&mut explicit, lfm, Some(96));
    assert!(!explicit.asr_auto_max_tokens);
    assert_eq!(explicit.params.max_tokens, 96);

    let granite = ModelVariant::GraniteSpeech412BPlus;
    let mut granite_auto = EngineCoreRequest::asr_bytes(vec![1]).with_model_variant(granite);
    apply_asr_max_tokens(&mut granite_auto, granite, None);
    assert!(granite_auto.asr_auto_max_tokens);
    assert_eq!(granite_auto.params.max_tokens, GRANITE_ASR_AUTO_MAX_TOKENS);
}

#[test]
fn speaker_attributed_asr_result_preserves_granite_turns() {
    let result = speaker_attributed_asr_result_from_text(
        "[Speaker 1]: hello there [Speaker 2]: hi back",
        Some("English".to_string()),
        4.0,
        Some(2),
        None,
    );

    assert_eq!(result.status, SpeakerAttributedAsrStatus::Ready);
    assert_eq!(result.language.as_deref(), Some("English"));
    assert_eq!(result.speaker_count, 2);
    assert!(result.warnings.is_empty());
    assert_eq!(
        result.speaker_turns,
        vec![
            SpeakerAttributedAsrTurn {
                speaker: "Speaker 1".to_string(),
                text: "hello there".to_string(),
                start_secs: None,
                end_secs: None,
            },
            SpeakerAttributedAsrTurn {
                speaker: "Speaker 2".to_string(),
                text: "hi back".to_string(),
                start_secs: None,
                end_secs: None,
            },
        ]
    );
}

#[test]
fn speaker_attributed_asr_warns_when_expected_speakers_are_missing() {
    let result = speaker_attributed_asr_result_from_text(
        "[Speaker 1]: one long turn",
        None,
        2.0,
        Some(2),
        None,
    );

    assert_eq!(result.status, SpeakerAttributedAsrStatus::Warning);
    assert_eq!(result.speaker_count, 1);
    assert_eq!(result.speaker_turns.len(), 1);
    assert!(result.warnings[0].contains("below requested minimum 2"));
}

#[test]
fn granite_saa_chunk_plan_keeps_long_audio_under_model_limit() {
    let sample_rate = 10;
    let samples = vec![0.0f32; 15_565];
    let chunks = granite_saa_chunk_plan(&samples, sample_rate, Some(540.0));

    assert!(chunks.len() > 1);
    assert_eq!(chunks.first().unwrap().start_sample, 0);
    assert_eq!(chunks.last().unwrap().end_sample, samples.len());
    assert!(chunks.iter().all(|chunk| chunk.len_samples()
        <= (GRANITE_SAA_HARD_MAX_CHUNK_SECS * sample_rate as f32) as usize));
}

#[test]
fn granite_saa_decode_budget_uses_saa_sized_limit() {
    let _guard = env_lock().lock().expect("env lock poisoned");
    let previous = std::env::var("IZWI_GRANITE_SAA_MAX_NEW_TOKENS").ok();
    std::env::remove_var("IZWI_GRANITE_SAA_MAX_NEW_TOKENS");

    assert_eq!(
        granite_saa_max_new_tokens_for_duration(27.0),
        GRANITE_SAA_MIN_NEW_TOKENS
    );
    assert_eq!(granite_saa_max_new_tokens_for_duration(240.0), 2176);
    assert_eq!(granite_saa_max_new_tokens_for_duration(510.0), 4336);
    assert_eq!(
        granite_saa_max_new_tokens_for_duration(600.0),
        GRANITE_SAA_MAX_NEW_TOKENS
    );
    assert!(granite_saa_max_new_tokens_for_duration(600.0) < 10_000);

    if let Some(previous) = previous {
        std::env::set_var("IZWI_GRANITE_SAA_MAX_NEW_TOKENS", previous);
    } else {
        std::env::remove_var("IZWI_GRANITE_SAA_MAX_NEW_TOKENS");
    }
}

#[test]
fn granite_saa_decode_budget_allows_explicit_override() {
    let _guard = env_lock().lock().expect("env lock poisoned");
    let previous = std::env::var("IZWI_GRANITE_SAA_MAX_NEW_TOKENS").ok();
    std::env::set_var("IZWI_GRANITE_SAA_MAX_NEW_TOKENS", "1234");

    assert_eq!(granite_saa_max_new_tokens_for_duration(240.0), 1234);

    if let Some(previous) = previous {
        std::env::set_var("IZWI_GRANITE_SAA_MAX_NEW_TOKENS", previous);
    } else {
        std::env::remove_var("IZWI_GRANITE_SAA_MAX_NEW_TOKENS");
    }
}

#[test]
fn granite_saa_assembler_dedupes_overlap_and_preserves_turns() {
    let mut assembler = GraniteSaaTranscriptAssembler::default();
    assert!(assembler
        .push_chunk_text(
            "[Speaker 1]: hello there [Speaker 2]: hi back from me now",
            0,
            0.0,
        )
        .is_empty());
    assert!(assembler
        .push_chunk_text(
            "[Speaker 2]: hi back from me now and more [Speaker 1]: ok",
            1,
            170.0,
        )
        .is_empty());

    let text = assembler.text();
    assert_eq!(text.matches("hi back from me now").count(), 1);
    assert_eq!(
        text,
        "[Speaker 1]: hello there [Speaker 2]: hi back from me now and more [Speaker 1]: ok"
    );
}

#[test]
fn granite_saa_assembler_relinks_labels_a_chunk_numbered_afresh() {
    // The second chunk opens on the guest, so Granite calls the guest
    // "Speaker 1" there; the shared words link it back to "Speaker 2".
    let mut assembler = GraniteSaaTranscriptAssembler::default();
    assembler.push_chunk_text(
        "[Speaker 1]: how did it all start [Speaker 2]: well I started as a trading company in nineteen seventy eight",
        0,
        0.0,
    );
    let warnings = assembler.push_chunk_text(
        "[Speaker 1]: as a trading company in nineteen seventy eight [Speaker 2]: what kind of things did you trade [Speaker 1]: cement",
        1,
        170.0,
    );

    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(
        assembler.text(),
        "[Speaker 1]: how did it all start [Speaker 2]: well I started as a trading company in nineteen seventy eight [Speaker 1]: what kind of things did you trade [Speaker 2]: cement"
    );
}

#[test]
fn granite_saa_assembler_flags_a_seam_it_could_only_guess() {
    let mut assembler = GraniteSaaTranscriptAssembler::default();
    assembler.push_chunk_text("[Speaker 1]: question [Speaker 2]: a long answer", 0, 0.0);
    let warnings = assembler.push_chunk_text(
        "[Speaker 1]: unrelated words [Speaker 2]: another question",
        2,
        367.6,
    );

    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("from 6:08 on are a best guess"), "{}", warnings[0]);
    assert!(warnings[0].contains("chunk 3"), "{}", warnings[0]);
    // The chunk's first speaker continues the transcript's last one.
    assert_eq!(
        assembler.text(),
        "[Speaker 1]: question [Speaker 2]: a long answer unrelated words [Speaker 1]: another question"
    );
}

/// Replays the chunk texts of a real long-form run through the assembler,
/// to tune seam linking against a reference without decoding again. Input
/// (`IZWI_SAA_REPLAY_CHUNKS`): a JSON array of `{chunk_start_secs, text}`
/// taken from the `Granite SAA chunk text` debug lines; output
/// (`IZWI_SAA_REPLAY_OUT`): the speaker turns as JSON.
#[test]
#[ignore = "needs IZWI_SAA_REPLAY_CHUNKS from a real run"]
fn granite_saa_replay_recorded_chunks() {
    #[derive(serde::Deserialize)]
    struct RecordedChunk {
        chunk_start_secs: f64,
        text: String,
    }
    let input = std::env::var("IZWI_SAA_REPLAY_CHUNKS").expect("IZWI_SAA_REPLAY_CHUNKS");
    let output = std::env::var("IZWI_SAA_REPLAY_OUT").expect("IZWI_SAA_REPLAY_OUT");
    let chunks: Vec<RecordedChunk> =
        serde_json::from_slice(&std::fs::read(input).expect("read chunks")).expect("chunks json");
    let mut assembler = GraniteSaaTranscriptAssembler::default();
    for (index, chunk) in chunks.iter().enumerate() {
        for warning in assembler.push_chunk_text(&chunk.text, index, chunk.chunk_start_secs) {
            eprintln!("{warning}");
        }
    }
    let turns = speaker_attributed_asr_result_from_text(&assembler.text(), None, 0.0, None, None)
        .speaker_turns;
    std::fs::write(output, serde_json::to_vec_pretty(&turns).unwrap()).expect("write turns");
}

#[test]
fn granite_saa_trims_a_decode_that_looped_to_its_token_limit() {
    // v2610 on a 49-minute interview: the speaker said "no" a few times
    // and the decode kept going until the budget ran out, ending mid-word.
    let looped = format!(
        "[Speaker 1]: okay, but the chinese are saying, {}n",
        "no, ".repeat(400)
    );
    assert_eq!(
        trim_trailing_repetition(&looped).as_deref(),
        Some("[Speaker 1]: okay, but the chinese are saying, no, no, no,")
    );
    let phrase_loop = format!("so we built it {}", "we built a refinery ".repeat(9));
    assert_eq!(
        trim_trailing_repetition(&phrase_loop).as_deref(),
        Some("so we built it we built a refinery we built a refinery we built a refinery")
    );
    // Repeats a speaker really makes stay.
    assert_eq!(trim_trailing_repetition("no, no, no, no. what kind of things"), None);
    assert_eq!(trim_trailing_repetition("[Speaker 1]: thank you"), None);
}

#[test]
fn granite_saa_splits_a_looping_chunk_into_overlapping_halves() {
    let sample_rate = 100;
    let chunk = AudioChunk {
        start_sample: 1_000,
        end_sample: 1_000 + 240 * sample_rate as usize,
    };
    let [first, second] = granite_saa_split_chunk(&chunk, sample_rate).expect("240 s splits");
    assert_eq!(first.start_sample, chunk.start_sample);
    assert_eq!(second.end_sample, chunk.end_sample);
    // The halves share the usual 30 s overlap around the middle.
    assert_eq!(first.end_sample - second.start_sample, 30 * sample_rate as usize);
    assert_eq!(
        (first.end_sample + second.start_sample) / 2,
        chunk.start_sample + 120 * sample_rate as usize
    );
    // Halves below the minimum chunk length are not split again.
    let short = AudioChunk {
        start_sample: 0,
        end_sample: 50 * sample_rate as usize,
    };
    assert!(granite_saa_split_chunk(&short, sample_rate).is_none());
}

#[test]
fn granite_saa_warns_only_when_memory_shortened_the_chunks() {
    let warning = granite_saa_memory_limit_warning(2_940.0, Some(142.0), Some(206.0))
        .expect("a 142 s limit against a 206 s checkpoint limit is memory-bound");
    assert!(warning.contains("at most 142 s instead of 206 s"), "{warning}");
    // Audio that fits one decode, a limit at the checkpoint's, or no limit
    // at all says nothing.
    assert_eq!(granite_saa_memory_limit_warning(120.0, Some(142.0), Some(206.0)), None);
    assert_eq!(granite_saa_memory_limit_warning(2_940.0, Some(206.0), Some(206.0)), None);
    assert_eq!(granite_saa_memory_limit_warning(2_940.0, None, Some(206.0)), None);
}

#[test]
fn granite_saa_long_form_cuts_at_the_longest_pause_before_the_cap() {
    let cfg = granite_saa_long_form_config(Some(206.0));
    assert!(cfg.prefer_longest_pause);
    assert!((cfg.hard_max_chunk_secs - 195.7).abs() < 0.01);
    // The pause search spans the last 2 x 20 s up to the cap.
    assert!((cfg.target_chunk_secs - (cfg.hard_max_chunk_secs - 20.0)).abs() < 0.01);
    assert!((cfg.silence_search_secs - 20.0).abs() < f32::EPSILON);
    assert!((cfg.overlap_secs - 30.0).abs() < f32::EPSILON);
}

#[test]
fn granite_saa_decode_diagnostics_warn_when_chunk_hits_token_limit() {
    let diagnostics = serde_json::json!({
        "decode": {
            "generated_tokens": 2500,
            "max_new_tokens": 2500,
            "stop_reason": "max_tokens"
        },
        "prompt": {
            "prompt_tokens": 512,
            "prefix_tokens": 0
        }
    });

    let decoded = granite_saa_decode_diagnostics(Some(&diagnostics));
    assert_eq!(
        decoded,
        GraniteSaaChunkDecodeDiagnostics {
            generated_tokens: Some(2500),
            max_new_tokens: Some(2500),
            stop_reason: Some("max_tokens".to_string()),
            prompt_tokens: Some(512),
            prompt_prefix_tokens: Some(0),
        }
    );

    let warning = granite_saa_max_token_warning(2, &decoded).expect("max token limit warning");
    assert!(warning.contains("chunk 3"));
    assert!(warning.contains("2500/2500"));
}

#[test]
fn granite_saa_progress_events_report_chunks_and_percent() {
    let chunks = vec![
        AudioChunk {
            start_sample: 0,
            end_sample: 100,
        },
        AudioChunk {
            start_sample: 90,
            end_sample: 200,
        },
    ];

    let processing = granite_saa_processing_progress(&chunks, 100);
    assert_eq!(processing.phase, AsrProgressPhase::Processing);
    assert_eq!(processing.total_chunks, Some(2));
    assert_eq!(processing.percent, Some(0.0));

    let finished = granite_saa_chunk_progress(
        AsrProgressPhase::ChunkFinished,
        0,
        &chunks[0],
        &chunks,
        100,
    );
    assert_eq!(finished.current_chunk, Some(1));
    assert_eq!(finished.total_chunks, Some(2));
    assert_eq!(finished.processed_audio_secs, Some(1.0));
    assert_eq!(finished.total_audio_secs, Some(2.0));
    assert_eq!(finished.percent, Some(50.0));
}

#[test]
fn speaker_attributed_asr_result_includes_long_form_warnings() {
    let result = speaker_attributed_asr_result_from_text_with_warnings(
        "[Speaker 1]: hello [Speaker 2]: hi",
        None,
        2.0,
        None,
        None,
        vec!["Granite SAA processed long audio in 2 chunks.".to_string()],
    );

    assert_eq!(result.status, SpeakerAttributedAsrStatus::Warning);
    assert_eq!(result.speaker_count, 2);
    assert_eq!(result.warnings.len(), 1);
    assert!(result.warnings[0].contains("2 chunks"));
}

#[test]
fn speaker_attributed_asr_rejects_non_granite_models() {
    let err = resolve_speaker_attributed_asr_variant(Some("Whisper-Large-v3-Turbo"))
        .expect_err("SAA should be Granite-only");
    assert!(err.to_string().contains("Granite-Speech-4.1-2B-Plus"));
    // Granite Speech 5.0 has no speaker task; the error says where its
    // speakers come from instead.
    for variant in ["Granite-Speech-5.0-2B", "Granite-Speech-5.0-2B-GGUF"] {
        let err = resolve_speaker_attributed_asr_variant(Some(variant))
            .expect_err("Granite Speech 5.0 has no speaker attribution");
        assert!(err.to_string().contains("diarization run"), "{err}");
    }
    assert_eq!(
        resolve_speaker_attributed_asr_variant(None).unwrap(),
        ModelVariant::GraniteSpeech412BPlus
    );
}

#[test]
fn offline_asr_observations_include_owned_and_decoded_storage() {
    let input = [1_u8, 2, 3, 4];
    let owned = OwnedAsrAudioInput::Bytes(input.to_vec());
    let owned_bytes = owned.retained_bytes();
    assert!(owned_bytes >= input.len());

    let copied = retained_host_observation(&[input.len(), owned_bytes]).unwrap();
    assert_eq!(copied.host_bytes, (input.len() + owned_bytes) as u64);

    let decoded = decoded_audio_with_scratch_observation(input.len(), 8, 4).unwrap();
    assert_eq!(
        decoded.host_bytes,
        (input.len() + 12 * std::mem::size_of::<f32>()) as u64
    );
}

/// A route that decoded an upload to validate it hands the samples over: the
/// request shares them, knows their length without decoding, and reads what
/// it would have decoded itself.
#[test]
fn an_upload_decoded_by_its_route_is_not_decoded_again() {
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data");
    for name in ["fox.wav", "diarization-2.mp3"] {
        let bytes = std::fs::read(data.join(name)).unwrap();
        let validated = crate::audio::decode_and_inspect_audio_bytes_canonical(&bytes)
            .unwrap()
            .mono_samples;
        let own = AsrAudioInput::from(&bytes).into_owned().into_samples().unwrap();
        assert_eq!(validated[..], own[..], "{name}");

        let samples: Arc<[f32]> = validated.into();
        let input = AsrAudioInput::from(&samples);
        assert_eq!(
            input.known_duration_secs(),
            Some(samples.len() as f32 / 16_000.0),
            "{name}"
        );
        let shared = input.into_owned().into_samples().unwrap();
        assert!(Arc::ptr_eq(&samples, &shared), "{name}");
    }
    // Only a WAV header tells an encoded upload's length without decoding.
    let wav = std::fs::read(data.join("fox.wav")).unwrap();
    assert!(AsrAudioInput::from(&wav).known_duration_secs().is_some());
    let mp3 = std::fs::read(data.join("diarization-2.mp3")).unwrap();
    assert_eq!(AsrAudioInput::from(&mp3).known_duration_secs(), None);
}

#[test]
fn qwen_asr_build_route_accounts_retained_prepared_audio_once() {
    let variant = ModelVariant::Qwen3Asr06BGguf;
    let mut request =
        EngineCoreRequest::asr_bytes(vec![1, 2, 3, 4]).with_model_variant(variant);
    let source_only = retained_engine_request_input_bytes(&request).unwrap();
    request
        .install_prepared_asr_audio(variant, vec![0.0; 513], 16_000)
        .unwrap();
    request
        .install_prepared_sequence_input_tokens(48, 4096)
        .unwrap();
    let retained = retained_engine_request_input_bytes(&request).unwrap();
    assert_eq!(retained - source_only, 513 * std::mem::size_of::<f32>());
    assert_eq!(
        retained_host_observation(&[retained]).unwrap().host_bytes,
        retained as u64
    );
}

#[tokio::test(flavor = "current_thread")]
async fn cancelled_offline_asr_stage_retains_job_and_execution_until_physical_exit() {
    let coordinator = Arc::new(InferenceCoordinator::new(BackendKind::Cpu, 1, 4));
    let job = coordinator
        .admit(realtime_test_job(
            "offline-asr-cancel",
            BackendKind::Cpu,
            None,
        ))
        .await
        .unwrap();
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let task_release = release.clone();
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let task_coordinator = coordinator.clone();
    let task_job = job.clone();
    drop(job);
    let runner = tokio::spawn(async move {
        task_coordinator
            .run_blocking_stage(&task_job, move || {
                let _ = started_tx.send(());
                let (lock, wake) = &*task_release;
                let mut released = lock.lock().unwrap_or_else(|poison| poison.into_inner());
                while !*released {
                    released = wake
                        .wait(released)
                        .unwrap_or_else(|poison| poison.into_inner());
                }
                Ok(())
            })
            .await
    });

    started_rx.await.unwrap();
    runner.abort();
    assert!(runner.await.unwrap_err().is_cancelled());
    assert_eq!(coordinator.snapshot().active_jobs, 1);
    assert_eq!(coordinator.snapshot().active_executions, 1);

    {
        let (lock, wake) = &*release;
        *lock.lock().unwrap_or_else(|poison| poison.into_inner()) = true;
        wake.notify_all();
    }
    tokio::time::timeout(std::time::Duration::from_secs(1), async {
        while coordinator.snapshot().active_jobs != 0
            || coordinator.snapshot().active_executions != 0
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
// The guard intentionally serializes process-global environment access for
// the complete asynchronous load attempt in this test.
#[allow(clippy::await_holding_lock)]
async fn parakeet_load_rejects_invalid_nemo_archive() {
    let _authority_lock = crate::engine::resources::test_support::authority_test_lock()
        .lock()
        .unwrap_or_else(|poison| poison.into_inner());
    let _guard = env_lock().lock().expect("env lock poisoned");

    let root = std::env::temp_dir().join(format!("izwi-parakeet-runtime-{}", Uuid::new_v4()));
    let model_dir = root.join("Parakeet-TDT-0.6B-v3");
    std::fs::create_dir_all(&model_dir).unwrap();
    std::fs::write(model_dir.join("parakeet-tdt-0.6b-v3.nemo"), b"mock-nemo").unwrap();

    let config = EngineConfig {
        models_dir: root.clone(),
        backend: BackendPreference::Cpu,
        ..Default::default()
    };

    let engine = RuntimeService::new(config).unwrap();
    let err = engine
        .load_model(ModelVariant::ParakeetTdt06BV3)
        .await
        .expect_err("invalid .nemo archive should fail to load");
    let msg = err.to_string();
    assert!(
        msg.contains(".nemo")
            || msg.contains("archive")
            || msg.contains("Failed to load")
            || msg.contains("invalid")
    );

    let _ = std::fs::remove_dir_all(root);
}

# Cohere Transcribe 2

Developer notes for the `CohereTranscribe2Asr` family
(`crates/izwi-core/src/models/architectures/cohere_transcribe2`), which runs
[`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
at revision `48365bd792a8542f8a833ee468c261106a9dc80d` and
[`CohereLabs/cohere-transcribe-2.0-nano`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
at revision `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8`.

## The models

| Part | 2.0 | 2.0 Nano |
|------|-----|----------|
| Checkpoint | One `model.safetensors`: 1,827 tensors, BF16, 2.15B parameters | 939 tensors, BF16, 0.46B parameters |
| Encoder | Conformer, 48 blocks, width 1280, FFN 3840, 8 heads | 24 blocks, width 768, FFN 2304, 8 heads |
| Subsampling | conv2d and two depthwise-separable stages, 256 channels, x8 in time: 12.5 frames per second | the same |
| Decoder | 8 layers, hidden 1024, FFN 3072, 8 query heads over 4 KV heads of 128 | 4 layers, otherwise the same |
| Vocabulary | 16,384 BPE pieces; the output head is the token table | the same |
| Limits | 35 s of audio and 512 decoder positions a pass | the same |

Both declare `model_type: cohere_asr_v2`. The file keeps its training
framework's tensor names (`encoder.pre_encode.*`, `encoder.layers.N.*`,
`transf_decoder._decoder.*`, `aux_ctc.*`) and a `residual_stream_scale: 64`
metadata entry: the residual stream is stored 64 times smaller than a
unit-gain stream.

## A family of its own

The module names no other family's module and no other family names it;
`family_separation` in `mod.rs` scans for both. Shared code comes from
`kernels`, `models::shared`, `backends` and the KV state contracts.

| File | Contents |
|------|----------|
| `config.rs` | `config.json`, `processor_config.json`, `generation_config.json` |
| `checkpoint.rs` | The tensor plan and the header check that runs before any weight is mapped |
| `frontend.rs` | Log-mel features and the family's own long-audio cuts |
| `encoder.rs`, `decoder.rs` | The two stacks and their load-time folds |
| `encoder/fused.rs` | The encoder pass on CUDA, with the steps between its products fused |
| `linear.rs`, `precision.rs`, `gauge.rs` | Dense layers in F32 or F16, the per-backend choice, the stream gauge |
| `prompt.rs`, `tokenizer.rs` | The six-token prompt, languages, token ids, the word splitter |
| `heads.rs`, `alignment.rs` | The CTC and boundary heads; forced alignment and boundary placement |
| `model.rs` | Load, batched encode, greedy decode, the lockstep and paged routes |
| `retained.rs` | Retained rows: the prepared window, prefill, single and batched decode steps |
| `state.rs` | The retained and invocation state a load publishes |

## Loading

1. `ensure_cohere_transcribe2_artifacts` requires the weights, the three
   configs, `tokenizer.json` and `alignment_tokenizer/tokenizer.json`.
2. `check_cohere_transcribe2_census` compares the file's header with the
   tensors the config implies. A missing, re-shaped or unexpected tensor
   fails by name.
3. Load-time folds: q, k and v become one projection, as do gate and up; the
   0.5 residual scale of the encoder feed-forward modules goes into
   `down_proj`; BatchNorm goes into the depthwise convolution.

| Device | Dense projections | Everything else |
|--------|-------------------|-----------------|
| CPU | F32 | F32 |
| Metal | F16 weights, F32 activations (`F16WeightLinear`), on a stream gauge of 64 | F32 |
| CUDA | The encoder's in BF16 as stored, with activations rounded to BF16 and F32 accumulation (`kernels::cuda::bf16_gemm`); the decoder's in F32 | F32 |

`IZWI_COHERE_TRANSCRIBE2_WEIGHTS` (`f32`, `f16`, or on CUDA `bf16`)
overrides the choice. A CUDA device whose cuBLAS does not multiply BF16
operands loads F32, where the encoder's projections multiply in TF32.

As stored, a few percent of the weights that write to the residual stream
are below F16's smallest normal value. Every reader of the stream is an
RMSNorm or a head that can be rescaled, so an F16 load multiplies the
writers by the declared scale, the stream epsilons by its square, and
divides the raw-stream readers by it. The scale is a power of two, so no
mantissa bit changes (`gauge.rs`; `a_regauged_stream_gives_identical_outputs`).

F16 projections are read, joined and rescaled on the host and uploaded once.
Read on the device, their F32 forms stay in Metal's buffer pool after the
load and the load exceeds its priced residency.

## Front end, prompt and output

16 kHz mono, pre-emphasis, a 512-point STFT with a 400-sample window and a
160-sample hop, 128 Slaney mel bins, `log(mel + 2^-24)`, then per-bin
normalisation over the clip. The reference adds dither of 1e-5; izwi adds
none, so outputs are deterministic and match the undithered transcripts in
the publisher's reference file.

The prompt is six fixed tokens: `▁ <|startofcontext|> <|startoftranscript|>
<|pnc|>`, `<|verbatim|>` or `<|clean|>`, and a language token or
`<|unklang|>` for detection. There is no free-text prompt, and the model does
not report the language it detected.

A request's `language` is a code or English name of one of the 14 languages.
Its transcript style maps onto the one switch: `verbatim: false` or
`filler: false` asks for the clean mode; `digits` is refused.

## Execution

A piece of up to 35 s is a retained row; longer audio is cut into such
pieces.

1. **Preparation** (`asr.encoder.cohere_transcribe2`). A host worker
   computes the log-mel. Requests that arrive together are encoded in one
   padded pass (`CohereTranscribe2EncoderBatcher`): rows are padded to the
   batch's longest, padded frames are masked and re-zeroed, and a row's
   output is what it gives alone up to float rounding. A queue holds rows
   of one length bucket (the power of two of its mel frames) that time
   their words or do not, so a short clip does not pay for a full window
   and no row is padded to twice its length: the stage refuses a batch
   whose padding exceeds its useful work, all rows at once. On CUDA a pass
   is sized by its working memory, not its row count: it carries the engine
   rows of full windows and up to four times as many rows of shorter clips
   (32 at the default eight), which share the pass's fixed cost
   (`catalog::asr_encoder_pass_rows`, `IZWI_COHERE_TRANSCRIBE2_ENCODER_PASS_ROWS`;
   `izwi_asr_encoder_pass_rows` reports rows per pass by length bucket).
   A pass takes its rows when it reaches the device, not when the first of
   them was queued, and on CUDA it is paced against the decode: while at
   least eight encoded requests are still decoding, the next pass waits
   until the decode has had twice the last pass's time or a request has
   waited 250 ms (`IZWI_ASR_ENCODER_PACE_PERCENT`,
   `IZWI_COHERE_TRANSCRIBE2_ENCODER_MAX_WAIT_MS`), so the requests that
   arrive meanwhile share it. A lone request is encoded at once. Each row
   leaves with its cross-attention keys and values
   per decoder layer and, when word timestamps were asked for, its two
   tapped encoder streams. On CUDA the two stride-2 depthwise convolutions
   of the subsampling run as one launch each
   (`kernels::depthwise_conv::depthwise_conv2d`, the same sums in the same
   order as the composition it replaces, checked once per device;
   `IZWI_CUDA_DEPTHWISE_CONV=0` keeps the composition). On Metal the stem
   convolution, those two stages and each block's depthwise convolution
   are one compute kernel each (`metal_kernels.rs`).
2. **Prefill** (`asr.prefill.cohere_transcribe2.tensor_static`, or
   `asr.prefill.scalar` where the family serves one row). The row's six
   prompt tokens. Its first span installs the cross-attention memory in a
   static-attention slot the row owns until it ends. A prefill dispatch
   takes up to the engine rows and prefills them one after another through
   the single-row path, so a row computes what it computes alone. A
   prefill never shares a transaction with decode rows: the scheduler
   serves waiting prefills once every eight decode-only steps, and on CUDA
   the family asks for every four
   (`ExecutionProfile::prefill_service_decode_steps`,
   `IZWI_COHERE_TRANSCRIBE2_PREFILL_SERVICE_STEPS`). A request that names
   no language also reads, in this pass, which language token the decoder
   scores highest at the prompt's language slot, and reports it as its
   `language`.
3. **Decode** (`asr.decode.cohere_transcribe2.tensor_continuous`). Every
   live row decodes one token per step in one model call: one embedding
   gather, one paged append and attention per layer for self attention, one
   static-attention call per layer in which each row reads its own slot of
   its own length, one output head and one argmax. A finished row times its
   words, publishes its transcript and frees its pages and slot. On CUDA
   the step from the token ids to the logits replays one captured graph
   per padded width (`decode_graph.rs`; 1, 2, 3, 4, 6, 8, 12, 16, 24 or 32
   rows, spare rows writing nothing): keys and values are written by
   device slot, self-attention attends every row in one launch, one pass
   over each row's own context, and cross-attention runs the split decode
   over the slots with row-invariant partitions. A width's first graphed
   step is compared with the standard step; any failure turns the graphs
   off for the process. `IZWI_COHERE_TRANSCRIBE2_DECODE_GRAPHS=0` keeps
   the standard step, and a finished request's diagnostics carry the
   graphs' counters under `decode_graph`.

A row's state is two domains in two groups (`state.rs`): paged
self-attention keys and values in F32, 512 positions a row; and the static
cross-attention slot, F32 on CPU and Metal and BF16 on CUDA, whose
static-attention kernels take 16-bit slots in granules of 32 tokens (a 35 s
window's 438 frames take 448). Queries are cast to the slot's type and the
attention output back to F32.

Decoding is greedy, so a row decodes the same tokens whatever rows share
its step.

Audio longer than 35 s is cut by the shared chunk planner, which aims its
cuts just under the window (`asr_long_form_chunks_fill_invocation_window`),
where the reference splitter cuts. The cut points are the planner's, not the
reference's. Each piece is submitted as a row of its own (chunk rows,
`runtime/asr/chunk_rows.rs`), up to the row width at once, and the pieces'
texts and word times commit in order. A streamed request takes the same
routes: a short one streams a delta per decode step, a long one a committed
piece at a time. With `IZWI_ASR_LONG_FORM_FANOUT=0` the pieces run one after
another as atomic invocations (`PhysicalAsrRoute::CohereTranscribe2`): the
encoder runs once per piece, the decoder's self-attention state is one
invocation-scoped paged cache of 512 positions, and the cross-attention
memory is held for the call.

| Backend | Encoder batch | Decode rows |
|---------|---------------|-------------|
| CPU | 1 | 1 |
| Metal | the engine rows (2) | 2 |
| CUDA | the engine rows (8) of full windows, up to 32 of shorter clips | 64 |

The CPU serves one row (`catalog::asr_encoder_width`): the encoder is nearly
all of the arithmetic and already uses every core, so two rows a pass were
slower than one after another (M1 Pro, 2.0 Nano: a 624 s file in 55 s at two
rows and 43 s at one, which is the atomic route's time; 12 clips four at a
time in 21.6 s against 17.9 s).

A row's decode budget is the model's own (512 positions less the prompt) or
the request's `max_tokens` if smaller, never the pages it holds: pages
arrive a scheduling quantum at a time. A row ends in the step that emits
its budget's last token.

The family also has a lockstep batched route (`transcribe_pieces`), which
the reference tests use.

## Word timestamps

A request for word timestamps (`asr_native_word_timestamps`; both variants
report `supports_native_word_timestamps`) taps two encoder block outputs
while the encoder runs and times the decoded text after the decode:

1. The transcript is split into words as the main tokenizer's normaliser
   writes it (at `▁`; per token for Chinese and Japanese). Each word is
   NFKC-normalised, case-folded and encoded with the alignment tokenizer
   (14,964 pieces and a blank).
2. The CTC head (one linear layer on the output of block
   `word_timestamp_layer`, 8) gives per-frame log-probabilities; a forced
   alignment in f32 with torchaudio's tie-breaks gives each word a frame
   span. When the labels do not fit the frames, the frames are split in two
   once.
3. The boundary head (dilated convolutions with GroupNorm on the output of
   block `word_boundary_layer`: 24, Nano 18) scores each 20 ms step as a
   boundary; a search within 48 steps of each CTC boundary, 0.05 a step from
   it and at least 6 steps a word, places the final times.

Both heads stay F32 on every backend; their inputs are read on the load's
stream gauge. The words go out as `timestamp_words` in the diagnostics,
timed from the piece's start, and the chunk merger places them on the
input's timeline. `force_align` times a given text against up to 35 s of
audio; no route calls it yet.

## Memory

`price_cohere_transcribe2` in `runtime/lifecycle/asr_memory.rs` prices the
published censuses (`tests/fixtures/asr_residency/cohere_transcribe_2_0*.json`).
The catalog figures are the empty-device requirement, rounded up to half a
GiB:

| Backend | 2.0 | 2.0 Nano |
|---------|-----|----------|
| CPU | 9.5 GiB | 3.0 GiB |
| Metal | 5.5 GiB | 2.5 GiB |
| CUDA | 4.5 GiB | 1.5 GiB |

On CUDA the load keeps the encoder's projections as the checkpoint stores
them, in BF16, and multiplies them by activations rounded to BF16 with an
F32 result (`kernels::cuda::bf16_gemm`); the decoder and the heads are
widened to F32. `IZWI_COHERE_TRANSCRIBE2_WEIGHTS=f32` widens everything,
which needs 8.5 and 2.0 GiB. On an L40S BF16 took 2.0 from 8.66 to 4.39 GiB
resident. One binary with BF16 against `f32`, 112 real-speech clips, 64
admitted: 2.0 served 535 against 472 audio-s/s at 32 in flight and 571
against 502 at 64, and 83.0 against 73.3 requests/s on 2 to 8 s cuts; 2.0
Nano 993 against 960 and 1,065 against 1,017.

The rounding is coarser than F32's, so a near-tie token can fall the other
way. On the accuracy set of `docs/dev/SERVING_BENCHMARK.md` (3,299 scored
utterances in eleven groups) it changed 5 of 2.0's transcripts and 15 of
Nano's, and no group's error rate by more than 0.04 points in either
direction. Against the publisher's 28 reference clips on an L40S, F32
matches all 56 transcripts, every padded row and every word time for both
checkpoints. With BF16, 2.0 differs on one English transcript in one mode
(and on that clip's padded row) and times one word of a Mandarin clip
0.24 s early; 2.0 Nano matches every transcript and padded row and places
two words of a Vietnamese clip 0.09 s from the reference. `reference_tests.rs`
holds F32 to zero differences and the default to those counts.

## What is verified

- Unit tests on a synthetic checkpoint: the loader and its census refusal,
  the prompt, cached steps against one pass over the prefix, a padded batch
  against solo rows, the paged route against the lockstep route, the
  regauged stream, F16 weights, long-audio pieces and the request mapping.
- The tensor plan and the memory plan against both published headers.
- On the published 2.0 Nano checkpoint (`reference_tests.rs`, ignored by
  default): the publisher's 28 reference clips in both modes. All 56
  transcripts equal the reference's on CPU, on Metal in F32 and on Metal in
  F16, and padded batches of four equal the solo rows on CPU and Metal.
  Word times for the 55 transcripts that equal the reference runtime's the
  times belong to (1,843 words) are all within one 80 ms encoder frame of
  the reference on CPU and Metal: 1,810 placed times and 1,835 CTC times
  are exact.
- On the published 2.0 checkpoint (sha256 of the weights equal to the
  published object), on Metal in F16: all 56 transcripts equal the
  reference's (16.7 times real time on an M1 Pro), padded batches of four
  equal the solo rows, and the word times of the 54 comparable transcripts
  (1,801 words) are within one frame (1,779 placed and 1,797 CTC times
  exact). Live through a release server on Metal: load within the priced
  residency, a transcript and its word times.
- Live, through a release server on CPU and on Metal (M1 Pro), 2.0 Nano:
  load within the priced residency, the same 56 transcripts through
  `/v1/audio/transcriptions`, language detection, the three refusals
  (`digits`, an unsupported language, conflicting style options),
  `verbose_json`, word timestamps on a clip and across the five chunks of a
  110 s file, that file's transcript, a 0.3 s clip, silence (empty
  transcript), SSE streaming, eight requests four at a time, a durable
  transcription job and unload. About 30 times real time on Metal and 11 on
  the CPU for the reference clips.

- Retained rows, live through a release server on Metal and on CPU (M1
  Pro), 2.0 Nano: the server checks above pass on rows; 56 requests 2, 4, 8
  and 16 at a time give the transcripts of one at a time (Metal: 25 s
  against 34 s; CPU at one row: 12 clips four at a time within 4% of one
  at a time); word times of all 28
  clips through the API are within one frame of the reference (953 words);
  a request with `max_tokens=5` ends at its budget; a 624 s file as chunk
  rows gives the atomic route's transcript exactly (Metal 15.8 s against
  20.0 s, CPU 43.4 s against 43.5 s), on Metal its word times too, and the
  same transcript on both backends; streamed requests run as rows. Decode steps on Metal
  average 1.9 of 2 rows under load. No row waited for pages up to 8
  concurrent requests; at 16 on Metal some wait (`managed_cache_capacity`),
  as Whisper's rows do under the same load.

- Retained rows on an NVIDIA L40S, through the production CUDA image, both
  checkpoints at 32 decode rows with 16-bit cross-attention slots: the
  server checks pass (14 of 14), word times through the API are within one
  frame of the reference (2.0 Nano 953 words, 2.0 942), and no row waited
  for pages. 2.0 Nano: 56 requests 2 to 16 at a time give the transcripts
  of one at a time, and a 624 s file takes 1.7 s (2.0: 3.6 s). 2.0: at 8
  and 16 at a time one clip of 28 sometimes ends "2002" where one at a time
  gives "2002."; the two tokens are 0.0004 apart, and a batched pass rounds
  differently from a solo one on CUDA. Whisper's rows show the same once in
  128 requests under the load below.

  `scripts/bench/run-audio-load.py`, 128 clips of 2 to 30 s sent at once,
  audio seconds per second:

  | Model | One at a time | 8 in flight | 32 | 64 |
  |-------|---------------|-------------|----|----|
  | Cohere Transcribe 2.0 Nano | 222 | 446 | 459 | 461 |
  | Cohere Transcribe 2.0 | 111 | 184 | 190 | 195 |
  | Whisper Large v3 Turbo | 212 | 380 | 390 | 397 |
  | Parakeet TDT 0.6B v3 | 67 | 81 | 91 | 92 |

  That run predates batched prefill and the encoder's TF32 products. With
  both (`IZWI_ASR_PHASE_SYNC=1`, which costs a little), 2.0 Nano / 2.0:

  | In flight | Before | Batched prefill | And TF32 encoder |
  |-----------|--------|-----------------|------------------|
  | 1 | 212 / 108 | 210 / 109 | 220 / 124 |
  | 8 | 421 / 179 | 443 / 187 | 501 / 241 |
  | 32 | 427 / 184 | 526 / 212 | 613 / 279 |

  At 32 in flight decode steps carry 15 rows (4.6 before). The 624 s file
  takes 1.49 s (2.0: 2.81 s). With TF32 the 56 reference transcripts and
  the API word times are unchanged for both checkpoints. Encoder passes
  still carry about one row in a closed loop (rows arrive as others
  finish); eight rows a pass cost 1.4 to 2 times less per row. One at a
  time, decode is over half the time at about 1 ms a step.
- **Decode-step graph on an L40S.** With `IZWI_COHERE_TRANSCRIBE2_DECODE_GRAPHS`
  on (the default) the retained decode step replays one CUDA graph per
  padded width. Before it, the F32 self-attention of a step of several
  rows ran one launch a row a layer. Same runs as above, 2.0 Nano / 2.0:
  232 / 131 audio-s/s one at a time, 610 / 293 at 8 and 842 / 377 at 32;
  the 624 s file takes 1.11 s / 2.03 s. Eight widths (1 to 16) captured,
  verified and replayed with no fallback; each capture grew the graph pool
  32 MiB. Requests 2, 4, 8 and 16 at a time return each clip's solo text
  for both checkpoints, the 14 end-to-end checks pass and the API word
  times match the references (953 and 942 words). Graphed cross-attention
  runs the split decode where the standard step runs flash attention, both
  over the same BF16 slots. One of 2.0's 28 clips then differs from its
  reference one at a time: a Japanese clip
  (`ja_jp-1744__row_000641`) drops one comma, at a token whose greedy
  margin is 0.0013 with the graphs off and 0.0002 with them on. With the
  graphs off all 28 match one at a time, and that clip is the one that
  differed under concurrency before the graphs. 2.0 Nano matches all 28. One at a time a step still takes
  about 0.9 ms: what is left is the token pick and its readback, and the
  scheduler, a step.
- **Decode quanta on an L40S.** `IZWI_COHERE_TRANSCRIBE2_DECODE_QUANTUM`
  lets a row run several decode steps in one engine step while no request
  waits (the rows that still have steps step together; the transcripts are
  the same at any value, and Metal passes the end-to-end and concurrency
  checks at 4). A request that arrives during a quantum waits it out. 2.0
  Nano / 2.0, audio-s/s at 1, 8 and 32 in flight: quantum 1, 236 / 131,
  621 / 293 and 851 / 380; quantum 4, 258 / 138, 412 / 206 and 736 / 347;
  quantum 8, 262 / 140, 408 / 197 and 658 / 350. The 624 s file takes
  twice as long at 8. So the default is one step on every backend.
- **The encoder on an L40S.** A pass over a 26 s row takes 12.5 ms (2.0
  Nano) and 40 ms (2.0); eight rows take 62 ms and 213 ms. The two
  feed-forward layers of a block are 34% of a 2.0 Nano pass and 48% of a
  2.0 pass, attention 29% and 27%, the convolution module 18% and 17%,
  the subsampling 10% and 4%. The depthwise conv2d kernel took the
  subsampling's depthwise stages from 2.8 ms to 0.45 ms for one row and
  from 29 ms to 4.3 ms for eight, bit for bit. Through the server, 2.0
  Nano / 2.0: 241 / 133 audio-s/s one at a time, 648 / 298 at 8 and
  932 / 396 at 32; the 624 s file takes 1.03 s / 2.00 s. The transcripts,
  the concurrency checks, the word times and the end-to-end checks are as
  with the decode graph (2.0's one comma included). The host spends over
  half of a pass issuing the blocks' operations, but that time overlaps
  the device's work: the blocks replayed as one captured graph finish in
  9.1 ms against 10.6 ms for one 2.0 Nano row, 45.3 against 47.0 ms for
  eight, and 195 against 198 ms for eight 2.0 rows. So the encoder has no
  graph. (That pass ran its products in TF32 and every step between them
  in a launch of its own; the next item replaced it.)
- **The fused encoder on an L40S.** The products of a BF16 pass run near the
  device's peak (184 to 192 TFLOPS on 2,600 rows). The rest of a pass was
  memory traffic: between two products the rows were read and written five
  to ten times (bias, residual add, norm, gate, convolution, rounding), the
  attention scores were F32 GEMMs, and the stem wrote its first
  convolution's 256 channels in full. `encoder/fused.rs` runs each such
  stretch as one launch (`kernels::cuda::conformer_step`, whose values are
  the separate launches' bit for bit but for the order the stem's first
  convolution sums its nine taps) and attends through FlashAttention on BF16
  heads, a recording's padding in a span of its own. 2.0, ms a pass, before
  and after: one 5 s row 17.4 and 11.4, one 26 s row 27.9 and 16.9, eight
  5 s rows 34.3 and 18.6, eight 26 s rows 159.2 and 83.6. On the accuracy
  set 10 of 2.0's 3,299 transcripts and 13 of Nano's changed, and no
  group's error rate by more than 0.07 points in either direction. Through
  the server (two rounds of each build in turn, 8 vCPU), before and after:
  a 49 minute MP3 5.9 s and 4.8 s, four at once 21.4 s and 17.9 s; 5 s
  clips 78 and 86 audio-s/s one at a time, 172 and 218 at 8, 365 and 440 at
  32; 3 to 35 s clips 98 and 103, 297 and 351, 544 and 660. The kernels
  check themselves at load;
  `IZWI_COHERE_TRANSCRIBE2_FUSED_ENCODER=0` keeps the separate launches.
  Writing the products in BF16 too made a pass another 6 to 10% shorter but
  no request faster, and its rounding is coarser, so it was left out.
- **Metal and CPU on an M1 Pro, 2.0 Nano.** A 26 s row on Metal spent
  430 ms in the encoder and 316 ms in its 98 decode steps. Of the encoder
  pass the two depthwise stages of the subsampling took 165 ms and the
  stem convolution 59 ms: Candle has no depthwise convolution on Metal and
  lowers the stem to im2col and a GEMM. With the family's Metal kernels
  (`metal_kernels.rs`, `IZWI_COHERE_TRANSCRIBE2_METAL_CONV`; the depthwise
  ones give the compositions' bits) the pass takes 194 ms. Through a
  release server, before and after: a 5 s clip 0.18 s and 0.12 s, a 30 s
  clip 0.93 s and 0.60 s, eight 30 s clips four at a time 42 and 74
  audio-s/s, the 624 s file 16.7 s and 9.9 s. Fused attention in the
  encoder was measured and left out (422 ms against 430 ms, in F16). A
  decode step on Metal is about 105 launches at 30 microseconds each.
  On the CPU a decode step spent two thirds of its time in one-row SGEMM
  calls; the decoder's step layers and head now run a few rows as threaded
  dot products (`Dense::for_decode_steps`, `IZWI_CPU_ROWS_LINEAR`). Through
  a release server, before and after: a 5 s clip 0.43 s and 0.30 s, a 30 s
  clip 2.19 s and 1.62 s, the 624 s file 44.4 s and 33.3 s. With both
  changes the 56 reference transcripts, the padded batches and the word
  times are as before on both backends (the same counts of exact times),
  and the live server checks pass (14 end-to-end checks, requests 2 to 16
  at a time against one at a time, 953 API word times). The CPU encoder is
  now 60% of a request: its time is spread over the GEMMs, the activation
  and bias passes and the depthwise compositions.
- **Final L40S matrix** (production image, no phase sync, closed loop,
  two runs a point within 3%; audio-s/s). Text only, short clips (2 to
  30 s) at 1, 16, 32 and 64 in flight, 30 s clips at 32, a 624 s file one
  and four at a time: 2.0 Nano 248, 792, 933, 997, 1,348, 592 and 896; 2.0
  138, 346, 388, 418, 573, 306 and 402. With word timestamps: 2.0 Nano
  232, 681, 769, 806, 1,106, 544 and 772; 2.0 133, 319, 355, 379, 518, 292
  and 369. In the same session Whisper Large v3 Turbo gave 238, 385, 387,
  391, 587, 337 and 431 text only and 177, 243, 245, 249, 315, 216 and 253
  with word timestamps; Rumble-2-Flash 200, 896, 1,064, 1,277, 1,146, 475
  and 709, and 128, 381, 419, 445, 424, 251 and 321. Every request
  completed. The GPU is 92% busy under 2.0 at load and 78 to 80% under
  2.0 Nano. The first pass found the encoder queue's 10 s buckets letting
  a batch exceed the stage's padding budget (5 requests of 128 refused at
  64 in flight); the buckets are a power of two of mel frames since.

- **L40S service pass of 2026-12-20** (2.0, production image, 64 admitted,
  112 real-speech requests of 3 to 35 s, the tracked benchmark of
  `docs/dev/SERVING_BENCHMARK.md`, against v0.2.1): 32 in flight 387 to
  479 audio-s/s, 64 in flight 421 to 513, the same clips cut to 5 s 49.9
  to 83.1 requests/s, one at a time unchanged at 95; at 24 requests/s
  offered p50 falls from 4.2 to 0.85 s. Requests per encoder pass at 32
  in flight rose from 1.5 to about 4. The three reference tests pass on
  CUDA with the default weights (56 of 56 transcripts) and, as recorded
  under Memory, not with `bf16`. With phase sync at 32 in flight the
  encoder takes 2.02 s and the decode 1.42 s of 3.99 s of wall time.

- On an NVIDIA L40S (sm_89, F32 weights), both checkpoints: all 56
  transcripts equal the reference's (2.0 Nano 199 times real time, 2.0 91
  times, one clip at a time), padded batches of four equal the solo rows,
  and the word times are within one frame with the same counts as above
  (Nano 1,810 placed and 1,835 CTC times exact of 1,843; 2.0 1,779 and
  1,797 of 1,801). Live through the production CUDA image: the same server
  checks as on Metal pass for both models, and word times stay monotonic
  across the five chunks of the 110 s file. The observed weight residency
  equals the priced one (2.0: 8.06 GiB). The driver's memory pool holds
  more than that after a load (2.0: 10.4 GiB, Nano: 2.3 GiB), because it
  keeps the pages the BF16-to-F32 conversion freed; later requests reuse
  them, and an unload returns them.

Not verified: the 2.0 checkpoint on a CPU (its F32 form needs 9.5 GiB; the
16 GB development Mac swapped and the run was stopped), and `force_align`
against the model card's examples.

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
| `linear.rs`, `precision.rs`, `gauge.rs` | Dense layers in F32 or F16, the per-backend choice, the stream gauge |
| `prompt.rs`, `tokenizer.rs` | The six-token prompt, languages, token ids, the word splitter |
| `heads.rs`, `alignment.rs` | The CTC and boundary heads; forced alignment and boundary placement |
| `model.rs` | Load, batched encode, greedy decode, the lockstep and paged routes |
| `state.rs` | The invocation state a load publishes |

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
| CUDA | F32 | F32 |

`IZWI_COHERE_TRANSCRIBE2_WEIGHTS` (`f32` or `f16`) overrides the choice.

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

One request is one atomic invocation (`PhysicalAsrRoute::CohereTranscribe2`).
The encoder runs once; the decoder's self-attention keys and values live in
one invocation-scoped paged cache of 512 positions that the lifecycle owns;
the cross-attention keys and values are computed from the encoder output
once and held for the call. Decoding is greedy.

Audio longer than 35 s is cut by the shared chunk planner, which aims its
cuts just under the window (`asr_long_form_chunks_fill_invocation_window`),
where the reference splitter cuts. The cut points are the planner's, not the
reference's.

The family also has a lockstep batched route (`transcribe_pieces`): rows are
padded to the longest, padded frames are masked and re-zeroed, and a padded
batch gives each row's solo transcript. The engine does not use it yet.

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
| CUDA | 8.5 GiB | 2.0 GiB |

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

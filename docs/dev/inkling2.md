# Inkling 2

izwi serves Thinking Machines' Inkling 2 Mini as a text chat model on the
CPU, Metal and CUDA. It is its own model family (`inkling2`): a looped
sparse-expert decoder whose expert weights are published quantized and stay
packed in memory. It imports no other family;
`the_family_imports_no_other_architecture` holds that line.

User-facing behaviour is in the [models guide](../user/models/index.md) and
the [chat guide](../user/features/chat.md).

| Variant | Files | Family |
| --- | --- | --- |
| `Inkling-2-Mini` | one 19.5 GB weight file (NVFP4 and MXFP8 experts, BF16 dense tensors) | `Inkling2Chat` |

## Pinned checkpoint

| Repository | Revision | Licence |
| --- | --- | --- |
| `thinkingmachines/Inkling-2-Mini` | `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` | Apache-2.0 |

`tests/fixtures/inkling2/` holds the published configs, the chat template
and the census of all 1,298 tensors of both safetensors files, read from
their headers over HTTP range requests
(`scripts/fixtures/fetch_inkling2_slices.py`). The downloader fetches the
weight file at its exact size and the configs. `mtp.safetensors` (the
multi-token-prediction head) is not fetched: nothing loads it.

## The model

The reference is `models/inkling2_loop` in Hugging Face Transformers.

- **Loop.** 24 layers of weights. Layers 6 to 17 run three times with the
  same weights, so a token passes through 48 layer applications. Passes
  after the first restart from the state before the loop and read
  "messages" from the previous pass through learned queries and low-rank
  tanh gates. Every pass has its own keys, values and convolution state.
- **Depth residual.** There is no plain residual stream. Layers are grouped
  in blocks of six; the input of each attention and each MLP is an attention
  over the block inputs so far with a learned query. This is per position:
  nothing is carried across tokens.
- **Attention.** 24 heads over 8 key/value heads. Layers 5, 11, 17 and 23
  attend to everything; the other 20 see a 1,024-token window. There is no
  rotary embedding: each query adds a bias computed from its own hidden
  state and a trained bank of bias-by-distance profiles, and a sink logit
  that only absorbs probability. Queries and keys are L2-clipped, values are
  RMS-normalised, and the output is gated by a sigmoid of the layer input.
- **Short convolutions.** Keys, values, the attention output and the MLP
  output each pass a four-tap causal depthwise convolution. On the
  full-attention layers the key and value taps are static weights plus
  per-token weights.
- **Experts.** 128 experts, 8 per token. Scores are sigmoids; the choice
  adds a bias, the weights do not. The activation is a soft-capped SwiGLU.

## Modules

| Module | What it holds |
| --- | --- |
| `config` | `config.json` and the derived geometry; settings the trunk has no code for fail the load |
| `checkpoint` | the memory-mapped weight file; its census is derived from the config and equals the published header |
| `quant` | NVFP4 and MXFP8, decoded and multiplied straight from the packed bytes |
| `experts` | routing and the expert feed-forward on the host |
| `trunk` | the trunk composed from plain tensor operations; runs on its own dense state or on engine state through `Inkling2Context` |
| `state` | the engine state contract: 48 paged attention layers (40 windowed) and a ring of the four convolutions' last three inputs per layer application |
| `chat` | the served model: prefill spans, decode steps, rollback, replay |
| `prompt`, `reply` | the chat template by hand, and the model's reply messages as the text the server reads |
| `memory` | the footprint from the header, for load admission |

### Checkpoint conventions

Each has a test, and breaking each fails the parity test:

- `experts.w13_weight` rows interleave gate and up (`gate0, up0, gate1, …`).
- NVFP4 packs two 4-bit codes per byte, the even element in the low nibble,
  with one FP8 scale per 16 values and one `amax / outer_scale_denominator`
  factor per expert. MXFP8 has one power-of-two scale per 32 values.
- `attn_res.attn_queries.{i}` belongs to layer `i + 1`.
- The two `middle_cycle_cross_pass_*` tensors hold (query, mlp) and (key,
  value) message queries; messages are used as query, key, value, mlp.
- `unembed.weight` is padded to the embedding's rows; 200,058 are used.
- `k_sconv.static_w` is indexed by backward distance.

## What a loaded model holds

| Part | CPU | Metal | CUDA |
| --- | --- | --- | --- |
| Experts, as stored (14.6 GiB) | mapped file | mapped file | device, uploaded as stored (the mapped file if they run on the host) |
| Dense text tensors, F32 (6.0 GiB) | host | device (3.0 GiB with F16 projections on request) | device (3.0 GiB with BF16 projections on request) |
| Vision tower, F32 (1.2 GiB) | host | device (0.6 GiB with F16) | device (0.6 GiB with BF16) |
| Routers, F32 | host | host | host, and a device copy with the experts |
| Keys and values | F32 | F16 | BF16 |

F16 keys and values on Metal move the tiny random fixture's logits by about
0.1 (it routes experts on near-ties, so its greedy tokens then differ). That
has not been measured on the real checkpoint; `state::kv_dtype` is the one
place to change if it matters there.

Load admission prices this from the checkpoint header before a weight is
read (`runtime/lifecycle/inkling2_memory.rs`). Each token a conversation
holds costs keys and values in all 48 layer applications (192 KiB in BF16),
so the served context is capped at 32,768 tokens
(`chat::DEFAULT_MAX_CONTEXT_TOKENS`); the checkpoint's own limit is 1M.

## Serving path today

The served path is the composed trunk on every backend:

- activations are F32;
- attention is composed from tensor operations over the context gathered
  from the paged cache (`KvArena::gather_context`), because the paged
  attention kernels take no additive bias or sink;
- on the CPU and Metal the experts run on the host from the mapped file
  (on Metal that costs one device-to-host read and one upload per layer
  application);
- on CUDA the experts run on the device (`kernels::moe_packed`): the packed
  bytes are uploaded as stored, routing and the expert products stay on the
  GPU, and the expert ids never reach the host. The load compares that path
  with the host path on one layer of each format and falls back to the host
  when they differ by more than 1e-3 relative. `IZWI_INKLING2_MOE_BACKEND`
  (`auto`, `host`, `device`) overrides the choice; the loaded-model
  diagnostics report the backend, the reason and the check's error. The
  CUDA kernels route each token in one warp, group the routed pairs by
  expert on the device, and give each output channel of an expert one warp
  that holds its chunks of the weight row in registers and applies them to
  the expert's pairs, staged in shared memory a tile at a time; a pair's
  sums depend on nothing else in the call;
- on Metal the same kernels exist (ported one for one, fast math off) and
  `IZWI_INKLING2_MOE_BACKEND=device` selects them, with the same load-time
  check. They are not the default there: the upload is a second copy of the
  14.6 GiB of experts in unified memory beside the mapped file, and one
  layer's experts take about 4 ms for one token at the published geometry
  on an M-series GPU (measured in a debug build), which has not been
  compared with the host path on the real model;
- on CUDA, with the experts on the device, a decode step replays its pure
  stages as CUDA graphs (`kernels::cuda::stretch_graphs`): two per layer
  application (before and after the attention core) and the final read, 97
  for the published model. Each graph is warmed, captured, checked bit for
  bit against the eager stage twice, then replayed; any failure turns the
  graphs off for the process. The attention core of every layer application
  stays eager, because it builds per-step index and mask tensors on the host
  and its shapes grow with the context. `IZWI_INKLING2_DECODE_GRAPHS=off`
  (or `IZWI_CUDA_DECODE_GRAPHS=off`) runs the stages eagerly; the diagnostics
  report warm-ups, captures, verifications and replays. Prefill is eager;
- rows of a continuous batch run in one pass where the fused attention
  kernel serves them (see Batched decode rows), else one after another.

On CUDA the trunk's row operations run as one kernel each
(`kernels::inkling2_rows`): the RMS norms, the L2 clips (the query clip also
applies its per-head scale and the position scale and writes the queries
head-major), the static and dynamic short convolutions (which also write
the extended input the next history is cut from), the depth-residual reads,
the loop's message gates (up to 16 rows; longer spans keep the matrix
products) and the relative-bias profiles. A row's arithmetic does not depend
on the other rows of the call. Each kernel has a CUDA test against the
composed form, which runs on the CPU and Metal and when
`IZWI_INKLING2_FUSED_ROWS=off`; the diagnostics report `row_kernels`.

## Whole-step CUDA graphs

`decode_graph.rs` captures a whole decode step (one token of each of up to
64 rows, from the token embeddings to the logits) per padded width and
replays it on CUDA with the experts on the device, the fused attention, and
no drafter (on by default; `IZWI_INKLING2_STEP_GRAPHS=off` turns them off). The body is the batched
decode with every per-step value on the device: per cache a U32 step buffer
holds each row's flat key/value slot and the block table the fused kernel
reads; keys and values are written by device slot; the token ids, the log
scale of the rows' positions and every application's convolution histories
(stacked over the rows) are inputs, the next histories outputs beside the
logits. Each width's first step is checked against the standard batched
decode (`decode_step::logits_agree`), and the shared graph cache checks a
capture bit for bit against the eager body on its first two steps; any
failure turns the graphs off for the process. Where they run, a step
replaces the one-row stretch graphs.

They are on by default on CUDA. On an H100 with the published weights every
width a serving run reached (1 to 8 rows) passed its check, and they batch
the rows of a step, which the one-row stretch graphs did not: 30 tok/s at 8
streams against 12.7. The same body run eagerly on Metal (no capture)
decodes the tokens the standard batched decode gives
(`graphed_steps_decode_what_the_standard_batch_decodes_on_metal`). Inkling 2
decodes up to 32 rows a step on CUDA (`certified_decode_width`). Load
admission prices the graphs' device memory (1.25 GiB: every padded width up
to 32 rows retains about 8.5 MB a row, plus the pool).

## Attention core

`kernels::paged_bias_sink` attends over the paged arena with the position
bias and the sink in one kernel (host reference, Metal, CUDA), so a decode
step neither gathers the context into dense tensors nor uploads host-built
masks. The model uses it for decode steps and spans of up to 16 tokens on
Metal and CUDA, after a load-time check against the host reference
(`IZWI_INKLING2_FUSED_ATTENTION`: `auto`, `on`, `off`; the diagnostics
report which core runs and why). Wider prefill spans are composed from
gathered keys and values as before (on an H100 the kernel over a 232-token
span took 6 ms a call, and a 2,068-token prompt's first token came after
5.2 s against 4.1 s composed), and the CPU composes by default.

On CUDA a row that sees more than 64 keys splits them into ranges of
distances (at least 64 keys each, at most 64 ranges, `split_keys`), each
range in its own block, and a second kernel folds the ranges in order after
the sink; `reference_split` is that arithmetic on the host, which the CUDA
emulator matches bit for bit. Rows of up to 64 keys, and Metal, keep the one
pass of `reference`.

Measured on an M1 Pro at the published geometry (24 heads over 8, F16 keys,
one layer application, milliseconds per call with 48 calls queued):

| Context, queries | Composed | Fused |
| --- | --- | --- |
| 1,024, 1 (window) | 11.1 | 0.48 |
| 8,192, 1 (full) | 89.5 | 2.9 |
| 1,024, 16 | 13.7 | 4.2 |
| 8,192, 16 (full) | 113.9 | 46.5 |
| 1,024, 64 | 22.7 | 20.6 |
| 1,024, 256 | 64.9 | 86.8 |

The fused kernel and the composed form agree to 8e-7 on Metal, and in the
served model give the same tokens (`fused_attention_serves_what_composed_attention_does`).
On CUDA the kernel is type-checked and host-emulated only.

## Batched decode rows

Where the fused attention kernel serves decode steps, a continuous batch runs
its rows in one pass (`Inkling2ChatModel::batches_rows`): the rows' tokens
go through every projection, convolution and expert product together (each
row's convolution histories stacked), and one kernel call per layer
application attends every row over its own pages
(`PhysicalPagedKvCache::write_and_attend_biased_rows`). Either every row
advances or none does. Each row decodes the tokens it decodes alone (tested
on the CPU and Metal), and on the tiny model on Metal a step of eight rows
takes 217 ms in one pass against 1,309 ms one after another. Where CUDA step
graphs run (one row wide), and where attention is composed (the CPU by
default), rows still run one after another.

## Speculative decoding

`mtp.safetensors` is a block drafter, not a next-token head: three dense
layers that read four of the trunk's states per committed position (the
inputs of layer applications 5, 23 and 41 and the final-norm output), take
the pending token and seven mask rows as one block, and a small recurrent
head that turns the block into seven proposals. No reference implementation
is published; `drafter.rs` follows the serving engines that run it, which
agree with one another, and is checked against a torch implementation of
them on a tiny drafter (`tests/fixtures/inkling2_drafter_golden`).

With `IZWI_INKLING2_DRAFTER=on` and the file in the model directory (it is
not part of the default download: fetch `mtp.safetensors` from the pinned
revision into the model directory), the model:

- keeps the drafter's keys and values of every committed position as three
  more paged layers of the main state domain, written from the taps of each
  span, so the engine accounts, shares and releases them with the rest;
- asks for decode quanta of eight tokens. A round drafts up to seven tokens,
  runs the pending token and the proposals in one span, and then the
  sequence's own sampler picks each next token from those logits in turn.
  The round keeps going while its pick equals the proposal at that position;
  the first pick that differs, or the token after the last proposal, becomes
  the pending token. Every emitted token is the sampler's own pick, in the
  same order and from the same random stream, so a reply is the one
  one-token decoding gives (up to the summation order of a wider span), with
  greedy and sampled decoding alike, grammars and log probabilities
  included;
- keeps the caches and convolution histories at the last kept position
  (`Inkling2PassRecord::conv_after`, `Inkling2Caches::commit_prefix`).

Tested on the CPU and Metal with the tiny model and drafter: rounds emit the
tokens one-token steps emit (greedy and seeded sampling), and proposals a
test chooses are kept exactly up to the first disagreement. On an H100 with
the published weights and drafter, greedy rounds kept 1.1 to 2.2 of the 7
drafted tokens, and one stream decoded no faster than without the drafter
(23.2 against 23.5 ms a token): a round's verify span and seven drafter
steps cost about what the kept tokens save. With the drafter the
whole-step graphs are off, so the rows of a continuous batch decode one
after another (4 streams: 37 against 67 tok/s). It stays a request. The
diagnostics report rounds, proposals and proposals kept. Load admission prices the drafter's weights (F32,
1.3 GiB as published) when it is served.

## Dense weights in 16 bits

`precision.rs` decides the dtype of the large matrices (embedding,
unembedding, attention projections, the vision tower's linears) and holds
the one product they go through. They are BF16 on CUDA and F32 elsewhere
by default; `IZWI_INKLING2_DENSE_DTYPE` picks:

- `f16` on Metal: the weights are converted at load (checked per tensor; one
  that does not fit stays F32), activations and accumulation stay F32
  through the mixed-dtype mat-vec kernel, and the numbers equal the F32
  path's up to summation order (logits within 1.4e-3 on the fixture, the
  same as F32 against the reference). Dense memory halves and a decode
  step's products are faster (97 against 166 microseconds for a layer
  projection on an M1 Pro). It is not the default because a prefill span
  wider than 16 rows widens each weight for the call, which makes that
  product about a quarter slower than with F32 weights; end-to-end prefill
  time on the real model has not been measured.
- `bf16` on CUDA, the default there (`auto`): the stored bytes are uploaded
  as they are and each projection rounds its activations to BF16, the
  reference's own arithmetic. On the random fixture it flips expert routing
  and moves logits by whole units; on the published weights (H100, 16
  greedy replies of 256 tokens) it left 7 replies identical to F32 and the
  others parting after 75 to 740 characters, as much as reordering the
  trunk's row sums did (8 identical, parting after 138 to 972). It halves
  the dense bytes a token reads and holds (3.6 against 7.2 GiB).
  `IZWI_INKLING2_DENSE_DTYPE=f32` keeps F32.

Load admission prices the dense tensors at the dtype they will be held in.

## Releasing window pages

Forty of the 48 layer applications look back 1,024 tokens. When prefix
sharing is off, their keys and values are a state domain of their own
(`INKLING2_WINDOWED_STATE_DOMAIN`), all with one window, and the engine
releases that domain's pages once no query can reach them. A long
conversation then holds whole-history keys and values only for the eight
full-attention applications: about a sixth of the 192 KiB a token costs in
BF16 beyond the window. The model takes two caches (`state::Inkling2Caches`)
and routes each application to its cache; the engine passes the second one
where it passes another family's second domain.

Prefix sharing and page release do not combine. The engine shares snapshot
prefixes only for a contract with one paged domain, and frees window pages
only for a domain whose layers share one window. So the contract has one
shape or the other, chosen at load: prefix sharing where the catalog engages
it (CPU, Metal) or the operator forces it, page release otherwise (CUDA by
default, and anywhere with `enable_prefix_caching` off and catalog
selection off). Load-time arena sizing is not window-aware yet, so the gain
is pages left for other sequences, not a smaller arena.

## Prefix sharing

With prefix sharing on, the keys and values publish their committed pages
and the convolution ring a snapshot at each page. A prompt declares its
history boundary at the start of its last message (`history_boundary`): the
conversation's next turn renders everything before it again, so it attaches
those pages and the ring's snapshot instead of prefilling them. A forced
tool call or a JSON reply ends the prompt in a message the next turn does
not have, which is why the boundary is before the last message and not at
the prompt's end. A prompt with images shares nothing: two images' slots are
the same tokens.

It engages by the catalog's prefix-reuse cell: on the CPU and Metal, where
the attach test ran (an attached prefix prefills and decodes exactly as a
fresh run; on the CPU also through the runtime, where a second turn attaches
the first and replies as it does without sharing), and declared but off on
CUDA until the test runs on a GPU. `enable_prefix_caching` forces it on.

## Image input

`vision.rs` follows transformers' `Inkling2ImageProcessor` and
`Inkling2VisionModel`.

- An image is used at its own resolution: one image token per 40 x 40 pixels,
  rounded up per side. Transparency is composited over a checkerboard, and the
  bottom and right are padded to whole cells with a value just below black.
- The tower (23 layers, width 1024) embeds 20-pixel patches, adds a learned
  32 x 32 position grid resampled bilinearly to the image's patch grid, rotates
  queries and keys by patch row and column, and projects each cell's 2 x 2
  patches to one language-model embedding. Images are encoded one at a time;
  attention heads are taken a few at a time so the scores of a large image
  stay within 256 MiB.
- The prompt writes each image as its own message (`role`,
  `<|content_image|>`, one `<|unused_200054|>` slot per image token,
  `<|end_message|>`). The image's embeddings replace the slots' token
  embeddings after the embedding norm.
- The server marks an image's place in a message's text with
  `CHAT_IMAGE_PLACEHOLDER`; the prompt renderer splits user and tool messages
  on it. Fetching and decoding (data URL, guarded public URL, a file under
  `IZWI_MEDIA_LOCAL_ROOT`) is `models/shared/media`, shared with Qwen3.5.
- A prompt with images travels as a prepared artifact
  (`NativeChatPreparedPrompt::Inkling2`): its tokens and the image features on
  the host. The decode state keeps the features, so prefill in spans and a
  replay after suspension put them back in the same slots.

Two limits are this server's, not the model's: a request carries at most 4
images, and an image that would take more than 1,600 image tokens
(1,600 x 1,600 pixels) is scaled down, keeping its shape, until it fits. The
reference never resizes; the tower's attention is quadratic in the patch
count. The tower is loaded with the model in F32 (1.2 GiB as published) and
is part of the load's admission figures.

## Chat surface

- The prompt (`prompt.rs`) is compared byte for byte with conversations
  rendered by the published template (`template_cases.json`, written by
  `scripts/fixtures/generate_inkling2_template_goldens.py`).
- Thinking effort: `Xhigh`, `Medium` and `Low` map to 0.99, 0.7 and 0.2;
  thinking switched off is effort 0; unset is the template's 0.9.
- The model answers in messages (thinking, text, tool calls). `reply.rs`
  writes thinking as a `<think>` block and each call as a Hermes
  `<tool_call>` block, which the server already parses.
- Sampling defaults to the request's own settings; the published
  `generation_config.json` samples at temperature 1.0.
- Tool calls are constrained on the model's own tokens
  (`ToolCallSyntax::InklingMessage` in the catalog): the grammar starts at
  `<|content_invoke_tool_json|>` and describes `{"name":"NAME","args":{...}}`
  with each tool's `parameters` schema. A named `tool_choice` starts the
  sampler inside the arguments the prompt opened. With `required` the prompt
  cannot open the call (the header names the function before the opener), so
  the reply is held to a call and the body of the call the model opens to its
  schema.
- `response_format: json_object`: the prompt opens the model's text message
  with thinking off and the sampler holds it to one JSON object, then lets
  only the message and the turn end. The shared JSON state machine is not
  used here; it would constrain the message headers as well.

## Performance on CUDA

Measured on an H100 80GB with the published weights, served by `izwi-server`
with default settings, the benchmark client on the same machine (greedy,
256 words in and 128 tokens out unless noted; `scripts/bench/run-serving-benchmark.py`):

| | Before (40caf6e4f) | Now |
| --- | --- | --- |
| One stream, time per output token | 76.6 ms | 21.0 ms |
| One stream, first token | 2.0 s | 0.42 s |
| 4 / 8 / 16 / 32 streams, output tok/s | 12.6 at every count | 72.5 / 88.5 / 97.1 / 96.7 |
| 2,068-token prompt, first token (1 / 4 at once) | 15.0 / 59.7 s | 3.3 / 13.3 s |
| 8,224-token prompt, first token / time per token | 60.5 s / 102 ms | 14.4 s / 24.0 ms |
| 16,437-token prompt, first token / time per token | not run | 31.6 s / 25.8 ms |

What changed, in order of effect: the whole-step graphs batch a step's rows
(before, rows decoded one after another); the expert kernels route in one
warp per token and read each weight row once per expert and tile of pairs;
the trunk's norms, clips, convolutions, depth reads, message gates and
bias profiles run as one kernel each (about 3,000 launches a token instead
of 12,000); long attention contexts split across blocks; dense weights are
BF16; up to 32 rows a step.

A one-stream decode token takes about 17 ms of GPU time: the expert kernels
5.1 ms (they read their weights at about a tenth of the H100's bandwidth,
limited by the latency of short blocks), the dense products 3.2 ms, the
attention 1.5 ms, the message gates 1.9 ms, the depth reads 1.1 ms. The
expert kernels are 62% of an 8-row step and 79% of prefill, so throughput
past 16 streams and prefill speed wait on a tiled (tensor-core) expert
kernel. About 4 ms a token goes to the host between graph replays.

## Verification

| What | Where | Status |
| --- | --- | --- |
| Census equals the published header | CPU test | passes |
| Published expert rows decode bit for bit | CPU test, `real_slices.safetensors` | passes |
| Trunk activations and logits against the reference fixture, in one span and token by token | CPU test | passes |
| Serving on the paged cache: prefill logits, greedy decode, rollback, replay | CPU test | passes |
| Load, chat alone and concurrently, unload through the runtime | CPU test, synthetic checkpoint | passes |
| Prompt against the published template | CPU test | passes |
| Trunk on the Metal device; serving on a Metal cache with F32 keys (logit error 1.4e-4, greedy tokens equal) and with F16 keys as served (logit error 0.10 on the random fixture) | Metal tests, M-series Mac | passes |
| The reference fixture against Transformers itself, every layer application and the logits | `generate_inkling2_golden.py --check-transformers`, Transformers 5.24.1 | passes: F64 logits within 1e-12 |
| Image cells, vision features and the logits of a prompt with two images against the reference fixture; prefill in spans that cut an image; replay with images | CPU test | passes |
| An image chat through the runtime: PNG data URLs, two requests at once, failures that leave the model serving | CPU test, synthetic checkpoint | passes |
| Prefix sharing: an attached prefix against a fresh run (CPU, and Metal with F16 keys), and a second turn through the runtime | CPU and Metal tests | passes |
| The split layout: same logits and tokens as one cache, and on a windowed view that has released its early pages; through the runtime, replies equal the single-domain run's | CPU test | passes |
| Tool calls and JSON replies held to their grammar on random weights | CPU test | passes |
| A separate worker process serving the synthetic checkpoint over HTTP and through the gateway | CPU process test | passes |
| Real checkpoint, served | H100 80GB, CUDA | passes: device-expert load check 4.7e-7, fused attention check 2.7e-7, whole-step graphs checked at every width 1 to 32, coherent replies |
| Device experts inside the served model, on the kernels' CPU reference: load check, logits, greedy tokens equal to the host path | CPU test | passes |
| The Metal expert kernels against the CPU reference (ids equal, outputs within 3e-7 relative, a token's result bit-identical alone and in a batch), and inside the served model with the load check | Metal tests, M-series Mac | passes |
| The CUDA expert kernels' source, run on the host (blocks as threads with emulated shuffles and atomics) against an independent evaluation; tokens alone equal tokens in a batch; out-of-range ids left out | `scripts/cuda-host-emulation/moe_packed.cpp` | passes |
| The CUDA attention kernel with split contexts against `reference_split`, bit for bit | `scripts/cuda-host-emulation/paged_bias_sink.cpp` with the Rust cases | passes |
| CUDA build type check with a stand-in `nvcc` | this Mac | passes |
| CUDA kernel tests: expert kernels against the CPU reference and batch invariance; row kernels against the composed form; attention against the eager form | H100 80GB | passes |
| Replies with the row kernels and with BF16 dense against F32 composed (16 greedy prompts) | H100 80GB | rounding-level: 5 to 8 of 16 identical, the rest parting after 75 to 972 characters |

The reference fixture (`tests/fixtures/inkling2_golden`) is a tiny random
model in the published layout whose activations come from a plain-PyTorch
transcription of the Transformers forward pass. The transcription was checked
against Transformers 5.24.1 on that checkpoint: run in F64 the two agree to
1e-12 on the logits and 6e-11 on every layer application. In F32 they differ
by 2e-3 on the logits, which is rounding that the tiny random model amplifies
(Transformers' own F32 run is 1e-3 from its F64 one). Transformers takes the
full-attention layers from `layer_types`, so the fixture's config carries it
next to `local_layer_ids`; without it every sixth layer is a full one, as
published.

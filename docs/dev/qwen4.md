# Qwen4

izwi serves Qwen's Qwen4 35B-A3B as a chat model that reads text and images. It is its own model
family (`qwen4`, `ModelFamily::Qwen4Chat`) and imports no other family;
`the_family_imports_no_other_architecture` holds that line.

User-facing behaviour is in the [models guide](../user/models/index.md) and
the [chat guide](../user/features/chat.md).

| Variant | Files | Family |
| --- | --- | --- |
| `Qwen4-35B-A3B-FP8` | 33 safetensors shards, 56.05 GiB (FP8 routed experts and n-gram table with F32 128x128 block scales, BF16 elsewhere) | `Qwen4Chat` |

## Pinned checkpoint

| Repository | Revision | Licence |
| --- | --- | --- |
| `Qwen/Qwen4-35B-A3B-FP8` | `4d35041fcd017a5608bd83bb65388757919d029c` | Apache-2.0 |

`crates/izwi-core/tests/fixtures/qwen4/` holds the published configs, the
census of all 64,361 tensors of the 33 shards (read from their headers over
HTTP range requests, `scripts/fixtures/fetch_qwen4_slices.py`), real tensor
slices for the loader's conventions, and the chat protocol goldens
(`template_cases.json`, from the published encoder,
`scripts/fixtures/generate_qwen4_template_goldens.py`). The downloader fetches
the configs, the index, `tokenizer-compat/tokenizer.json` and every shard at
its exact size, so an interrupted download never reads as complete. The
reference code, the tiktoken model and the compat chat template are not
fetched.

## The model

The reference is `qwen4_moe` in Hugging Face Transformers.

- **Layers.** 40 decoder layers: three Gated DeltaNet layers then one QSA
  layer, ten times. Each is followed by a 256-expert top-8 MoE with a gated
  shared expert. The DeltaNet output gate is a sigmoid.
- **Gated residual.** Four residual streams. Each sublayer reads an
  input-dependent mix of the streams and writes its output back into each
  stream with its own weight; a final mixer folds the streams into the hidden
  state the LM head reads (there is no final norm).
- **N-gram memory (PLE).** Before one DeltaNet layer the bigram and trigram
  ending at each token pick 16 rows of a 19.1 GiB FP8 table. The rows are
  gated per stream and smoothed by a dilated convolution over the last
  tokens. The table stays in the memory-mapped files; a step reads only the
  rows its tokens hash to.
- **QSA.** A small indexer scores 4-token key blocks; each query attends the
  512 best blocks plus its unfinished block. Up to 2,051 tokens this is dense
  attention. The index keys are a third lane of the paged attention domain,
  beside keys and values.
- **Vision tower.** A ViT over 16x16 patches (27 blocks, 2-D axial rotary
  positions, no deepstack features) whose merger folds each 2x2 block of
  patches into one 2048-wide token. See [Image input](#image-input).
- **MTP head.** One QSA layer and one MoE layer that predict the token after
  next from the trunk's streams and the next token's embedding. It is served
  only when asked for; see [Speculative decoding](#speculative-decoding).

## Chat protocol

The chat format is the published Python encoder (`encoding_qwen4.py`), not a
jinja template: control tokens are ids, and message text is encoded as plain
BPE with no special tokens recognised, so a user cannot inject a control
token by typing it. `prompt.rs` is the port, checked against the goldens
token for token.

- Reasoning levels: `xhigh`, `high` (default), `low` and `off`. The model has
  no medium level; `medium` reads as `high`. A turn that must open with a
  tool call does not think first.
- Tools use the Qwen XML call format. Each tool result is a turn of its own,
  and the encoder sorts a run of results into the order of the calls they
  answer. The ids never reach the family, so the gateway and the Responses
  handler sort them first (`chat::tools::orders_tool_results_by_call`).
- Replies are parsed on control ids: the prompt opens `<think>`, and
  `</think>`, `<tool_call>` and the turn end are recognised as ids.

## Two trunks

The text trunk comes in two forms behind `text.rs`:

- **Host trunk** (`trunk.rs`), the reference: row loops on the host over
  `Vec<f32>`, threaded over rows. It serves the CPU, GPUs the device trunk
  does not take, and every backend when `IZWI_QWEN4_DEVICE_TRUNK=off`.
- **Device trunk** (`device/`), the same model as Candle tensors on the GPU.
  It serves Metal (F16 activations and dense weights) and CUDA SM80+ (BF16).
  One forward runs every row of a batch; row work (projections, the
  residual, the MoE) runs over all rows at once, sequence work (DeltaNet,
  QSA, the n-gram convolution) per sequence. Sequence state stays on the
  device between quanta.

The device trunk runs on the shared kernels where they take the shapes:
the fused gated DeltaNet conv and recurrence (`kernels::cuda::gdn`, span
kernels on Metal), the FP8 expert router, gate-up and down kernels and the
grouped expert GEMM for spans of 32 tokens or more (`kernels::cuda::moe`),
the fused q/k norm and rope, the paged write-and-attend for dense QSA and
write-and-gather for the sparse lane, and the row-invariant step matvecs.
Where a kernel does not take a shape, plain Candle ops (or the host DeltaNet
maths) stand in. Sparse QSA's block choice runs on the host from scores
computed on the device.

## Weights in memory

`memory.rs` prices a load from the census before a weight is read, and tests
hold each price equal to what its trunk holds.

| Part | Host trunk | Device trunk |
| --- | --- | --- |
| Routed experts | Q8_0 (served) or F32 (exact) | FP8 bytes and F32 block scales |
| Shared experts, DeltaNet and QSA projections, LM head | Q8_0 or F32, per class | F16 (Metal) or BF16 (CUDA) |
| DeltaNet `a`/`b`, PLE projections | F32 | 16-bit |
| Norms, gates, routers, residual mixers | F32 | F32 |
| Token embeddings, n-gram table | mapped from the files | mapped from the files |
| Vision tower | F32, on the first image | 16-bit matrices, F32 norms and biases, on the first image |
| MTP head (`IZWI_QWEN4_MTP`) | as the trunk's own layers (its two input projections in the attention class's form) | as the trunk's own layers |

The host trunk requantizes each projection class to Q8_0 at load behind a
precision check of sampled rows against the original bytes; a class that
fails stays F32 and the diagnostics count it. The published model holds
about 34 GiB on the host trunk and 35 GiB on the device trunk; both map the
20 GiB of tables and embeddings. The vision tower adds 0.8 GiB in 16 bits
(1.6 GiB in F32): `vision_bytes`, charged with the weights from the start
though the tower loads on the first image.

## Serving

- **State.** QSA keys, values and index keys live in one paged domain.
  DeltaNet recurrent state and the convolution rings (DeltaNet and n-gram)
  are tensor state. All of it lives on the backend's device and moves with
  the engine's quantum protocol: restore before a step, stage after it,
  commit or roll back.
- **Rows.** Decode rows are batched through one forward; each row's
  selection and expert combination are independent of the batch, so a reply
  is the same alone or beside others (`batched_rows_match_each_row_alone`).
- **Prefill** runs in resumable spans, interleaved with other rows' decode.
- **Prefix sharing.** The contract publishes committed pages and a state
  snapshot at each page, at the start of the reply's turn, so a
  conversation's next turn attaches the previous one. Verified on the CPU
  (`a_second_turn_attaches_the_first_turns_prefix`) and on Metal's device
  trunk (`..._on_metal`: the attached pages and state snapshot stay on the
  GPU) and on CUDA's (`..._on_cuda`, run on an H100).
- **Admission** charges the host trunk's weights (and the vision tower) to
  host memory and the device trunk's to the device (unified memory on
  Metal), with the largest tensor in flight at load on top. On the CPU and
  Metal it also charges the mapped embeddings and n-gram tables whole (about
  20 GiB): every token reads rows scattered over the table, so they must sit
  in the page cache beside the weights, and a machine that cannot hold both
  is refused at load rather than left paging on every token. The engine
  prices state per token and per sequence. A request with images is charged
  its media's host bytes and 1 GiB of tower workspace while it is prepared.
- **Context.** 262,144 tokens by default; `IZWI_QWEN4_MAX_CONTEXT_TOKENS`
  sets it, up to the checkpoint's 1,048,576.

The device trunk's CUDA path runs on an H100 (see
[Measured on an H100](#measured-on-an-h100)).

## Speculative decoding

`IZWI_QWEN4_MTP` (`off` by default; `on` or `1` drafts one token a round,
`2` drafts two) serves the checkpoint's MTP head. `draft.rs` holds the
switch and the rounds; `mtp.rs` and `device/mtp.rs` hold the head on each
trunk.

- **Layout.** The head's QSA layer and its lane follow the trunk's in the
  paged domain (model layers 50 and 51 on the published geometry), so its
  keys share the trunk's pages and reservation.
- **One append.** The head's row at position *i* reads the trunk's streams
  at *i* and the embedding of token *i* + 1. Every span the trunk runs is
  left open (`trunk::OpenPass`): the head writes its rows into the same
  prepared append once the token after each row is known, and only then
  does the append commit. A prefill span reads the next prompt token; the
  prompt's last span samples the first reply token there and then (the
  first decode quantum emits it); a replay reads the next journal token; a
  decode step samples before it commits. Each write leaves the head's
  greedy proposal for the token after the pending one.
- **Rounds.** A sequence decoding alone runs the pending token and its
  drafts (the second chained from the head's own streams, its row attended
  past the cache's end and dropped) as one recorded step. The state's
  sampler picks from each row's logits in turn while the pick equals the
  next draft; the trunk keeps those rows and the state after the last
  (DeltaNet, convolution and n-gram histories are recorded per row), and the
  head writes its rows for them in the same append. Greedy, seeded sampling,
  grammars and logprobs are what single steps give, up to the summation
  order of a wider attention span on the device trunk.
- **Rows.** Batched rows decode one token each and write their head rows, so
  a row can speculate again when it decodes alone.
- **Cost.** The head's weights (priced by the census), two more paged layers
  per token, and the head's row for every prompt token. A load that serves
  the head shares no prefix: its row at a position depends on the next
  token. `mtp` in the runtime diagnostics counts rounds, drafted and kept
  tokens, and head rows.

## Image input

`vision.rs` holds the tower and the processor's preprocessing:

- **Preprocessing.** An image with alpha is composited onto white, resized
  to multiples of 32 pixels within the processor's bounds (at least 65,536
  pixels; at most 1,600 tokens, lower than the processor's 16,384 so the
  tower's attention stays bounded), scaled to [0, 1] and normalised with
  mean and std 0.5; the frame fills both temporal patch slots. The resize is
  the `image` crate's Catmull-Rom, close to (not equal to) the processor's
  bicubic.
- **Tower.** Patches run in merge-block order; the learned 48x48 position
  grid is resampled bilinearly (corners aligned) to the image's grid;
  attention is full within the frame, with axial rotary positions over the
  whole head; the merger is a LayerNorm and an exact-GELU MLP to the
  trunk's width. Weights compute in the trunk's dtype, the residual stream,
  norms and softmax in F32.
- **Prompt.** A placeholder renders as `<|vision_start|><|image_pad|>
  <|vision_end|>`; `chat.rs` repeats the pad once per image token
  (`t * h * w / 4`). Positions follow the reference's `get_rope_index`: an
  image's tokens sit at `(start + t, start + row, start + column)`, the text
  after it advances by `max(h, w) / 2`, and the text after the last image is
  shifted to continue from there (`rope::PositionPlan`).
- **Serving.** `Qwen4ChatModel::prepare_prompt` fetches, decodes and encodes
  the images on the request's preparation thread and seals the tokens with
  the features (on the host) and the position plan
  (`Qwen4PreparedPrompt`). A prefill or replay span that holds pads runs on
  embeddings with the pads' rows replaced; generated tokens are never
  replaced. The tower loads once, on the first image, beside the trunk
  (`Qwen4Text::vision_placement`). A prompt with images shares no prefix
  (its pads say nothing of the image) and attaches none.

Video is not read yet: Izwi has no video decoder, and a video part is
refused before it reaches the family.

## Tests

`cargo test -p izwi-core --lib qwen4` runs the family on a synthetic
checkpoint in the published layout (`synthetic.rs`, eight layers, random
weights), through the runtime: download check, load admission, state
allocation, chats alone and concurrently, prefill spans and prefix
sharing, and chats with images (counted, read, concurrent, refused when
they do not pair off, never sharing a prefix); `chat_tests.rs` covers
batched rows, staged quanta with a rollback, replay after release, and an
image prompt split across spans and replayed. With the MTP head served it
covers replies through speculative rounds equal to single steps (greedy and
sampled, one and two drafts), drafts kept up to the first disagreement with
the next draft equal to what single steps leave, batched rows, and replay;
`mtp.rs` and `device/tests.rs` hold the head to the reference goldens on
both trunks. Logit parity against the
reference on a tiny model is in `tests.rs` (goldens from
`scripts/fixtures/generate_qwen4_golden.py`); `vision.rs` holds the tower's
features and an image prompt's positions and logits to the same goldens.

`device/tests.rs` holds the device trunk to the host trunk: exactly in F32
on the CPU, through the fallbacks (the golden checkpoint) and through the
fused kernels' references (a checkpoint with the published head sizes and
FP8 block shape, built from the census), and bitwise row-invariant for
batched steps. With the `metal` feature the same checks run on Metal
(within F16 rounding through the fused kernels, exactly in F32 through the
fallbacks), along with the tower, chats with and without an image, and
speculative rounds on the device trunk:

```bash
cargo test -p izwi-core --features metal --lib qwen4
```

With the `cuda` feature the same device and chat checks run on a CUDA GPU
(SM80 or newer for the BF16 forms). On an H100 the suite passes.

`IZWI_QWEN4_TOKENIZER_DIR` names the published tokenizer folder for the
tests that encode the protocol goldens with it.

### Real-checkpoint parity

`scripts/fixtures/generate_qwen4_reference.py` runs the published checkpoint
with Transformers on a GPU that holds it (80 GB) and writes
`tests/fixtures/qwen4/reference.json`: per conversation the prompt ids from
the published encoder, the logits after the prompt and the first 16 greedy
steps' top 5, and the greedy reply. The cases cover the default effort,
thinking off, a second turn, and a prompt of about 3,000 tokens, past the
point where QSA attention turns sparse. Then, on a machine with 64 GB of
memory:

```bash
IZWI_QWEN4_MODEL_DIR=/models/Qwen4-35B-A3B-FP8 cargo test -p izwi-core --release --lib qwen4::reference_tests -- --ignored --nocapture
```

It checks the prompt ids exactly, and the best token and the top 5 logits
after the prompt and along the reply while ours follows the reference
(a lead under 0.75 logits counts as noise between a BF16 and a Q8_0 run).
The trunk is the one the build serves: build with `--features cuda` on an
NVIDIA GPU or `--features metal` on a Mac to check the device trunk.

`the_published_head_drafts_what_the_trunk_keeps` (in the same module)
serves the MTP head with two drafts on the same conversations: speculative
quanta must reply as single steps do (exactly on the host trunk; on the
device trunk it reports where the wider span's rounding parts them), and the
head's drafts must be kept at least 30% of the time. The published head has
no reference logits (Transformers drops it), so the kept share on real
weights is the evidence that it reads the trunk as it was trained to.

## Checking it on a Mac or a CPU host

The CPU and Metal are served, ungated: the host trunk on the CPU, the
device trunk on Metal. Both need 64 GB of memory (the weights and the 20
GiB of mapped tables; admission refuses a smaller machine). The host trunk
has replied with the device trunk's text on the published weights on a
26-core Xeon; the Metal device trunk has only run the synthetic checkpoint.
On a machine that fits:

1. Parity, on the trunk the build serves (add `--features metal` on a Mac),
   with the reference JSON from a GPU run:

   ```bash
   IZWI_QWEN4_MODEL_DIR=/models/Qwen4-35B-A3B-FP8 IZWI_QWEN4_REFERENCE=reference.json cargo test -p izwi-core --release --features metal --lib qwen4::reference_tests -- --ignored --nocapture
   ```

2. Speed and memory, with the server running and the model loaded:

   ```bash
   izwi bench run benchmarks/manifests/qwen4-metal.toml --artifact-dir benchmarks/results/qwen4-metal
   ```

   `qwen4-cpu.toml` is the CPU's. Note the process's resident memory and
   swap after the run, and `trunk` in the model's diagnostics
   (`/v1/admin/models`): `kind` is `device` on Metal and `host` on the CPU.

## Bringing it up on an H100

The order the family was brought up in; keep each step's output, since each
one is evidence the next relies on.

1. **Room.** An 80 GB GPU (SM80 or newer), 64 GB of host memory or more (the
   20 GiB of mapped tables sit in the page cache beside the load's staging),
   and disk for the 56 GiB checkpoint, a CUDA build's `target/` (about
   25 GB) and the reference's Python environment.
2. **Synthetic checks on the GPU.** The device trunk, the MTP head and the
   chat surface against the host trunk:

   ```bash
   IZWI_REQUIRE_CUDA_TEST_DEVICE=1 cargo test -p izwi-core --features cuda --release --lib qwen4
   ```

   `cuda_bf16_tracks_the_host_trunk` and `cuda_mtp_head_tracks_the_host_head`
   print their BF16 errors; the F32 fallbacks must be exact, batched steps
   bitwise row-invariant, and `cuda_chat_serves_from_the_device_trunk` holds
   staged quanta, batched rows and speculative quanta to single steps.
3. **Download** the pinned revision with `izwi pull Qwen4-35B-A3B-FP8`; the
   downloader checks every shard's size.
4. **Reference.** Write `reference.json` with Transformers on the same GPU
   (see [Real-checkpoint parity](#real-checkpoint-parity)) before izwi loads
   the model: the two do not fit together.
5. **Parity.** Run `qwen4::reference_tests` built with `--features cuda`,
   both tests: the device trunk in BF16 against the reference, then the MTP
   head's kept share.
6. **Serve.** Start the server, load the model and read its runtime
   diagnostics: `trunk.kind` is `device`, `trunk.dtype` is `bf16`,
   `trunk.fused_deltanet_layers` and `trunk.fused_moe_layers` equal the
   DeltaNet and layer counts (30 and 40), and every entry of
   `trunk.kernel_checks` (`row_gemv`, `gated_residual`, `sigmoid_gates`,
   `chunked_deltanet`, `batched_deltanet`, `grouped_moe`, `moe_decode`)
   reads `verified`.
   Chat once with an image and once with a prompt past 2,051 tokens; the
   replies must be coherent.
7. **Measure.** Run the CUDA manifest twice, with `IZWI_QWEN4_MTP` unset and
   with `IZWI_QWEN4_MTP=2` (the server reads it at load):

   ```bash
   izwi bench run benchmarks/manifests/qwen4-cuda.toml --artifact-dir benchmarks/results/qwen4-cuda
   ```

   Then long prompts at one stream and eight with
   `scripts/bench/run-serving-benchmark.py --model Qwen4-35B-A3B-FP8
   --input-len 2400 --output-len 128 --request-rate inf --max-concurrency 1,8`. Record the
   results below.

## Measured on an H100

One H100 80 GB, the published checkpoint, BF16, `IZWI_QWEN4_MTP` off,
2026-12-09. Busy tokens a second are generated tokens over the time the
engine was busy. Shape A is 256 words in and 256 tokens out; shape B is
2,048 words in (2,070 tokens) and 64 out.

| Streams | A busy tok/s | A TPOT p50 | B TTFT p50 |
|---|---|---|---|
| 1 | 102.9 | 9.3 ms | 0.78 s |
| 2 | 150.4 | 12.8 ms | |
| 4 | 212.3 | 17.3 ms | |
| 8 | 266.7 | 27.4 ms | 5.9 s |
| 16 | 269.7 | 54.1 ms | |
| 32 | 328.2 | 86.1 ms | 24.5 s |

- **What the kernels buy.** Each has a switch that puts the step back on
  the path before it, and each is checked against that path at load
  (`trunk.kernel_checks`):

  | Switch (default on for CUDA) | What it runs | 1 / 8 / 32 streams with it off |
  |---|---|---|
  | `IZWI_QWEN4_FUSED_RESIDUAL`, `IZWI_QWEN4_BATCHED_DELTANET` | the gated residual as kernels; a step's DeltaNet rows in one launch | 46.7 / 105.9 / 126.0, measured where on was 86.7 / 186.6 / 197.2 |
  | `IZWI_QWEN4_BATCHED_QSA` | a step's dense QSA rows in one attention launch a layer | - / 186.4 / 181.3, where on was - / 207.2 / 207.0 |
  | `IZWI_QWEN4_MOE_DECODE` | a step's routed experts expert-major (`kernels::cuda::moe::fp8_moe_decode`) | 88.4 / 210.2 / 208.4, where on was 90.4 / 238.4 / 243.7 |
  | `IZWI_QWEN4_FUSED_GATES` | the sigmoid gates as one kernel each (`kernels::cuda::sigmoid_gate`) | - / 236.2 / 240.3, where on was 101.7 / 251.0 / 270.6 (32 streams varied by 30 between runs of that build) |

  A single-row step launched about 3,000 kernels before any of them and
  1,336 before the last two.
- **Greedy rows.** The benchmark sends temperature 0, and the model's
  default top-k and top-p used to send such a row down the host sampler:
  its whole logits row downloaded and scanned every token. A temperature-0
  row with neutral penalties now reads the device's argmax whatever its
  top-k and top-p; that took 32 streams from about 250 to 328 (332 on a
  second run).
- **Where a step goes now.** `batch_steps` in the model diagnostics splits
  a batched step's host time. Over the table's run a step of 10.6 rows on
  average spent 30.7 ms queueing the trunk's pass and 3.5 ms in sampling,
  which waits for the logits: most of a batched step is host work that
  grows with the rows (per-row state, the per-row key writes, the
  launches and their allocations), and the device is idle for much of it.
  The decode width is 32 and is not the limit (`IZWI_MAX_BATCH_SIZE=32`
  measures the same).
- **Prefill** runs one sequence's span at a time, so the time to first
  token grows with the streams. `IZWI_QWEN4_PREFILL_SPAN=512` brings a
  2,070-token prompt to 0.63 s alone and 19 s at 32 streams, and 1,024 to
  0.55 s alone with no further gain under load; at 512, one request of 64
  at 32 streams failed with a device out-of-memory error on this 80 GB
  card, so the default stays 256.
- **Speculation.** Measured one build earlier, where one stream ran at
  78.9 busy tokens a second and eight at 165 with the head off:
  `IZWI_QWEN4_MTP=2` served 95.2 to one stream and 144 to eight. It pays
  alone and costs in a batch, so it stays opt-in.
- **Parity.** Prompt ids match the Transformers reference exactly and
  greedy replies follow its text, parting at near-ties. The 0.75-logit rule
  of `the_published_checkpoint_matches_the_reference` is not met on either
  trunk (gaps of two to three logits on some tokens, the same with the
  kernels off); the reference is a BF16 run with rounding of its own, and
  the generator's `--dtype float32 --device cpu` writes the F32 one that
  can settle it.

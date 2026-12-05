# Qwen4

izwi serves Qwen's Qwen4 35B-A3B as a text chat model. It is its own model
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
- **Not loaded.** The vision tower and the MTP head are in the checkpoint;
  the text trunk does not hold them.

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
| Vision tower, MTP head | not loaded | not loaded |

The host trunk requantizes each projection class to Q8_0 at load behind a
precision check of sampled rows against the original bytes; a class that
fails stays F32 and the diagnostics count it. The published model holds
about 34 GiB on the host trunk and 35 GiB on the device trunk; both map the
20 GiB of tables and embeddings.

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
  (`a_second_turn_attaches_the_first_turns_prefix`); not enabled on Metal or
  CUDA until a device parity run.
- **Admission** charges the host trunk's weights to host memory and the
  device trunk's to the device (unified memory on Metal), with the largest
  tensor in flight at load on top; the engine prices state per token and per
  sequence.
- **Context.** 262,144 tokens by default; `IZWI_QWEN4_MAX_CONTEXT_TOKENS`
  sets it, up to the checkpoint's 1,048,576.

The device trunk's CUDA path is type-checked, not run on a GPU.

## Tests

`cargo test -p izwi-core --lib qwen4` runs the family on a synthetic
checkpoint in the published layout (`synthetic.rs`, eight layers, random
weights), through the runtime: download check, load admission, state
allocation, chats alone and concurrently, prefill spans and prefix
sharing; `chat_tests.rs` covers batched rows, staged quanta with a rollback,
and replay after release. Logit parity against the reference on a tiny model is
in `tests.rs` (goldens from `scripts/fixtures/generate_qwen4_golden.py`).

`device/tests.rs` holds the device trunk to the host trunk: exactly in F32
on the CPU, through the fallbacks (the golden checkpoint) and through the
fused kernels' references (a checkpoint with the published head sizes and
FP8 block shape, built from the census), and bitwise row-invariant for
batched steps. With the `metal` feature the same checks run on Metal
(within F16 rounding through the fused kernels, exactly in F32 through the
fallbacks), along with a chat on the device trunk:

```bash
cargo test -p izwi-core --features metal --lib qwen4
```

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

Nothing here has run on the published weights or on an NVIDIA GPU.

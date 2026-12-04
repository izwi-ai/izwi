# SOV-Omni-1-Mini

izwi serves Salesforce's SOV-Omni-1-Mini as a chat model that hears, on
NVIDIA GPUs (CUDA) only. It is its own model family (`sov_omni`): the Whisper
large-v3-turbo encoder, a projector that stacks eight encoder frames into one
audio embedding, and the dense Gemma 4 31B decoder (60 layers: 50 with a
1,024-token sliding window and 10 with full attention, with different head
geometries). It imports no other family;
`the_family_imports_no_other_architecture` holds that line.

User-facing behaviour is in the [models guide](../user/models/index.md) and
the [chat guide](../user/features/chat.md).

| Variant | Files | Family |
| --- | --- | --- |
| `SOV-Omni-1-Mini` | 14 shards, 62.8 GB, BF16 | `SovOmniChat` |

## Pinned checkpoint

| Repository | Revision | Licence |
| --- | --- | --- |
| `salesforce-sovereign-intelligence/SOV-Omni-1-Mini` | `7afe5258479f60e3a1f00d44070fd8ced82f3bb4` | Apache-2.0 |

`tests/fixtures/sov_omni/` holds the published configs, the chat template,
the census of all 1,323 tensors (read from the shards' safetensors headers)
and `template_cases.json`, 28 conversations rendered by the published
template (`scripts/fixtures/generate_sov_omni_template_goldens.py`).

## CUDA only

The catalogue gives the variant `required_backend() == Some(Cuda)`. On a CPU
or Metal server:

- `/v1/admin/models` lists it with `required_backend: "cuda"` and
  `device_fit: "unsupported_backend"`; the app shows "CUDA only" and offers
  no download or load; `izwi list` shows `cuda only`.
- `RuntimeService::ensure_model_runs_on_this_backend` refuses every load and
  request with `InvalidInput` ("SOV-Omni-1-Mini needs an NVIDIA GPU (CUDA);
  this server runs on Metal"), a 400, before anything is queued or read.
- The loader refuses the published checkpoint off CUDA as well
  (`precision::require_serving_backend_for`).

The model code is device-generic Candle. The CPU runs a tiny synthetic
checkpoint (`synthetic.rs`: six decoder layers, a byte-level tokenizer, two
audio embeddings per window) in F32 as the test reference, so the family's
tests run on any machine and in CI. No Metal path exists.

Resident weights are 58.5 GiB in BF16 (`residency.rs`), which leaves about
20 GiB of an 80 GiB card for keys, values and activations.

## Inference contract

- **Audio.** 16 kHz mono. Each clip is cut into 30 s windows first; the
  Whisper log-mel is extracted and normalized per window (unlike
  SOV-Transcribe-1, which normalizes the whole clip).
- **Encoder.** One batch row per window, every window padded to 3,000 mel
  frames, no mask. Windows of every clip of a request share batches of
  `IZWI_SOV_OMNI_ENCODER_BATCH` (8).
- **Projector.** The 1,500 encoder frames are zero-padded to 1,504, stacked
  by eight, normalized, and passed through `linear_1`, a SwiGLU gate over the
  two halves, a second norm and `linear_2` to the decoder's width (5,376).
- **Audio embeddings per window.** `ceil(((ceil(samples / 160) - 1) / 2 + 1) / 8)`
  of the window's 188; a full window keeps all 188. The last kept embedding
  of a short window mixes real frames with the encoder's output for
  padding, as the reference does.
- **Decoder.** Per layer `x += post_attention_norm(attention(input_norm(x)))`,
  then `x = (x + post_ff_norm(mlp(pre_ff_norm(x)))) * layer_scalar`. Queries
  and keys are RMS-normalized and rotated; values are not. The head is the
  final norm, the tied embedding and a `tanh` softcap of 30. Text embeddings
  are scaled by `sqrt(hidden)` rounded to BF16; audio embeddings are not
  scaled.
- **Prompt.** Gemma 4's own chat template, rendered by `prompt.rs` and held
  to the published template byte for byte by `template_cases.json`: a system
  turn with the `<|think|>` switch and tool declarations, `<|turn>user` /
  `<|turn>model` turns, thought channels, native tool calls and responses.
  Each clip renders as one `<|audio|>`, which the prompt replaces with one
  slot per audio embedding. Text around a clip is tokenized piece by piece.
- **Stop.** `<eos>`, `<turn|>` and `<|tool_response>` (the checkpoint's
  `generation_config.json`), and `<|turn>` (the model must not write a turn
  that is not its own).
- **Sampling.** The published defaults: temperature 1.0, top-k 64, top-p
  0.95, no repetition penalty.

## Audio slots

A prompt names each audio slot by an id past the vocabulary
(`chat::slot_ids`): `vocab + sha256(clip digest, slot index) mod (2^31 -
vocab)`, where the clip digest is the SHA-256 of its samples. Two prompts
therefore have the same tokens only where they carry the same audio, so
anything that compares prompts by tokens (the engine's prefix matching) is
right about audio without knowing of it. `SovOmniModel::embed_span` gives a
slot the next row of the prompt's audio embeddings; an id past the
vocabulary outside a prompt is an error, and the sampler's history leaves
the slots out.

The embeddings of the most recent clips are kept on the host by digest
(`IZWI_SOV_OMNI_AUDIO_CACHE_MB`, 512 MiB), so the clips of earlier turns of
a conversation are not encoded again.

## Chat

- **Thinking** is off unless the request turns it on (`enable_thinking`).
  Off, the prompt closes an empty thought channel after `<|turn>model`. The
  reply parser (`reply.rs`) prints a thought channel as a `<think>` block
  and a native call (`<|tool_call>call:name{...}<tool_call|>`) as the
  Hermes JSON the gateway parses.
- **Tools.** Declared in the system turn in Gemma 4's notation. `tool_choice`
  `required` or a named function is opened by the prompt
  (`<|tool_call>call:` or `<|tool_call>call:NAME{`). Tool calls are not held
  to a grammar: `strict` tools are refused, as for Qwen3.8.
- **JSON replies** (`response_format: json_object`) are held to one JSON
  value by the shared sampler grammar; thinking is off for such a turn.
- **Limits.** 32,768 positions for prompt and reply, 64 clips per request,
  30 minutes per clip, 48 MiB of encoded audio per clip (a chat request body
  is at most 64 MiB, so long clips need a compressed format). Audio is
  inline (`input_audio` or a `data:` URL); the server does not fetch audio
  URLs.

## Voice

In an OpenAI Realtime session whose profile's chat model hears
(`chat_content::variant_accepts_audio_input`), `respond::run_modular` sends
the reply the user's speech itself: `heard_conversation` writes the audio
placeholder for each user item that still holds its audio (the newest 64)
and `ChatAgentBackend::with_clips` carries the clips, as WAV data URLs, on
every round of the turn. The reply does not wait for those items'
transcripts; items whose audio the session budget dropped are their
transcripts. Such replies decode at temperature 0, as the model's card asks
for agent use. The runtime does not compact a conversation with media, so a
session past the context limit fails its response. The legacy
`/v1/voice/realtime` path keeps its ASR, chat and TTS cascade.

The worker protocol carries no chat media yet. A serving worker refuses
`SOV-Omni-1-Mini` at boot (it is not in the worker's chat list), and the
gateway refuses media on remote chat execution, so the model serves in the
local role only.

## State

Two paged KV domains (`decoder/state.rs`): the full-attention layers' keys
and values (domain 1) and the sliding-window layers' (domain 2). The engine
releases domain 2's pages once no query can reach them, so a long
conversation holds whole-history keys and values only for the ten
full-attention layers: 80 KiB a token in BF16, against 800 KiB a token for
the fifty sliding-window layers, which stop growing at 1,024 tokens (about
0.8 GiB a sequence).

### Capacity today

The CUDA key/value pool is fitted at load to what the card has left after
the weights (`CudaResidentPool::OneContext`; the load logs "Fitted CUDA
resident state rows and context"). The engine sizes every paged domain's
arena for the same token reach, so the fit prices a token at both domains'
cost, 880 KiB, although a sequence uses at most a window of domain 2. On an
80 GiB card that is a reach of roughly 20,000 tokens (arithmetic, not
measured), shared by all
sequences in flight and below the model's 32,768-token context for one;
requests past it queue or are refused with the engine's capacity error.
Sizing domain 2's arena by rows times window instead would leave most of
that memory to domain 1 (about ten times the tokens). That is engine work
and is not done.

Prompts do not share prefixes yet (`prefix_reuse` is `not_enabled` for
CUDA): the engine attaches a shared prefix per cache domain, and a
sliding-window domain keeps no pages to attach at a turn boundary. Every
turn prefills its whole prompt; the audio of earlier turns is not encoded
again (the embedding cache above).

A decode step attends every row of a continuous batch at once
(`decoder/batch.rs`); the dense work between two layers' attention runs as
one stretch over all rows.

## CUDA fast paths

Each is checked against the composed form at load and has a switch;
`runtime_diagnostics` reports what serves. The decode graphs are off unless
their switch is on: on an H100 each captured width held about 2 GiB of GPU
memory beside the KV pool, a third width could not allocate, and a token
took 30.3 ms with them against 29.8 ms without.

| Path | Switch | What |
| --- | --- | --- |
| Fused tanh-GELU gate | `IZWI_SOV_OMNI_FUSED_GATE` | `kernels::gelu_gate`: the MLP's `gelu(gate) * up` in one pass |
| Fused q/k norm and rotation | `IZWI_SOV_OMNI_FUSED_QK` | `kernels::qk_norm_rope` |
| Encoder graphs | `IZWI_SOV_OMNI_ENCODER_GRAPHS` | A CUDA graph per encoder batch size |
| Decode graphs (opt-in) | `IZWI_SOV_OMNI_DECODE_GRAPHS=1` | A CUDA graph per stretch between two layers' attention, widths 1 to 32 |

`IZWI_SOV_OMNI_PROFILE` synchronizes around each phase and logs its time.

## Parity

`scripts/fixtures/generate_sov_omni_reference.py` runs the published model
with its own Transformers code over a directory of WAV files and writes
`reference.json`; `sov_omni::reference_tests` (ignored: it needs the
checkpoint and an 80 GB CUDA GPU) then checks prompt ids, audio embeddings,
the logits after the prompt, the first greedy tokens and the greedy reply.

```bash
IZWI_SOV_OMNI_MODEL_DIR=/models/SOV-Omni-1-Mini \
IZWI_SOV_OMNI_AUDIO_DIR=clips/ \
cargo test -p izwi-core --features cuda --lib sov_omni::reference_tests -- --ignored
```

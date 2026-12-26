# Serving benchmark

`scripts/bench/run-serving-benchmark.py` measures chat serving the way
vLLM's `benchmark_serving.py` does. It sends streamed
`POST /v1/chat/completions` requests at a request rate (open loop) or under a
concurrency cap. It records the arrival time of every streamed delta and
reports latency distributions, throughput and goodput. Results go to a
versioned JSON file.

It needs only `python3` (3.8 or later, standard library). It works against
both roles: the local server (`izwi serve` / `izwi-server --role local`) and
the gateway (`izwi-gateway`, or `izwi-server --role gateway`, in front of
workers).

`izwi bench chat` remains the closed-loop, fixed-iteration tool. Its
per-request ITL is a mean, so it cannot show an inter-token tail.
`izwi bench throughput` was removed: it timed `GET /livez`, not inference.

## Quick start

Local role on this machine (loopback needs no key):

```bash
izwi serve --backend metal          # or cpu / cuda
python3 scripts/bench/run-serving-benchmark.py \
  --base-url http://127.0.0.1:8080 \
  --model LFM2.5-1.2B-Instruct-GGUF \
  --num-prompts 200 --input-len 256 --output-len 128 \
  --request-rate 1,2,4,8,inf \
  --slo-ttft-ms 1000 --slo-tpot-ms 50 \
  --metrics-url http://127.0.0.1:8080/v1/metrics/prometheus \
  --output benchmarks/results/serving/$(date -u +%Y%m%dT%H%M%SZ).json
```

Gateway (see the [runbook](PRODUCTION_SERVING_SINGLE_NODE_RUNBOOK.md) for
starting the gateway and workers). The inference key and the metrics key are
different secrets. Pass them through the environment so they stay out of the
process list:

```bash
export IZWI_BENCH_API_KEY=...            # the gateway's IZWI_GATEWAY_API_KEY
export IZWI_BENCH_METRICS_API_KEY=...    # the secret IZWI_GATEWAY_METRICS_API_KEY_REF names
python3 scripts/bench/run-serving-benchmark.py \
  --base-url http://127.0.0.1:8080 --model LFM2.5-1.2B-Instruct-GGUF \
  --backend metal \
  --request-rate 2,4,inf --num-prompts 200 \
  --metrics-url http://127.0.0.1:8080/internal/metrics/prometheus \
  --output gateway-sweep.json
```

The gateway has no `/v1/health`, so the script cannot read the worker's
backend. Pass `--backend` to label the results.

## Load shapes

| Flags | Load |
|---|---|
| `--request-rate 4` | Open loop, Poisson arrivals averaging 4 req/s. Each request is sent at its arrival time whether or not earlier ones have finished. |
| `--request-rate 1,2,4,8` | A sweep: one point per rate, run one after another. |
| `--request-rate inf` | All requests at once (a burst). |
| `--request-rate inf --max-concurrency 4` | Fixed concurrency: at most 4 in flight; each completion releases the next. |
| `--request-rate 4 --max-concurrency 8` | Open loop with a client-side cap. Requests over the cap wait in the client. Their latency is measured from the actual send, as in vLLM. |
| `--burstiness 0.5` / `2` | Gamma-distributed gaps with the same mean rate. Below 1 is burstier than Poisson; above 1 is more regular. |

Several `--max-concurrency` values are crossed with the rates. Each point is
named `rate=<r>[,concurrency=<c>]`.

Every point draws its own seeded prompts. A later point therefore does not
reuse the prefix cache that an earlier point filled. Warmup requests
(`--warmup N`) are unmeasured, run one at a time before the sweep, and use
separate prompts.

## Datasets

- `--dataset synthetic` (the default): random common-English-word prompts.
  `--input-len` sets the length in words and `--output-len` sets `max_tokens`.
  `--input-len-range r` and `--output-len-range r` draw lengths uniformly from
  `len*(1-r)` to `len*(1+r)`, as vLLM's random dataset does. A word is roughly
  one token. The token counts in the report come from the server's `usage`,
  not from the word counts.
- `--dataset FILE.jsonl`: one JSON object per line, either
  `{"prompt": "...", "output_len": n}` or
  `{"messages": [...], "max_tokens": n}`. A missing length falls back to
  `--output-len`.
- `--dataset sharegpt.json`: a ShareGPT JSON array. The first human turn is
  the prompt. The reply's length sizes `max_tokens`, estimated as characters/4
  because the client has no tokenizer.

Prompts are sampled with a seeded shuffle and cycled when the file has fewer
than `--num-prompts`. Decoding is greedy (`temperature 0`) unless
`--temperature` is set. With a temperature, request i uses seed `seed + i`.
izwi has no `ignore_eos`, so a request can stop before `max_tokens`. Check the
`output_tokens` distribution in the report.

## Reading the results

The summary printed per point and the `summary` object in the JSON contain:

| Field | Meaning |
|---|---|
| `completed`, `failed`, `aborted`, `errors` | `errors` counts failures by kind: `http_<status>` (for example `http_429` admission rejections), `stream_error:<code>` (an in-band OpenAI error event), `truncated` (the stream ended without `[DONE]`), `timeout` (over `--request-timeout`), and `client:<Exception>`. `aborted` = `timeout` + `truncated`. |
| `throughput_rps` | Completed requests per second of the point's duration (first send to last completion). |
| `output_throughput_tps`, `input_throughput_tps`, `total_token_throughput_tps` | Tokens per second, from the server's `usage` block. |
| `ttft_ms` | Send to the first delta that carries text (content, reasoning or tool call). |
| `itl_ms` | Every gap between successive text deltas of every request, pooled. This is the inter-token tail; a per-request mean would hide it. |
| `tpot_ms` | Per request: (e2e − TTFT) / (output tokens − 1). |
| `end_to_end_ms` | Send to the end of the stream. |
| `tokens_per_delta` | Output tokens / text deltas. Above 1 means the server coalesced tokens into one delta, so one ITL gap covers several tokens; read `tpot_ms` for per-token speed. |
| `goodput` | With `--slo-ttft-ms`, `--slo-tpot-ms` and/or `--slo-e2e-ms`: requests that completed within every given SLO, as req/s and as a fraction of all requests. |
| `warnings` | Percentiles that need more samples. p99 needs at least 100 samples and p95 at least 20; below that the reported value is at or near the maximum. Use `--num-prompts 200` or more for tail claims. |

Distributions report `count`, `mean`, `std`, `min`, `max` and `p50/p90/p95/p99`
(linear interpolation, numpy's default).

### Server-side and counted metrics

With `--metrics-url`, the script scrapes Prometheus text before and after each
point and stores the deltas under `server_metrics[<url>]`:

- `histograms`: every histogram series that moved, with count, mean and
  p50/p90/p99 from the bucket deltas (Prometheus `histogram_quantile`
  semantics, in the metric's own unit). This includes
  `izwi_request_ttft_seconds`, `izwi_request_queue_wait_seconds` (one series
  per `workload_class`), `izwi_tts_first_audio_seconds`,
  `izwi_engine_inter_token_latency_seconds`, and the gateway's
  `izwi_gateway_chat_*` families.
- `counters`: every `_total` counter that moved.
- `counted`: per-token and per-step figures to track across changes:

| Counted metric | Source |
|---|---|
| `device_readbacks_per_token` | Δ`izwi_kernel_host_read_ops_total` / output tokens. Output tokens are Δ`izwi_request_generation_tokens_total`, or the client's count when the server does not export it. Each read is one device-to-host synchronization. |
| `host_us_per_step` | Σ phases Δ`izwi_engine_step_host_seconds_sum` / Δ`_count{phase="prepare"}`: engine host time per step, with `step_host_us_by_phase` for `prepare` (scheduling, batch planning), `commit` (state commit per physical batch) and `deliver` (stream delivery). |
| `engine_steps`, `engine_steps_per_token` | Steps in the point; below 1 step per token means batching or multi-token quanta. |
| `batch_rows`, `batch_tokens` | `izwi_engine_batch_rows` / `_tokens` per dispatched physical batch (mean and quantiles). |
| `server_itl_ms` | The engine's per-token ITL histogram. A commit of k tokens after a gap g counts as k gaps of g/k, so it differs from the client's per-delta ITL by design. |
| `gateway_itl_ms`, `gateway_ttft_ms` | The gateway's view of the same streams. |

The engine families exist only on the local role
(`/v1/metrics/prometheus`). A worker's private
`/internal/v1/metrics/prometheus` exports fixed process counters, not engine
histograms. A gateway run therefore reports gateway-side histograms only.
Channel hops per token are not exported yet. Counters are process-wide: keep
other traffic off the server during a run, or the deltas include it.

### Metadata

`metadata` records:

- `model`, and `backend` with `backend_source` (`server_health` on the local
  role, `argument` from `--backend`);
- `git.sha` and `git.dirty` of the checkout that ran the script;
- `host`: OS, CPU model, core count, memory, and NVIDIA GPU name, driver and
  memory when `nvidia-smi` exists;
- `server.health`: the local role's `/v1/health` selection with
  `build_git_sha`, detected device, dtype policy, KV cache policy, chat
  concurrency policy and loaded models;
- `server.models`: `/v1/models`;
- `extra`: whatever `--metadata '{...}'` passed, for example the worker
  revision behind a gateway.

`config` holds every load and dataset setting, so a run can be repeated
exactly. `--save-samples` adds the per-request records (every ITL gap, token
counts, errors) to each point.

### Mixed prefill+decode A/B

To compare a family's mixed steps with the split stages, run the same sweep
against two servers of one binary: `IZWI_MIXED_STEP=0` and
`IZWI_MIXED_STEP=1`, alternating the order across rounds. Use prompts long
enough to need several steps (`--input-len 1000 --input-len-range 0.5`) at
rates that keep decodes running while prompts arrive. Read ITL p95 beside
throughput: a mixed step puts a prefill span into every inter-token gap,
so a throughput gain can come with a longer tail. The counted
`izwi_engine_model_calls_per_step` histogram (1 for a mixed step) and
`izwi_engine_mixed_rows{phase}` / `izwi_engine_mixed_tokens` show whether
the mixed stage served the run. Mixed steps run decode rows one token at a
time, so `tokens_per_delta` drops to 1 where the split path streams
multi-token quanta. The LFM2.5 results are in the support matrix.

### Device idle between steps

Every model call, KV page operation, model load and free runs on one thread
per device. `izwi_engine_device_idle_seconds{device}` records how long the
device waited between two model steps while the engine had work: the host
commit, delivery, prepare and dispatch between them.
`izwi_engine_device_ops_off_thread_total` counts device operations that ran
on any other thread; it must stay 0.

Measured on an M-series Mac (Metal, LFM2.5-1.2B-Instruct Q4_K_M, 32
requests at concurrency 8, 128 tokens in and out, machine shared with other
work): 628 gaps, mean 0.60 ms, 87% at or below 0.5 ms, against an ITL p50
of 31.8 ms (about 2% of a step). Per step, prepare took 0.33 ms, commit
0.11 ms and delivery 0.003 ms. Moving output assembly and delivery off the
gap (starting the next step after the KV commit) would save under 0.1 ms
of the 0.6 ms, so the step driver keeps prepare, execute and commit in
order. The ignored `step_host_overhead_bench` prints the same gap
(`device_idle`) for a mock model with a fixed device time.

### Long-form transcription beside chat

Long-form ASR (Whisper, Qwen3-ASR, Granite Speech, LFM2.5 Audio) runs one
audio window per engine dispatch (`asr.long_form.chunked` stages), not the
whole file in one dispatch. Between two windows the device runs other
work: control jobs (KV page operations, loads, frees) first, then model
dispatches by execution lane and workload-class weight
(`izwi_engine_device_queue_wait_seconds{device,class}`). A running chat
stream therefore waits at most one window per gap, and after each window a
ready chat prompt takes the next prefill slot before the transcription's
next window. VibeVoice ASR, offline Voxtral and Nemotron, and Parakeet
still transcribe a file in one dispatch.

`IZWI_LANE_STEP_DRIVERS=1` runs one step driver per loaded model instead of
one for the engine (default off). Lanes then prepare, commit and deliver
concurrently and an abort, load or purge waits only for its own lane. On
Metal and CUDA the physical admission still launches one dispatch at a
time, so the device time a long dispatch holds is bounded by the chunking
above, not by the lane drivers.

Physical admission hands the device to the loaded models in weighted-fair
order, the policy the device thread uses: each model is charged for the time
it holds the device divided by its workload class's weight, and the waiting
model with the least charge goes next. Direct runtime stages (encoders,
realtime pushes, diarization) are weighed the same way instead of jumping the
queue as control jobs. This matters when one model has several dispatches
waiting. Beside a long transcription, each lane keeps one dispatch in flight,
so the device still alternates, and the gap tail is one encoder window. On an
M1 Pro, chat beside a 6-minute Whisper transcription finished in 39 s with lane
drivers and 57 s without (the transcription took 32 s and 37 s); its p95
inter-delta gap stayed about 1.8 s either way.

A mixed soak decides the lane-driver default. One server ran, all at once,
a chat sweep (LFM2.5, 64 prompts of 256 words, 128 output tokens, 0.5 req/s),
an ASR load (Qwen3-ASR, 24 mixed clips, 0.3 req/s), a TTS load (Kokoro, 24
inputs, 0.3 req/s) and four real-time Nemotron sessions. M1 Pro, one run each:

| Metric | Lane drivers | One step driver |
|---|---|---|
| ASR latency p50 / p95 | 0.92 / 2.13 s | 0.99 / 2.32 s |
| TTS latency p50 / p95 | 1.48 / 3.40 s | 2.77 / 4.17 s |
| Realtime: last frame to final transcript | 1.4-3.7 s | 0.8-1.2 s |
| Chat TTFT p50 | 21.0 s | 11.6 s |
| Chat ITL p50 / p95 / max | 42 / 475 / 6,877 ms | 32 / 333 / 15,059 ms |

Every ASR and TTS response matched its solo output in both, and nothing
failed. Lane drivers help TTS and the worst chat gap, and cost chat TTFT,
typical inter-token latency and realtime lag, so they stay off by default.

Measured on an M-series Mac (Metal, LFM2.5-1.2B-Instruct Q4_K_M chat at
`--request-rate 2 --num-prompts 16`, 128 tokens in and out, beside a
26-minute Whisper-Large-v3-Turbo transcription started 4 s before the chat
load; machine shared with other work, one run each):

| Build | Chat TTFT p50 / p95 | Chat ITL p50 / p95 / max | Transcription |
|---|---|---|---|
| Before (one dispatch per file) | 162.3 s / 167.5 s | 33.4 / 70.0 / 192 ms | 165 s (154 s alone) |
| After (one window per dispatch) | 12.9 s / 21.3 s | 27.5 / 1891 / 2365 ms | 155 s (148 s alone) |

Before, no chat stream ran while the transcription held the device: every
request waited for the whole file and then streamed normally, so its ITL
looks clean. After, streams run during the transcription and each window
(about 2-2.5 s on this machine) is one inter-token gap, which is the ITL
tail. Without the transcription both builds measured ITL p95 39-63 ms
across runs. Several requests failed with 503 in these runs because the
shared machine left little live memory (`insufficient live memory`), in
both builds.

## Audio load (ASR and TTS)

`scripts/bench/run-audio-load.py` is the open-loop load generator for
`/v1/audio/transcriptions` (`--task asr`) and `/v1/audio/speech`
(`--task tts`). It uses the same arrival process and metadata as the chat
benchmark and the same standard-library-only rule.

Every request has its own input, so batching sees mixed lengths. ASR clips
are cut from the `--audio` WAV files at seeded random offsets, with lengths
uniform in `--min-secs`..`--max-secs`. TTS inputs are seeded random sentences
of `--min-words`..`--max-words` words, each request with its own seed.

Before the load, every input runs alone once, and the first input runs a
second time to check that the model repeats itself. Under load each response
is compared with its solo output: ASR text must match exactly (a match that
ignores case and punctuation is reported too), and TTS audio must have the
same length and stay within `--tts-tolerance` of full scale. A batching bug
that changes one request's output therefore shows up as a parity failure,
not only as latency. A model that does not repeat its own solo output is
reported (`solo.repeatable: false`) and not held to parity. The samplers
treat seed 0 as "seed from the clock", so request seeds start at 1.

```bash
python3 scripts/bench/run-audio-load.py --task asr \
  --base-url http://127.0.0.1:8080 --model Qwen3-ASR-0.6B-GGUF \
  --audio data/test.wav --audio data/diarization.wav \
  --num-requests 16 --min-secs 2 --max-secs 20 --request-rate 1,inf \
  --output asr-load.json

python3 scripts/bench/run-audio-load.py --task tts \
  --base-url http://127.0.0.1:8080 --model Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --num-requests 12 --request-rate inf --temperature 0 \
  --tts-extra '{"subtalker_do_sample": false}' --require-parity
```

`--tts-extra` merges a JSON object into every speech request.
`--require-parity` exits 3 on any parity failure, or when the model does not
repeat itself. Without it, the run only reports.

Measured on an M1 Pro (Metal, one run each, at `--request-rate inf`):

| Model | Inputs | Audio s/s alone | Audio s/s under load | Parity |
|---|---|---|---|---|
| Qwen3-ASR-0.6B (GGUF) | 16 clips, 2-20 s | 18.2 | 21.3 | 16/16 exact |
| Granite Speech 5.0 2B (GGUF) | 12 clips, 2-20 s | 7.1 | 7.3 | 12/12 exact |
| Kokoro-82M | 16 inputs, 4-40 words | 6.5 | 6.5 | 16/16 exact |
| Qwen3-TTS 0.6B CustomVoice, greedy | 12 inputs, 4-30 words | 0.60 | 0.87 | 12/12 exact |

Kokoro and Granite 5 gain nothing under load. Granite 5 runs one request at
a time, and Kokoro's decoder batches only rows of equal duration, which
mixed inputs rarely are. Qwen3-TTS gains about 45%. Before the Metal GQA
decode kernel split each row by its own context, four of its twelve greedy
outputs differed from their solo audio.

## ASR service benchmark

`scripts/bench/run-asr-service-benchmark.py` measures
`/v1/audio/transcriptions` as a service on real speech, one model at a time.
It reports throughput and latency at fixed concurrency, latency at fixed
arrival rates, whether transcripts stay the same under load, and the
server's own counters for each point. Its compare mode is the release gate
for transcription throughput. It is standard-library Python in one file.

The clip sets are built from `--audio-dir`, a directory of real-speech WAV
files (for example FLEURS utterances in several languages and lengths):

- `mix`: every clip, `--repeats` times (default 4). The first pass sends each
  clip whole; later passes drop a random 0–250 ms from the front, so no two
  requests of a pass carry the same samples. The set is then shuffled. Trims
  and order come from `--seed` (default 23).
- `short`: the first `--short-seconds` (default 5.0) of each clip, built the
  same way.
- `long`: the one file given as `--long-file`, sent whole, in any format the
  server takes. `long:4` sends four copies at once. The length of a file
  other than a WAV is what the server answers for it.

```bash
python3 scripts/bench/run-asr-service-benchmark.py \
  --base http://127.0.0.1:8080 \
  --models Whisper-Large-v3-Turbo,Parakeet-TDT-0.6B-v3 \
  --audio-dir ~/bench/fleurs-clips \
  --points mix:1,mix:8,mix:32,mix:64,short:32 --rates 4,8,12,16 \
  --out asr-service.json
```

Each model is loaded through `/v1/admin/models/<model>/load` before its
points and unloaded after them; `--keep-loaded` skips the unload. `--words
0,1` (the default) runs everything without and then with word timestamps
(`response_format=verbose_json`, `timestamp_granularities[]=word`).
`--language` is `auto` (no `language` field, the default) or a language
code. `--stream` sends `stream=true` and takes the text of the
`transcript.text.done` event.

**Closed loop.** A point `set:concurrency` sends every clip of the set once
with at most `concurrency` requests in flight, `--runs` times (default 3).
The record carries the median run, chosen by audio seconds per second, and
every run under `runs`: `audio_s_per_s`, `req_per_s`, latency `p50`, `p95`
and `p99` in seconds, `errors` and `empty` (completed requests with an empty
transcript). Only completed requests count towards throughput.

**Rate sweep.** `--rates 4,8,12,16` sends Poisson arrivals at each rate
over the `mix` set for `--rate-seconds` (default 60), cycling the set and
never waiting for a response. A rate record adds `offered` (requests sent),
`achieved_rate` (completed requests per second of wall time) and
`max_in_flight`. A server that keeps up shows an achieved rate near the
offered one and a flat `max_in_flight`; one that does not shows both
latency and `max_in_flight` growing with the rate.

`--rate-files N` keeps N copies of `--long-file` in flight during every
rate, which shows what long files cost short requests: the record (point
`rate:4+long:2`) has the latencies of the short requests alone, and
`files_done`, `files_failed`, `file_p50` and `file_max` for the files.

**Parity.** Before the points of a model and word-timestamp setting, every
distinct clip of each set is transcribed alone. Each loaded run then
compares every transcript with the solo text of the same clip, after
collapsing whitespace and nothing else: `parity_same` of `parity_total`
matched, and `parity_differing` lists up to 10 clip ids that did not. A clip
whose solo request failed is left out. On a record, `errors`, `empty` and
the parity fields are totals over all its runs, so a difference in any run
is visible.

**Server counters.** Around every run the script reads
`/internal/metrics/prometheus` and stores the change under `server`:
`phases` (seconds and calls of `izwi_asr_phase_seconds` by phase),
`file_stages` (the same of `izwi_asr_long_file_seconds` by stage: where the
time of a long file went),
`encoder_passes` and `rows_per_pass` (`izwi_asr_preparation_batch_rows`),
`encoder_queue_waits` and `encoder_queue_wait_mean_s`
(`izwi_asr_encoder_queue_wait_seconds`), and `engine_steps` and
`rows_per_step` (`izwi_engine_batch_rows`). The engine counters are not per
model, so they include any other work the server did during the run. The
ASR families are matched on their `model` label, which is the model's
directory name; a model named another way in `--models` gets null figures.
A family the server does not export is recorded as null. Where `nvidia-smi`
exists, a run also has mean GPU utilisation, memory utilisation and power
and peak memory in use; where `/proc/stat` exists, host CPU use.

The result is one JSON object: `meta` (arguments, the server's `version` and
`build_git_sha` from `/v1/health`, the start time, the size of each clip set
and each model's load time) and `records`, one per model, word-timestamp
setting and point or rate. The file is rewritten after every record, and
each record prints one table line.

**Compare gate.** `--compare BASELINE.json` compares the run that just
finished with an earlier result; with `--compare-only CURRENT.json` it
compares two saved results and runs nothing:

```bash
python3 scripts/bench/run-asr-service-benchmark.py \
  --compare asr-service-baseline.json --compare-only asr-service.json
```

Records match on model, point, word-timestamp setting, language and
streaming. For each match it prints the change in audio seconds per second
and in p95. The exit status is 3 when any record lost more than
`--tolerance` (default 0.05, a fraction) of its audio seconds per second,
and 2 when no record matched; p95 is reported but not gated. Records present
in only one file are listed. Compare results taken on the same hardware,
backend and clip directory.

### Capacity on one L40S

One NVIDIA L40S (48 GB), the production CUDA image, `IZWI_MAX_CONCURRENT=64`,
one model loaded, language detected per request. The clips are 28 FLEURS
utterances in 14 languages, 3 to 35 s (17.4 s mean); `mix` is 112 requests
and 1,943 s of audio, `short` their first 5 s. Median of three runs; rates
are 40 s of Poisson arrivals. "Before" is v0.2.1 (c531f78a7); "after" adds
the encoder pacing and wider passes, in-place bias kernels, prefill
admission and batched Whisper prefill of 2026-12-20. Every request of both
runs completed except where noted.

Text only, audio seconds per second (requests per second for `short`):

| Model | | 1 in flight | 8 | 32 | 64 | `short`, 32 in flight |
|---|---|---|---|---|---|---|
| Whisper Large v3 Turbo | before | 133 | 279 | 299 | 301 | 20.8 req/s |
| | after | 146 | 367 | 428 | 417 | 37.6 req/s |
| Cohere Transcribe 2.0 | before | 95 | 252 | 387 | 421 | 49.9 req/s |
| | after | 95 | 269 | 479 | 513 | 83.1 req/s |

With word timestamps:

| Model | | 1 in flight | 8 | 32 | 64 | `short`, 32 in flight |
|---|---|---|---|---|---|---|
| Whisper Large v3 Turbo | before | 107 | 190 | 199 | 200 | 15.9 req/s |
| | after | 115 | 224 | 248 | 243 | 23.2 req/s |
| Cohere Transcribe 2.0 | before | 91 | 238 | 356 | 381 | 40.2 req/s |
| | after | 94 | 253 | 426 | 447 | 67.8 req/s |

Latency under Poisson arrivals over `mix`, p50 / p95 in seconds (requests
served per second where the server fell behind the offered rate):

| Model | | 4 req/s | 16 req/s | 24 req/s |
|---|---|---|---|---|
| Whisper, text | before | 0.16 / 0.30 | 1.16 / 2.66 | 10.5 / 17.3 (16.7 served) |
| | after | 0.12 / 0.27 | 0.26 / 0.74 | 0.97 / 2.37 |
| Whisper, word timestamps | before | 0.20 / 0.40 | 12.2 / 17.7 (11.3 served) | 21.6 / 35.3 (11.3 served, 131 requests failed) |
| | after | 0.17 / 0.34 | 5.5 / 8.5 (13.9 served) | 15.5 / 27.5 (14.0 served) |
| Cohere 2.0, text | before | 0.23 / 0.46 | 0.64 / 1.88 | 4.2 / 6.4 (21.2 served) |
| | after | 0.22 / 0.45 | 0.53 / 1.26 | 0.85 / 1.82 |
| Cohere 2.0, word timestamps | before | 0.24 / 0.47 | 0.82 / 2.23 | 6.6 / 10.2 (19.4 served) |
| | after | 0.23 / 0.46 | 0.61 / 1.47 | 1.17 / 2.39 |

The Whisper rows predate one further change, a single self-attention call
for all decode rows of a step (`IZWI_CUDA_FLASH_ROWS_TOGETHER`). On the same
clips, two runs a point, with it off and on: 427 to 468 audio-s/s at 32 in
flight, 411 to 451 at 64, and 37.3 to 39.3 requests/s on 2 to 8 s cuts.

Cohere 2.0's rows also predate BF16 encoder weights becoming its CUDA
default. Same clips, two runs a point, `f32` against the default: 472 to 535
audio-s/s at 32 in flight, 502 to 571 at 64, and 73.3 to 83.0 requests/s on
2 to 8 s cuts at 64 in flight.

So for clips of this length one L40S serves about 24 requests a second of
either model with a p95 near 2 s, text only; Whisper with word timestamps
keeps up with about 14. Under load 333 to 335 of 336 transcripts equal the
same clip served alone (v0.2.1: 330 of 336 for Whisper, 336 for Cohere); the
ones that differ are clips with a near-tie token, and the result file names
them. With `IZWI_ASR_PHASE_SYNC=1`, at 32 in flight the device is busy for
all but 6 to 8% of the wall time, about half of it in the encoder (Whisper
2.34 s of 4.74 s, Cohere 2.02 s of 3.99 s) and the rest in the decode.

Both models fit on the one GPU (20.7 GiB in use with both loaded). A
model serves as fast as above while the other is loaded and idle. With 16
requests in flight on each at the same time they share the device about
evenly: 198 audio-s/s of Whisper and 196 of Cohere 2.0, against 415 and 366
for either alone at 16 in flight. `IZWI_LANE_STEP_DRIVERS=1` gave 206 and
203, within run-to-run noise, so it stays off.

On 2026-12-25 both encoders began running the steps between their products as
one launch each, and both models began decoding up to 64 rows. The same clips
on the same GPU with 8 vCPU, two rounds of the builds before and after in
turn, audio seconds per second (`short` in the same unit here):

| Model | Clips | | 1 in flight | 8 | 32 | 64 |
|---|---|---|---|---|---|---|
| Whisper Large v3 Turbo | `mix` | before | 148 | 426 | 527 | 501 |
| | | after | 153 | 468 | 598 | 628 |
| | `short` | before | 80 | 164 | 188 | 184 |
| | | after | 86 | 186 | 214 | 222 |
| Cohere Transcribe 2.0 | `mix` | before | 98 | 296 | 542 | 563 |
| | | after | 104 | 350 | 656 | 777 |
| | `short` | before | 77 | 173 | 368 | 404 |
| | | after | 86 | 220 | 437 | 512 |

One 49 minute MP3 alone on the server, and four at once, seconds (a model's
first file after its load takes 0.3 to 1 s longer). About 2.3 s of each is
the MP3 decode, which the first chunks overlap:

| Model | One file | Four at once |
|---|---|---|
| Whisper Large v3 Turbo | 5.0 → 4.3 | 20.0 → 16.7 |
| Cohere Transcribe 2.0 | 5.9 → 4.1 | 21.4 → 15.0 |
| Cohere Transcribe 2.0 Nano | 3.7 → 2.7 | 12.4 → 9.4 |
| Rumble 2 Flash | 4.3 → 3.7 | 15.0 → 14.5 |

Running each Whisper decode step as one CUDA graph, cross-attention included,
was tried and left out: the file took 4.6 s against 4.3 and `mix` lost 8 to
17%, because the graph's own cross-attention kernel is slower than
FlashAttention and the step is not launch-bound.

Run the rate sweep before changing a service image's admission cap: the
highest rate whose achieved rate matches the offered one and whose
`max_in_flight` stays flat is that model's capacity for those clips.

### Accuracy under load

`scripts/bench/run-asr-accuracy.py` scores transcripts against references,
which the service benchmark's parity count cannot do: parity says a
transcript under load equals the same clip served alone, not that either is
right. It reads LibriSpeech (`--librispeech`, the extracted archive) and
FLEURS (`--fleurs`, one directory per language holding `test.tsv` and that
language's audio), keeps a seeded `--per-group` sample of each, and sends
all of it in one shuffled order at `--concurrency`:

```bash
python3 scripts/bench/run-asr-accuracy.py --base http://127.0.0.1:8080 \
  --models Whisper-Large-v3-Turbo,Cohere-Transcribe-2.0 \
  --librispeech ~/wer/librispeech --fleurs ~/wer/fleurs \
  --per-group 300 --concurrency 32 --out asr-accuracy.json \
  --compare asr-accuracy-baseline.json
```

Reference and transcript go through one normalisation (NFKC, case folded,
apostrophes dropped, other punctuation to spaces) and are compared by word,
or by character for languages written without spaces (`--char-languages`).
A group's rate is its summed edit distance over its reference units; a
failed request or an empty transcript counts every unit of its reference.
Numbers and spellings are not rewritten ("20" against "twenty" is an
error), so the rates read higher than published ones and are for comparing
two runs of one set. `--compare` prints each group's change and the number
of transcripts that changed, and exits 3 when a group rose more than
`--tolerance` percentage points (default 0.3).

One L40S, 300 utterances a group (3,300 requests, 10.0 hours of audio),
language detected per request, 32 in flight. Error rate in percent, v0.2.1
and the branch of 2026-12-20:

| Group | Unit | Whisper Large v3 Turbo | Cohere Transcribe 2.0 |
|---|---|---|---|
| LibriSpeech test-clean | word | 2.65 → 2.65 | 1.88 → 1.88 |
| FLEURS English | word | 6.27 → 6.27 | 3.55 → 3.55 |
| FLEURS German | word | 4.16 → 4.14 | 2.68 → 2.68 |
| FLEURS French | word | 5.73 → 5.77 | 3.31 → 3.31 |
| FLEURS Spanish | word | 2.80 → 2.80 | 2.12 → 2.12 |
| FLEURS Dutch | word | 6.08 → 6.08 | 3.64 → 3.64 |
| FLEURS Polish | word | 4.99 → 4.97 | 2.59 → 2.59 |
| FLEURS Greek | word | 13.64 → 13.64 | 4.18 → 4.18 |
| FLEURS Arabic | word | 15.36 → 15.34 | 10.16 → 10.16 |
| FLEURS Korean | word | 15.17 → 15.19 | 9.28 → 9.28 |
| FLEURS Japanese | character | 8.64 → 8.64 | 2.10 → 2.10 |

- Between the two builds 35 of Whisper's 3,299 transcripts changed and none
  of Cohere's; a second run of the branch changed 1 of 6,598.
- One at a time against 32 in flight, same build: 7 Whisper transcripts and
  1 Cohere transcript changed, no rate by more than 0.01 points.
- Cohere 2.0 with BF16 encoder weights, which then became CUDA's default: 5
  of 3,299 transcripts changed and no group moved more than 0.04 points.
  2.0 Nano: 15 changed, no group by more than 0.04 points.
- The set took 171 s on v0.2.1 and 98 s on the branch for Whisper, 118 s and
  87 s for Cohere 2.0 (76 s with BF16 weights).
- One FLEURS Arabic file is truncated as published and is refused with a
  400; it counts as failed in every run.
- On both builds Whisper returned an empty transcript for 25 clips (19
  Japanese, 3 English, 3 Korean): recordings that peak below 3% of full
  scale, in which the whole-input no-speech gate found too little speech
  evidence because the VAD model's score falls with input level. The gate
  now scores a quiet input scaled up to a fixed peak. With that, none is
  empty and Whisper's rates are 4.37 for Japanese (from 8.64), 5.64 for
  FLEURS English (from 6.27) and 14.46 for Korean (from 15.19); no other
  group moved more than 0.01 points.

## Regression check per backend

`--profile regression` is a small deterministic profile. It uses 24 seeded
synthetic prompts of 128 words and 32 output tokens, greedy decoding, and 2
warmup requests. It runs two points: `concurrency=1` (single-stream TTFT and
TPOT) and `concurrency=4` (batching). Explicit flags override the profile.

```bash
# Once per backend/hardware, on a quiet machine:
python3 scripts/bench/run-serving-benchmark.py --profile regression \
  --base-url http://127.0.0.1:8080 --model LFM2.5-1.2B-Instruct-GGUF \
  --output benchmarks/baselines/serving/m1pro-metal-lfm25.json

# After a change:
python3 scripts/bench/run-serving-benchmark.py --profile regression \
  --base-url http://127.0.0.1:8080 --model LFM2.5-1.2B-Instruct-GGUF \
  --baseline benchmarks/baselines/serving/m1pro-metal-lfm25.json \
  --output current.json

# Re-compare saved files without running anything:
python3 scripts/bench/run-serving-benchmark.py --current current.json \
  --baseline benchmarks/baselines/serving/m1pro-metal-lfm25.json --tolerance-percent 10
```

The comparison matches points by name. It checks request and output-token
throughput (higher is better) and TTFT p50/p95, TPOT p50, ITL p95 and e2e p95
(lower is better) against `--tolerance-percent` (default 10). It notes a
different model, backend, CPU, profile, dataset, lengths or seed. It is
report-only: the exit status is 0 unless `--fail-on-regression` is given, in
which case a regression exits 3. CI does not gate on timing, because shared
runners are too noisy. `izwi bench compare` reads the same files and checks
TTFT p95, e2e p95 and request throughput; it exits non-zero on a regression.

Wall-clock numbers move by 2× on a loaded machine. Treat a regression as a
reason to rerun on a quiet machine. Back performance claims with an
interleaved A/B or a counted metric (`device_readbacks_per_token`,
`host_us_per_step`), not with a single timing.

## Tests

`scripts/bench/test-serving-benchmark.py` covers the arrival process (Poisson
mean and spread), percentile math, the SSE parser (every split point, CR/LF
variants), goodput, Prometheus deltas and histogram quantiles, the result
schema, the comparison, and an end-to-end run against a local fake SSE
server. It runs in the `hygiene` lane of `scripts/ci/check-backend-truth.sh`.

`scripts/bench/test-audio-load.py` covers clip cutting, TTS input lengths,
WAV handling, the parity checks, the repeatability guard, and end-to-end runs
against a fake server that corrupts a response whenever requests overlap. It
runs in the same lane.

`scripts/bench/test-asr-service-benchmark.py` covers clip-set construction
(seeded, trimmed repeats, the `short` cut), the percentile and median-run
helpers, Prometheus counter deltas including a missing family, parity
counting, the Poisson schedule, the compare gate's exit status, and
end-to-end runs against a fake server with the same overlap corruption. It
needs no server and no GPU: `python3 scripts/bench/test-asr-service-benchmark.py`.

`scripts/bench/test-asr-accuracy.py` covers the normalisation, the edit
distance, both corpus readers, the per-group records, the compare gate and
end-to-end runs against a fake server that answers with each reference. It
runs in the same lane.

---
title: "Troubleshooting"
description: "Common installation, model, audio, GPU, web UI, and API issues with practical fixes."
icon: "wrench"
---
Solutions to common issues with Izwi.

---

## Installation Issues

### macOS: "Izwi can't be opened because it is from an unidentified developer"

The app isn't code-signed yet:

1. Go to **System Settings → Privacy & Security**
2. Scroll down to find the Izwi message
3. Click **Open Anyway**

### macOS: Command not found: izwi

The CLI tools aren't in your PATH. If you installed the desktop app, open
**Settings > System > Command line tool**, select **Install**, then open a new
Terminal window.

If you installed with `./scripts/install-cli.sh`, add `~/.local/bin` to your PATH:

```bash
# Add to ~/.zshrc
export PATH="$HOME/.local/bin:$PATH"

# Reload
source ~/.zshrc
```

### Linux: Permission denied installing .deb

Use sudo:

```bash
sudo apt install ./Izwi_*_amd64.deb
```

### Windows: SmartScreen blocks installation

1. Click **More info**
2. Click **Run anyway**

---

## Server Issues

### Server won't start

**Check if port is in use:**

```bash
lsof -i :8080
```

Use a different port:

```bash
izwi serve --port 9000
```

**Check for existing Izwi processes:**

```bash
pkill -f izwi
izwi serve
```

**"refusing to bind ... without an API key":** a non-loopback host such as
`0.0.0.0` requires `IZWI_API_KEY`. Set one, or bind `127.0.0.1` (the default):

```bash
export IZWI_API_KEY="$(openssl rand -hex 32)"
izwi serve --host 0.0.0.0
```

### Can't connect to server

1. Verify server is running:
   ```bash
   izwi status
   ```

2. Check the operational probes:
   ```bash
   curl -f http://localhost:8080/livez
   curl -f http://localhost:8080/readyz
   ```

3. Check the correct URL:
   ```
   http://localhost:8080
   ```

4. From another device: the server listens on `127.0.0.1` by default. Start
   it with `--host 0.0.0.0` and an `IZWI_API_KEY` (see
   [Security And CORS](/api#security-and-cors)).

5. Check firewall settings

6. A `403` saying the `Host` header is not allowed means the server is bound
   to loopback and was reached through another name (a reverse proxy that
   forwards the original `Host`, or DNS rebinding). Make the proxy send
   `Host: 127.0.0.1:8080`, or bind a network address with an API key.

### Server crashes on startup

**Check logs:**

```bash
izwi serve --log-level debug
```

**Common causes:**
- Insufficient memory
- Corrupted model files
- Missing dependencies

---

## Model Issues

### Model download fails

**Network issues:**
- Check internet connection
- Try again (downloads resume automatically)
- Use a VPN if region-blocked

**Disk space:**
```bash
df -h
```

Ensure you have enough free space (models can be 1-10+ GB).

**Corrupted download:**
```bash
izwi rm <model-name>
izwi pull <model-name>
```

### Model won't load

**Insufficient memory:**

Check available RAM:
```bash
# Linux
free -h

# macOS
vm_stat

# Or check Activity Monitor / Task Manager
```

Try a smaller model or close other applications.

For `Qwen3.8-27B-FP8` on CUDA, inspect the loaded entry returned by
`/v1/health`. A successful compressed load reports
`family_diagnostics.resident_representation` as
`q8_0_requantized_projections_with_dense_bf16` and
`fp8_execution_mode` as `q8_0_fallback:<reason>`. This is intended for
40/48 GB-class devices with a resource-fitted context, but admission can still
fail when free VRAM or allocator headroom is insufficient. It is not a native
FP8 mode; see the [support matrix](/support-matrix#qwen38-cuda-weight-residency).

For Qwen3.8 responses that stop with `No finite Qwen3.8 sampling distribution`,
check `family_diagnostics.optimization_evidence.cuda_kv_storage` in the loaded
model diagnostics. BF16 model activations must retain their exponent range:
F16 KV conversion can turn a finite value into infinity and corrupt subsequent
attention. Supported CUDA devices (observed compute capability 8.0+) now default
to `storage_dtype: bf16` and `selected_provider: cuda_bf16`, with the same KV
memory footprint. Rebuild/restart and reload the model to apply the policy.
Remove an explicit `IZWI_QWEN38_CUDA_BF16_KV=0` override to use the default;
that override remains available for controlled F16 comparisons. Sampling
failures include the target/draft/bonus stage and bounded numerical diagnostics;
retain those details if a failure recurs under BF16 KV.

If the diagnostic reports `phase=draft` and `finite=0`, the optional MTP head
has produced an unusable proposal. Izwi now discards that entire speculative
round, restores its cache position and draft RNG, and uses target-only sampling
for the rest of that request. This recovery is automatic with MTP enabled;
other requests retain their own MTP policy. The warning records the failing
position and draft depth, and
`optimization_evidence.counters.mtp_nonfinite_draft_fallbacks_total` counts
requests switched to target-only sampling. MTP cache maintenance continues to
preserve the loaded adapter's state contract, so recovery does not remove all
MTP computation.
It prevents an invalid optional draft from aborting a healthy target stream;
it does not establish or repair the underlying source of the MTP NaNs.
Target/bonus numerical failures and backend execution failures remain errors.

For long-context requests, inspect `runtime_metrics.kv_cache.models` in the
health/admin diagnostics. `single_sequence_token_capacity` is the largest
sequence the fitted pools can retain, while `full_context_sequence_capacity`
is how many such sequences fit concurrently. Each arena also reports
`token_capacity`, full-request page claims, and workspace budget/high-water
bytes. Izwi reserves the exact prompt plus requested maximum output logically
before dispatch; reduce `max_tokens` or concurrency when that complete demand
does not fit. It does not evict arbitrary tokens from an active full-attention
sequence.

`CUDA_ERROR_OUT_OF_MEMORY` should not be returned for ordinary managed-capacity
pressure. If it appears after this version, capture the exact Git SHA, loaded
model diagnostics, the managed-KV snapshots before/after the request, and the
CUDA driver/device profile; treat it as an allocator/runtime defect rather than
raising the advertised context limit.

**Corrupted model:**
```bash
izwi rm <model-name>
izwi pull <model-name>
```

### Nemotron 3.5 Transcribe refused at load: not enough memory

`Nemotron-3.5-Transcribe-30B-A4B-FP8` needs about 31 GiB on Metal and CUDA
and about 33 GiB on CPU, plus about 48 MiB per request in flight and its
attention KV. Izwi works this out from the model's config and refuses the load
before reading any weights when the backend's memory budget cannot hold it, so
the refusal is quick and leaves nothing half-loaded.

- Unload other models and load it again. `izwi status --detailed` shows what
  is loaded:
  ```bash
  izwi models unload <model-name>
  izwi models load Nemotron-3.5-Transcribe-30B-A4B-FP8
  ```
- On a Mac, use one with 64 GB or more of unified memory. 48 GB is doubtful;
  smaller Macs cannot hold it.
- On NVIDIA, 24–32 GB GPUs cannot hold it; plan on 48 GB or more. The GPU
  needs compute capability 8.0 or newer; an older one fails with "Nemotron 3.5
  Transcribe needs a CUDA GPU of compute capability 8.0 or newer".
- If you set `IZWI_CPU_MEMORY_BUDGET_BYTES`, `IZWI_METAL_MEMORY_BUDGET_BYTES` or
  `IZWI_CUDA_MEMORY_BUDGET_BYTES`, make sure the budget leaves room for the
  model.

These figures are computed from the model's published configuration.

### Fish Audio Drama 3 refused at load: not enough memory

`FishAudio-Drama-3` holds about 37 GiB of weights on CPU, Metal and CUDA, and
its load briefly needs a little more, plus room for one request. Izwi works
this out before reading any weights and refuses a load the backend's memory
budget cannot hold, with a message such as "Fish Audio Drama 3 needs about …
GiB of … memory (… GiB of weights, a … GiB load peak, … GiB for one request);
this device has … GiB".

- Unload other models and load it again:
  ```bash
  izwi models unload <model-name>
  izwi models load FishAudio-Drama-3
  ```
- On a Mac, use one with 64 GB or more of unified memory.
- On NVIDIA, use a GPU with 48 GB or more and compute capability 8.0 or newer;
  an older GPU is refused before any weights are read.
- If you set `IZWI_CPU_MEMORY_BUDGET_BYTES`, `IZWI_METAL_MEMORY_BUDGET_BYTES` or
  `IZWI_CUDA_MEMORY_BUDGET_BYTES`, make sure the budget leaves room for the
  model.

### Fish Audio Drama 3 request errors

| Error | Cause and fix |
|-------|---------------|
| `500` with "generation incomplete: frame_limit reached before end of speech" | A chunk ran out of its frame budget before the model finished speaking. Raise `max_tokens` (up to 4,096 frames per chunk, about 190 s), or shorten the text of that chunk. |
| `400` "`input` contains `<\|im_end\|>`, a control token … reserves for its prompt" | The text (or `reference_text`) holds one of `<\|im_start\|>`, `<\|im_end\|>`, `<\|voice\|>`, `<\|text\|>`, `<\|interleave\|>` or `<\|semantic:N\|>`. Remove it; performance tags such as `[sighs]` are fine. Fish Audio S2 Pro refuses the same tokens. |
| `400` naming a speaker tag | Speaker tags run from `<\|speaker:0\|>` to `<\|speaker:15\|>`; other `<\|speaker…` forms are refused. |
| `400` "Fish Audio Drama 3 long-form generation is disabled by this deployment" | The text needs more than one chunk (about 300 bytes) and the server runs with `IZWI_FISH_DRAMA3_LONG_FORM_ENABLED=false`. Shorten the text, or remove the setting and restart the server. |
| `400` "Provide both `reference_audio` and `reference_text` together." | A reference clip needs its transcript. Send both, or send neither for a voice set by the `seed`. |
| `400` "This saved voice has no transcript, …" | The saved voice was stored without a transcript. Use a voice saved with one, or no voice. |
| `400` "`reference_audio`: … production limit; a reference clip lasts at most 60 s" (`` `references[N]` `` for a dialogue reference) | The reference is longer than 60 seconds, or its audio does not decode. Trim it; 10 to 30 seconds of clear speech is enough. |
| `400` "… speaks one voice: `references` and `script` are for models that voice several speakers" | Only `FishAudio-Drama-3` takes `references` and `script`. For another model, use `reference_audio` with `reference_text`, or `saved_voice_id`. |
| `400` "Use either `references` or `reference_audio`/`reference_text`/`saved_voice_id`, not both." | A dialogue gives every voice in `references`. Move the single reference into it as `{"speaker": 0, …}`. |
| `400` "Use either `input` or `script`, not both." (`text` on the record routes) | A script is the text. Send one or the other. |
| `400` "… takes at most 8 references" or "… speakers are 0 to 15" | A request carries at most 8 reference clips, and speakers are numbered 0 to 15. Several references may voice one speaker; a speaker with none speaks in a voice the `seed` sets. |
| `400` "`references[N]` needs `text`, …" or "`references[N]` is a saved voice without a transcript" | Every reference needs its transcript: send `text` with `audio`, or use a saved voice stored with one. |
| `400` "`references[N]` gives both `audio` and `saved_voice_id`", "… needs `audio` …" or "… brings its own transcript" | Each reference is either `audio` with its `text`, or a `saved_voice_id` alone. |
| `400` "`references[N].text` starts with another speaker's tag …" | The transcript starts with a `<\|speaker:M\|>` tag that differs from the reference's `speaker`. Drop the tag or make them match. |
| `400` "script line N: …" | A script line is empty, carries its own speaker tag, or names a speaker past 15. The speaker comes from the line's `speaker` field. |
| `400` "The inline reference audio totals … at most 16 MiB" | Inline clips are capped below the request size limit. Save the voices with `POST /v1/voices` and give each reference its `saved_voice_id`. |
| `400` "Fish Audio Drama 3's prompt holds N references in … rows, leaving no room for the text" | The references' audio fills the prompt (8,192 rows, about 21.5 per second of audio). Use fewer or shorter references; 10 to 30 seconds each is plenty. |
| `404` "Previous take `ID` not found." | `previous_take_ids` names a record that does not exist on this route: deleted, mistyped, or a record of another route (a `/v1/voice-clones` take on `/v1/text-to-speech`). Send the id of a take from the same route. A durable take whose earlier take is deleted while it runs fails with the same message. |
| `400` "Previous take `ID` kept no codes to continue from …" | The take has not finished, failed, or was made before take editing, so it kept no audio codes. Wait for it to finish, or continue a newer take. |
| `400` "Previous take `ID` was made by …, not …" | A take continues only takes of its own model. Generate the new take with the earlier take's model. |
| `400` "`previous_take_ids` names N takes; a take continues at most 2." or "… names `ID` twice." | Send at most 2 different takes, oldest first. |
| `400` "… does not continue earlier takes" | Only `FishAudio-Drama-3` takes `previous_take_ids`. Drop the field for another model. |

### Model not detected after manual download

1. Verify correct directory:
   - macOS: `~/Library/Application Support/izwi/models/`
   - Linux: `~/.local/share/izwi/models/`
   - Windows: `%LOCALAPPDATA%\izwi\models\`

2. Check folder name matches expected variant name

3. Restart the server:
   ```bash
   izwi serve
   ```

---

## Performance Issues

### Inference is slow

**Use GPU acceleration:**

macOS (Metal):
```bash
izwi serve --backend metal
```

Linux (Docker CUDA):
```bash
docker compose --profile cuda up -d izwi-cuda   # see /installation/docker for production
```

Linux/Windows source build (CUDA):
```bash
# Linux source install
IZWI_BUILD_BACKEND=cuda ./scripts/install-cli.sh

# Windows package-scoped builds
cargo build --release -p izwi-cli --features cuda
cargo build --release -p izwi-server --features cuda
```

For Whisper CUDA performance experiments, add Candle-backed feature flags only
on hosts with the matching NVIDIA libraries, for example
`--features cuda,flash-attn` or `--features cuda,cudnn`.

**Use smaller models:**
- `Qwen3-TTS-12Hz-0.6B-Base` instead of `Qwen3-TTS-12Hz-1.7B-Base`
- `Qwen3.5-0.8B` instead of a larger chat model

**Close other applications** to free memory

### High memory usage

**Unload unused models:**
```bash
izwi models unload <model-name>
```

**Use quantized models** for lower memory footprint

### Audio generation stutters

- Ensure models are fully loaded before use
- Use streaming mode for long text
- Check system resources

---

## Audio Issues

### No audio output

**Check system audio:**
- Verify speakers/headphones are connected
- Check system volume
- Test with another application

**Check audio file:**
```bash
# Play with system player
afplay output.wav  # macOS
aplay output.wav   # Linux
```

### Poor transcription quality

**Improve audio quality:**
- Use a better microphone
- Reduce background noise
- Speak clearly

**Use a larger model:**
```bash
izwi pull Qwen3-ASR-1.7B-GGUF
izwi transcribe audio.wav --model Qwen3-ASR-1.7B-GGUF
```

**Specify language:**
```bash
izwi transcribe audio.wav --language en
```

### Long recording refused as too large

An upload over the limit returns `413`. The limits are 64 MiB for
transcription jobs and the web UI, and 25 MiB by default for
`/v1/audio/transcriptions` and `izwi transcribe` (set
`IZWI_OPENAI_AUDIO_UPLOAD_LIMIT_MB` on the server to raise it).

Audio longer than one hour is refused with `400`, whatever its size. Set
`IZWI_ASR_MAX_AUDIO_SECS` on the server to raise that to at most four hours
(`14400`). The server then needs about 1 GB of memory for each four-hour file
it transcribes at once, beside the file itself.

Uncompressed WAV is large: one hour at 16 kHz, mono, 16-bit is about 115 MB.
A one-hour WAV is therefore refused, even with
`Nemotron-3.5-Transcribe-30B-A4B-FP8`, which transcribes an hour in one pass.
Compress it first; mono MP3 at 48 kbit/s is about 22 MB an hour:

```bash
ffmpeg -i meeting.wav -ac 1 -ar 16000 -b:a 48k meeting.mp3
```

FLAC is lossless but compresses speech much less, so a full hour may still be
near 64 MiB.

### Microphone not detected (Web UI)

1. Check browser permissions for microphone access
2. Ensure correct input device is selected in system settings
3. Try a different browser

---

## GPU Issues

### Metal not working (macOS)

**Verify Apple Silicon:**
```bash
uname -m  # Should show "arm64"
```

**Check macOS version:**
```bash
sw_vers  # Should be 15.0+ for Metal
```

**Enable Metal:**
```bash
izwi serve --backend metal
```

Metal requires macOS 15 or later. On macOS 12-14, Izwi keeps running on CPU
and an explicit Metal request reports a CPU fallback.

### CUDA not detected (Linux/Windows)

**Check NVIDIA drivers:**
```bash
nvidia-smi
```

**For Docker CUDA on Linux, verify the NVIDIA driver and container runtime. For source builds, verify CUDA Toolkit installation:**
```bash
nvcc --version
```

**If you installed from source, rebuild with CUDA support:**
```bash
# Linux source install
IZWI_BUILD_BACKEND=cuda ./scripts/install-cli.sh

# Windows package-scoped builds
cargo build --release -p izwi-cli --features cuda
cargo build --release -p izwi-server --features cuda
```

**Verify runtime backend state:**
```bash
izwi serve --backend cuda
izwi status --detailed
```

---

## Web UI Issues

### UI won't load

1. Verify server is running:
   ```bash
   izwi status
   ```

2. Check the URL: `http://localhost:8080`

3. Clear browser cache

4. Try incognito/private mode

### UI shows "No models loaded"

1. Download a model:
   ```bash
   izwi pull Kokoro-82M
   ```

2. Load the model:
   ```bash
   izwi models load Kokoro-82M
   ```

3. Refresh the page

### Features not working

Ensure required models are loaded:

| Feature | Required Model Type |
|---------|---------------------|
| TTS | `Kokoro-82M`, `Qwen3-TTS-*`, `Voxtral-4B-TTS-2603`, `VibeVoice-1.5B`, `FishAudio-S2-Pro`, `FishAudio-Drama-3`, `Audio8-TTS-Realistic-Air`, `Chatterbox-500M` / `Chatterbox-Multilingual-500M`, `Maya1-3B`, `Maya2-Native-2.5B`, or `LFM3-Audio-2B-*` |
| Transcription | `Parakeet-*`, `Whisper-*`, `Qwen3-ASR-*`, `Granite-Speech-*`, `LFM2.5-Audio-*`, or `LFM3-Audio-2B-*` |
| Chat | `Qwen3.5-*`, `Qwen3.6-*`, `Qwen3.8-*`, `Inkling-2-Mini`, `SOV-Omni-1-Mini` (CUDA only), `LFM2.5-1.2B-*`, or `LFM3-1.7B-*` |
| Voice Cloning | `Qwen3-TTS-12Hz-*-Base`, `VibeVoice-1.5B`, `FishAudio-S2-Pro`, `FishAudio-Drama-3`, `Audio8-TTS-Realistic-Air`, `Chatterbox-500M` / `Chatterbox-Multilingual-500M`, or `Maya2-Native-2.5B` |
| Voice Design | `Qwen3-TTS-12Hz-1.7B-VoiceDesign*` or `Maya1-3B` |

---

## API Issues

### 401 Unauthorized

A server bound to a network address requires its `IZWI_API_KEY`:
- Send `Authorization: Bearer <key>` or `x-api-key: <key>`.
- For `izwi` CLI commands, export `IZWI_API_KEY` in the shell that runs them.
- In the web UI, reload the page and enter the key when asked.

A loopback-bound server (the default) needs no key; if you still get `401`,
check you're connecting to the right server and that no proxy is interfering.

### 403 Cross-origin request rejected

The server rejects writes from web pages on other sites. If your own web app
calls the API, add its origin to `server.cors_origins` (or `IZWI_CORS_ORIGINS`).

### 404 Not Found

Check the endpoint URL:
- TTS: `POST /v1/audio/speech`
- Transcription: `POST /v1/audio/transcriptions`
- Chat: `POST /v1/chat/completions`

For the full route list, including preview first-party APIs, admin routes, and
realtime WebSockets, see the [API Reference](/api).

### 500 Internal Server Error

Check server logs:
```bash
izwi serve --log-level debug
```

Common causes:
- Model not loaded
- Invalid request format
- Insufficient memory

---

## Getting More Help

### Collect diagnostic information

```bash
izwi version --full
izwi status --detailed
```

### Check logs

```bash
izwi serve --log-level debug
```

### Report issues

Open an issue on GitHub with:
1. Izwi version (`izwi version --full`)
2. Operating system and version
3. Steps to reproduce
4. Error messages and logs

[GitHub Issues](https://github.com/izwi-ai/izwi/issues)

---

## See Also

- [Installation](/installation)
- [Getting Started](/getting-started)
- [CLI Reference](/cli)

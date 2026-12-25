#!/usr/bin/env python3
"""Service benchmark for izwi transcription on real speech, with a compare gate.

Drives `/v1/audio/transcriptions` one model at a time with clip sets built
from a directory of real-speech WAV files: `mix` is every clip `--repeats`
times (repeats lose a seeded 0-250 ms off the front, so no two requests of a
pass carry the same samples), `short` the first `--short-seconds` of each
clip, `long` the one `--long-file` in any format the server takes (`long:4`
sends four copies).

Closed loop (`--points set:concurrency`): the whole set, `--runs` times; a
record is the median run by audio seconds per second, plus every run. Open
loop (`--rates`): seeded Poisson arrivals over `mix` for `--rate-seconds`,
with `--rate-files N` beside N copies of the long file, kept in flight.
Every distinct clip first runs alone; each loaded run counts the transcripts
equal to the solo text of the same clip after whitespace normalisation. A
record's `errors`, `empty` and `parity_*` are totals over its runs.

Each run carries before/after deltas of the server's Prometheus counters
(ASR phase seconds, encoder batch rows and queue wait, engine batch rows),
nvidia-smi samples and host CPU where those exist. `--compare BASELINE.json`
(after a run, or with `--compare-only CURRENT.json`) prints the change per
matching record and exits 3 when one lost more than `--tolerance` of its
audio seconds per second. Standard library only. See
docs/dev/SERVING_BENCHMARK.md.
"""
import argparse
import contextlib
import datetime
import functools
import http.client
import io
import json
import mimetypes
import os
import pathlib
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor

SCHEMA = "izwi.asr_service_benchmark"
REGRESSION_EXIT = 3
NO_MATCH_EXIT = 2
MAX_TRIM_SECONDS = 0.25
FILES_LEAD_SECONDS = 2.0
PARITY_LIST_LIMIT = 10
SET_NAMES = ("mix", "short", "long")
DEFAULT_POINTS = "mix:1,mix:8,mix:32,mix:64,short:32"
GPU_QUERY = "utilization.gpu,utilization.memory,memory.used,power.draw"
HTTP_ERRORS = (OSError, ValueError, http.client.HTTPException)


# ----------------------------------------------------------------- clip sets

def read_sources(audio_dir):
    """Every *.wav of `audio_dir` in name order: stem, wave params, raw frames."""
    sources = []
    paths = pathlib.Path(audio_dir).expanduser().glob("*.wav")
    for path in sorted(paths, key=lambda item: item.name):
        with wave.open(str(path), "rb") as handle:
            params = handle.getparams()
            sources.append({"name": path.stem, "params": params, "pcm": handle.readframes(params.nframes)})
    return sources


def wav_bytes(params, pcm):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setparams(params)
        handle.writeframes(pcm)
    return buffer.getvalue()


def build_clip_set(set_name, sources, repeats, seed, max_seconds=None):
    """`repeats` passes over `sources`. The first pass is untrimmed; later
    passes drop a seeded 0-250 ms from the front. `max_seconds` then keeps
    only the head of each clip. The result is shuffled with the same seed."""
    rng = random.Random(seed)
    clips = []
    for repeat in range(repeats):
        for source in sources:
            params = source["params"]
            frame_bytes = params.sampwidth * params.nchannels
            trim_frames = 0
            if repeat:
                trim_frames = int(rng.uniform(0.0, MAX_TRIM_SECONDS) * params.framerate)
            pcm = source["pcm"][trim_frames * frame_bytes:]
            if max_seconds is not None:
                pcm = pcm[:int(max_seconds * params.framerate) * frame_bytes]
            clips.append({"id": f"{set_name}/{source['name']}#{repeat}",
                          "trim_secs": trim_frames / params.framerate,
                          "audio_secs": len(pcm) / (params.framerate * frame_bytes),
                          "wav": wav_bytes(params, pcm)})
    rng.shuffle(clips)
    return clips


def long_clip(path):
    """The `long` set: one file, sent byte for byte. The length of anything
    but a WAV file is unknown (None) until the server has decoded it."""
    path = pathlib.Path(path).expanduser()
    try:
        with wave.open(str(path), "rb") as handle:
            audio_secs = handle.getnframes() / handle.getframerate()
    except (wave.Error, EOFError):
        audio_secs = None
    return {"id": f"long/{path.stem}", "trim_secs": 0.0, "audio_secs": audio_secs, "wav": path.read_bytes(),
            "filename": path.name}


def parse_points(raw):
    """`mix:1,short:32` -> [("mix", 1), ("short", 32)]."""
    points = []
    for token in filter(None, (part.strip() for part in raw.split(","))):
        set_name, _, concurrency = token.partition(":")
        if set_name not in SET_NAMES or not concurrency.isdigit() or int(concurrency) < 1:
            raise ValueError(f"bad point {token!r}: expected SET:CONCURRENCY with SET in {SET_NAMES}")
        points.append((set_name, int(concurrency)))
    return points


# ---------------------------------------------------------------- statistics

def percentile(values, pct):
    """Linear-interpolation percentile, `pct` in [0, 100]; None when empty."""
    if not values:
        return None
    ordered = sorted(values)
    rank = (len(ordered) - 1) * pct / 100.0
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def median_run(runs):
    """Index of the run with the median audio seconds per second (the lower
    of the two middle runs when the count is even)."""
    order = sorted(range(len(runs)), key=lambda index: runs[index]["audio_s_per_s"] or 0.0)
    return order[(len(order) - 1) // 2]


def summarize_run(results, wall_s):
    """Client-side throughput, latency and counts of one run. Only completed
    requests count towards throughput."""
    done = [result for result in results if "error" not in result]
    errors = [result["error"] for result in results if "error" in result]
    latencies = [result["latency_s"] for result in done]
    audio_s = sum(result["audio_secs"] for result in done)
    run = {"requests": len(results), "completed": len(done), "errors": len(errors),
           "error": errors[0] if errors else None,
           "empty": sum(1 for result in done if not result["text"].strip()),
           "wall_s": round(wall_s, 3), "audio_s": round(audio_s, 1),
           "audio_s_per_s": round(audio_s / wall_s, 2) if wall_s > 0 else None,
           "req_per_s": round(len(done) / wall_s, 2) if wall_s > 0 else None}
    for name, pct in (("p50", 50), ("p95", 95), ("p99", 99)):
        value = percentile(latencies, pct)
        run[name] = None if value is None else round(value, 3)
    return run


# -------------------------------------------------------------------- parity

def normalize_text(text):
    return " ".join(text.split())


def parity_report(solo, results):
    """How many completed `results` equal the solo text of the same clip.
    `solo` maps clip id to text; clips without a solo text are not counted."""
    same, total, differing = 0, 0, []
    for result in results:
        reference = solo.get(result["clip"])
        if "error" in result or reference is None:
            continue
        total += 1
        if normalize_text(result["text"]) == normalize_text(reference):
            same += 1
        elif result["clip"] not in differing:
            differing.append(result["clip"])
    return {"parity_same": same, "parity_total": total, "parity_differing": differing[:PARITY_LIST_LIMIT]}


def point_record(identity, runs):
    """One output record: `identity`, the median run's figures, totals of
    errors, empty transcripts and parity over all runs, and every run."""
    middle = median_run(runs)
    record = dict(identity, **runs[middle])
    differing = []
    for run in runs:
        differing.extend(clip for clip in run["parity_differing"] if clip not in differing)
    for name in ("errors", "empty", "parity_same", "parity_total"):
        record[name] = sum(run[name] for run in runs)
    record.update({"parity_differing": differing[:PARITY_LIST_LIMIT], "median_run": middle, "runs": runs})
    return record


# ----------------------------------------------------------- server counters

_SAMPLE = re.compile(r"^(izwi_\w+)_(sum|count)(?:\{(.*)\})?\s+(\S+)$")
_LABEL = re.compile(r'(\w+)="((?:[^"\\]|\\.)*)"')
_MODEL_FAMILIES = {"izwi_asr_preparation_batch_rows": "encoder_rows",
                   "izwi_asr_encoder_queue_wait_seconds": "encoder_wait"}


def asr_counters(text, model):
    """The histogram sums and counts this benchmark reads from a Prometheus
    scrape, as a flat dict: `model`'s ASR phase and long-file stage seconds, encoder batch rows
    and encoder queue wait, and the engine's batch rows (one observation per
    engine step). A family the server does not export is simply absent."""
    counters = {}
    for line in text.splitlines():
        match = _SAMPLE.match(line.strip())
        if not match:
            continue
        family, suffix, labels, value = match.groups()
        labels = dict(_LABEL.findall(labels or ""))
        if family == "izwi_engine_batch_rows" and not labels:
            counters[f"engine_rows.{suffix}"] = float(value)
        elif labels.get("model") != model:
            continue
        elif family == "izwi_asr_long_file_seconds":
            counters[f"file.{labels.get('stage')}.{suffix}"] = float(value)
        elif family == "izwi_asr_phase_seconds":
            counters[f"phase.{labels.get('phase')}.{suffix}"] = float(value)
        elif family in _MODEL_FAMILIES:
            counters[f"{_MODEL_FAMILIES[family]}.{suffix}"] = float(value)
    return counters


def server_report(before, after):
    """The change between two `asr_counters` dicts as a run's `server`
    object. Figures of a family that is missing (or, for a mean, did not
    move) are None."""
    delta = {key: after[key] - before.get(key, 0.0) for key in after}

    def count(prefix):
        value = delta.get(prefix + ".count")
        return None if value is None else int(value)

    def mean(prefix, digits):
        return round(delta.get(prefix + ".sum", 0.0) / count(prefix), digits) if count(prefix) else None

    def by_label(family):
        return {key[len(family):-4]: {"seconds": round(delta[key], 4), "count": count(key[:-4])}
                for key in sorted(delta) if key.startswith(family) and key.endswith(".sum")}

    return {"phases": by_label("phase."), "file_stages": by_label("file."),
            "encoder_passes": count("encoder_rows"), "rows_per_pass": mean("encoder_rows", 2),
            "encoder_queue_waits": count("encoder_wait"), "encoder_queue_wait_mean_s": mean("encoder_wait", 4),
            "engine_steps": count("engine_rows"), "rows_per_step": mean("engine_rows", 2)}


# ----------------------------------------------------------------- host, GPU

def cpu_times():
    """(total, idle) jiffies from /proc/stat, or None where there is none."""
    try:
        with open("/proc/stat", encoding="ascii") as handle:
            fields = [int(value) for value in handle.readline().split()[1:]]
    except (OSError, ValueError):
        return None
    return sum(fields), fields[3] + fields[4]


def cpu_busy_pct(before, after):
    if before is None or after is None:
        return None
    return round(100.0 * (1.0 - (after[1] - before[1]) / max(after[0] - before[0], 1)), 1)


def gpu_summary(csv_text):
    """Mean utilisation, memory utilisation and power and the peak memory in
    use over nvidia-smi sample lines (all GPUs pooled); None without samples."""
    rows = []
    for line in csv_text.splitlines():
        try:
            rows.append([float(value) for value in line.split(",")][:4])
        except ValueError:
            continue
    rows = [row for row in rows if len(row) == 4]
    if not rows:
        return {"gpu_util": None, "gpu_mem_util": None, "gpu_memory_mib": None, "gpu_power_w": None}
    return {"gpu_util": round(statistics.mean(row[0] for row in rows), 1),
            "gpu_mem_util": round(statistics.mean(row[1] for row in rows), 1),
            "gpu_memory_mib": max(row[2] for row in rows),
            "gpu_power_w": round(statistics.mean(row[3] for row in rows))}


@contextlib.contextmanager
def gpu_sampling(report):
    """Samples nvidia-smi every 200 ms while the block runs, then fills
    `report` with `gpu_summary`; all None when the tool is not installed."""
    report.update(gpu_summary(""))
    if not shutil.which("nvidia-smi"):
        yield
        return
    command = ["nvidia-smi", f"--query-gpu={GPU_QUERY}", "--format=csv,noheader,nounits", "-lms", "200"]
    with tempfile.TemporaryFile("w+") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.DEVNULL)
        try:
            yield
        finally:
            process.terminate()
            process.wait()
            log.seek(0)
            report.update(gpu_summary(log.read()))


# ------------------------------------------------------------------ requests

def request_fields(model, words, language, stream):
    """The form fields of one transcription request, in order."""
    fields = [("model", model)]
    if language and language != "auto":
        fields.append(("language", language))
    if words:
        fields += [("response_format", "verbose_json"), ("timestamp_granularities[]", "word")]
    if stream:
        fields.append(("stream", "true"))
    return fields


def multipart(fields, payload, filename="a.wav"):
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
             for name, value in fields]
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                 f"Content-Type: {mimetypes.guess_type(filename)[0] or 'application/octet-stream'}\r\n\r\n".encode())
    parts += [payload, f"\r\n--{boundary}--\r\n".encode()]
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def stream_text(body):
    """The `text` of a streamed (SSE) response's `transcript.text.done`
    event. An error event, or a stream that ends without it, is a ValueError."""
    for line in body.splitlines():
        if not line.startswith("data:") or not line[5:].strip().startswith("{"):
            continue
        event = json.loads(line[5:])
        if event.get("type") == "transcript.text.done":
            return event.get("text") or ""
        if event.get("type") == "error":
            break
    raise ValueError(f"no transcript.text.done event in the stream: {body[-160:]!r}")


def transcribe(config, model, words, clip):
    """One request. Never raises: the result has `text` or `error`."""
    body, content_type = multipart(
        request_fields(model, words, config["language"], config["stream"]), clip["wav"],
        clip.get("filename", "a.wav"))
    headers = dict(config["headers"], **{"Content-Type": content_type})
    request = urllib.request.Request(config["base"] + "/v1/audio/transcriptions", data=body,
                                     headers=headers, method="POST")
    result = {"clip": clip["id"], "audio_secs": clip["audio_secs"]}
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=config["timeout"]) as response:
            raw = response.read().decode("utf-8", "replace")
        result["latency_s"] = time.monotonic() - started
        result["text"] = stream_text(raw) if config["stream"] else json.loads(raw).get("text") or ""
    except urllib.error.HTTPError as error:
        result["error"] = f"HTTP {error.code}: {error.read(200).decode('utf-8', 'replace')}"
    except HTTP_ERRORS as error:
        result["error"] = f"{type(error).__name__}: {error}"[:200]
    result.setdefault("latency_s", time.monotonic() - started)
    return result


def measure_long_clip(config, model, clip):
    """Fills in the length of a long file only the server can decode."""
    if clip["audio_secs"] is not None:
        return
    body, content_type = multipart([("model", model), ("response_format", "verbose_json")], clip["wav"],
                                   clip["filename"])
    request = urllib.request.Request(config["base"] + "/v1/audio/transcriptions", data=body,
                                     headers=dict(config["headers"], **{"Content-Type": content_type}), method="POST")
    with urllib.request.urlopen(request, timeout=config["timeout"]) as response:
        clip["audio_secs"] = float(json.loads(response.read())["duration"])


def fetch(config, path, method="GET", timeout=20):
    request = urllib.request.Request(config["base"] + path, headers=config["headers"], method=method)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


def scrape(config, model):
    """The benchmark's counters now; empty when the server has no metrics."""
    try:
        return asr_counters(fetch(config, "/internal/metrics/prometheus"), model)
    except HTTP_ERRORS:
        return {}


def admin(config, model, verb):
    """POST /v1/admin/models/<model>/<verb>; a failure is printed, not raised."""
    try:
        fetch(config, f"/v1/admin/models/{urllib.parse.quote(model, safe='')}/{verb}", "POST", 900)
    except HTTP_ERRORS as error:
        print(f"admin {verb} {model}: {error}", file=sys.stderr, flush=True)


def server_info(config):
    """`version` and `build_git_sha` of /v1/health; None where missing."""
    try:
        health = json.loads(fetch(config, "/v1/health"))
        return {"version": health.get("version"),
                "build_git_sha": (health.get("runtime") or {}).get("build_git_sha")}
    except HTTP_ERRORS + (AttributeError,):
        return {"version": None, "build_git_sha": None}


# ---------------------------------------------------------------------- load

def run_closed_loop(send, items, concurrency):
    """`send(clip)` for every item, at most `concurrency` in flight."""
    started = time.monotonic()
    with ThreadPoolExecutor(concurrency) as pool:
        results = list(pool.map(send, items))
    return results, time.monotonic() - started, {}


def poisson_schedule(rate, seconds, rng):
    """Arrival offsets of a Poisson process at `rate` per second, in seconds
    from the start, up to `seconds`."""
    offsets = []
    when = rng.expovariate(rate)
    while when < seconds:
        offsets.append(when)
        when += rng.expovariate(rate)
    return offsets


def run_open_loop(send, items, offsets):
    """`send` at each offset, cycling `items`, never waiting for a response
    before the next arrival. Also reports the most requests in flight."""
    results = [None] * len(offsets)
    lock = threading.Lock()
    flight = {"now": 0, "max": 0}
    threads = []

    def worker(slot):
        try:
            results[slot] = send(items[slot % len(items)])
        finally:
            with lock:
                flight["now"] -= 1

    started = time.monotonic()
    for slot, offset in enumerate(offsets):
        delay = started + offset - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        with lock:
            flight["now"] += 1
            flight["max"] = max(flight["max"], flight["now"])
        threads.append(threading.Thread(target=worker, args=(slot,), daemon=True))
        threads[-1].start()
    for thread in threads:
        thread.join()
    return results, time.monotonic() - started, {"max_in_flight": flight["max"]}


def run_beside_files(send, items, offsets, long_file, files):
    """`run_open_loop` with `files` copies of `long_file` in flight from two
    seconds before the first arrival until the last answer. The results are
    the arrivals' alone; the files are reported as extra fields."""
    done = []
    stop = threading.Event()

    def keep_sending():
        while not stop.is_set():
            done.append(send(long_file))

    threads = [threading.Thread(target=keep_sending, daemon=True) for _ in range(files)]
    for thread in threads:
        thread.start()
    time.sleep(FILES_LEAD_SECONDS)
    results, wall_s, extra = run_open_loop(send, items, offsets)
    stop.set()
    for thread in threads:
        thread.join()
    walls = [result["latency_s"] for result in done if "text" in result]
    extra.update(files_done=len(walls), files_failed=len(done) - len(walls),
                 file_p50=percentile(walls, 50), file_max=max(walls, default=None))
    return results, wall_s, extra


def measured_run(config, model, solo, load):
    """One run of `load()` (results, wall seconds, extra fields) between two
    counter scrapes, with the GPU and CPU samplers on."""
    counters = scrape(config, model)
    cpu, gpu = cpu_times(), {}
    with gpu_sampling(gpu):
        results, wall_s, extra = load()
    run = dict(summarize_run(results, wall_s), **extra)
    run.update(parity_report(solo, results))
    run.update(gpu, host_cpu_pct=cpu_busy_pct(cpu, cpu_times()))
    run["server"] = server_report(counters, scrape(config, model))
    return run


def solo_pass(send, clips):
    """Every distinct clip alone, in order: clip id -> text, or None when
    the request failed."""
    texts = {}
    for clip in clips:
        if clip["id"] not in texts:
            texts[clip["id"]] = send(clip).get("text")
    return texts


# ------------------------------------------------------------------- compare

def record_key(record):
    """What makes two records the same measurement."""
    key = f"{record['model']} {record['point']} words={int(bool(record.get('words')))}"
    if record.get("stream"):
        key += " stream"
    if record.get("language") not in (None, "auto"):
        key += f" lang={record['language']}"
    return key


def relative_change(baseline, current):
    if not baseline or current is None:
        return None
    return (current - baseline) / baseline


def compare_records(baseline, current, tolerance):
    """One row per record present in both lists (matched by `record_key`),
    and the keys present in only one. A record regresses when its audio
    seconds per second fell by more than `tolerance` (a fraction), or it has
    none where the baseline had some."""
    base = {record_key(record): record for record in baseline}
    rows = []
    for record in current:
        old = base.get(record_key(record))
        if old is None:
            continue
        before, after = old.get("audio_s_per_s"), record.get("audio_s_per_s")
        rows.append({"key": record_key(record),
                     "baseline_audio_s_per_s": before, "audio_s_per_s": after,
                     "audio_change": relative_change(before, after),
                     "baseline_p95": old.get("p95"), "p95": record.get("p95"),
                     "p95_change": relative_change(old.get("p95"), record.get("p95")),
                     "regressed": bool(before) and (after is None or after < before * (1.0 - tolerance))})
    unmatched = sorted(set(base) ^ {record_key(record) for record in current})
    return rows, unmatched


def cell(value, spec):
    return "-" if value is None else format(value, spec)


def gate(baseline, current, tolerance, out=None):
    """Prints the comparison of two record lists. Returns the exit code: 0,
    3 when a record regressed, 2 when no record of the two lists matches."""
    rows, unmatched = compare_records(baseline, current, tolerance)
    for row in rows:
        print(f"{row['key']}: audio s/s {cell(row['baseline_audio_s_per_s'], '.2f')} -> "
              f"{cell(row['audio_s_per_s'], '.2f')} ({cell(row['audio_change'], '+.1%')}), "
              f"p95 {cell(row['baseline_p95'], '.3f')} -> {cell(row['p95'], '.3f')} s "
              f"({cell(row['p95_change'], '+.1%')})" + ("  REGRESSION" if row["regressed"] else ""), file=out)
    for key in unmatched:
        print(f"in one file only: {key}", file=out)
    regressed = sum(row["regressed"] for row in rows)
    print(f"compare: {len(rows)} records matched, {regressed} lost more than {tolerance:.0%} audio s/s", file=out)
    if not rows:
        return NO_MATCH_EXIT
    return REGRESSION_EXIT if regressed else 0


def load_records(path):
    with open(path, encoding="utf-8") as handle:
        document = json.load(handle)
    if not isinstance(document, dict) or not isinstance(document.get("records"), list):
        raise ValueError(f"{path}: not a {SCHEMA} result (no `records` list)")
    return document["records"]


# ---------------------------------------------------------------------- main

TABLE_HEADER = (f"{'model':<28} {'point':<9} w {'audio s/s':>9} {'req/s':>7} {'p50':>7} {'p95':>7} "
                f"{'p99':>7} {'err':>4} {'empty':>5} {'parity':>9}")


def table_line(record):
    parity = f"{record['parity_same']}/{record['parity_total']}"
    line = (f"{record['model']:<28} {record['point']:<9} {int(record['words'])} "
            f"{cell(record['audio_s_per_s'], '.2f'):>9} {cell(record['req_per_s'], '.2f'):>7} "
            f"{cell(record['p50'], '.3f'):>7} {cell(record['p95'], '.3f'):>7} {cell(record['p99'], '.3f'):>7} "
            f"{record['errors']:>4} {record['empty']:>5} {parity:>9}")
    if record["kind"] == "rate":
        line += f"  max in flight {record['max_in_flight']}"
        if record.get("files"):
            line += f"  files {record['files_done']} p50 {cell(record['file_p50'], '.2f')} s"
    return line


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", default="http://127.0.0.1:8080", help="server base URL")
    parser.add_argument("--models", help="comma-separated model ids, benchmarked one at a time")
    parser.add_argument("--out", help="write the JSON result here (rewritten after every record)")
    parser.add_argument("--audio-dir", help="directory of real-speech WAV clips")
    parser.add_argument("--long-file", help="one audio file for the `long` set")
    parser.add_argument("--api-key", default=os.environ.get("IZWI_BENCH_API_KEY"), help="bearer token")
    parser.add_argument("--points", default=DEFAULT_POINTS, help="closed-loop SET:CONCURRENCY points")
    parser.add_argument("--runs", type=int, default=3, help="runs per closed-loop point (default 3)")
    parser.add_argument("--rates", default="", help="open loop: comma-separated requests/s over `mix`")
    parser.add_argument("--rate-seconds", type=float, default=60.0, help="seconds of arrivals per rate (default 60)")
    parser.add_argument("--rate-files", type=int, default=0,
                        help="copies of --long-file kept in flight during the rates (default 0)")
    parser.add_argument("--repeats", type=int, default=4, help="passes over the clips per set (default 4)")
    parser.add_argument("--short-seconds", type=float, default=5.0, help="clip length of `short` (default 5.0)")
    parser.add_argument("--seed", type=int, default=23, help="seed of trims, shuffles and arrivals (default 23)")
    parser.add_argument("--words", default="0,1", help="0, 1 or 0,1: without/with word timestamps (default 0,1)")
    parser.add_argument("--language", default="auto", help="`auto` (no language field) or a language code")
    parser.add_argument("--stream", action="store_true", help="send stream=true and read the event stream")
    parser.add_argument("--keep-loaded", action="store_true", help="do not unload a model after its points")
    parser.add_argument("--timeout", type=float, default=1800.0, help="seconds per request (default 1800)")
    parser.add_argument("--compare", metavar="BASELINE.json", help="compare with this earlier result")
    parser.add_argument("--compare-only", metavar="CURRENT.json", help="with --compare: run nothing, compare this")
    parser.add_argument("--tolerance", type=float, default=0.05, help="accepted loss of audio s/s (default 0.05)")
    args = parser.parse_args(argv)
    if args.compare_only:
        if not args.compare:
            parser.error("--compare-only needs --compare BASELINE.json")
        return args
    for flag in ("models", "out", "audio_dir"):
        if not getattr(args, flag):
            parser.error(f"--{flag.replace('_', '-')} is required")
    try:
        args.point_list = parse_points(args.points)
        args.rate_list = [float(rate) for rate in args.rates.split(",") if rate.strip()]
        args.word_list = [bool(int(flag)) for flag in args.words.split(",") if flag.strip()]
    except ValueError as error:
        parser.error(str(error))
    if any(rate <= 0 for rate in args.rate_list) or args.runs < 1 or args.repeats < 1:
        parser.error("--rates, --runs and --repeats must be positive")
    if args.rate_files < 0 or (args.rate_files and not args.rate_list):
        parser.error("--rate-files needs --rates and a positive number")
    if (args.rate_files or any(name == "long" for name, _ in args.point_list)) and not args.long_file:
        parser.error("a `long` point and --rate-files need --long-file")
    return args


def build_clip_sets(args):
    """The clip sets the points and rates use, by name."""
    needed = {name for name, _ in args.point_list} | ({"mix"} if args.rate_list else set())
    clip_sets = {}
    if needed & {"mix", "short"}:
        sources = read_sources(args.audio_dir)
        if not sources:
            raise ValueError(f"no *.wav files in {args.audio_dir}")
        for name, seconds in (("mix", None), ("short", args.short_seconds)):
            if name in needed:
                clip_sets[name] = build_clip_set(name, sources, args.repeats, args.seed, seconds)
    if "long" in needed or args.rate_files:
        clip_sets["long"] = [long_clip(args.long_file)]
    return clip_sets


def benchmark_model(config, args, clip_sets, model, emit):
    """Loads `model`, then for each word-timestamp setting runs the solo
    pass (which also warms the model: nothing in it is timed), the points
    and the rates; unloads it unless told to keep it. Returns the load time
    in seconds."""
    started = time.monotonic()
    admin(config, model, "load")
    load_s = round(time.monotonic() - started, 1)
    for clip in clip_sets.get("long", []):
        measure_long_clip(config, model, clip)
    for words in args.word_list:
        identity = {"model": model, "words": words, "language": args.language, "stream": args.stream}
        send = functools.partial(transcribe, config, model, words)
        solo = {}
        for set_name, clips in clip_sets.items():
            texts = solo_pass(send, clips)
            solo.update(texts)
            failed = sum(text is None for text in texts.values())
            if failed:
                print(f"solo {model} words={int(words)} {set_name}: {failed} clips failed and are left "
                      "out of parity", file=sys.stderr, flush=True)
        for set_name, concurrency in args.point_list:
            items = clip_sets[set_name] * (concurrency if set_name == "long" else 1)
            load = functools.partial(run_closed_loop, send, items, concurrency)
            runs = [measured_run(config, model, solo, load) for _ in range(args.runs)]
            emit(point_record(dict(identity, kind="closed", point=f"{set_name}:{concurrency}",
                                   set=set_name, concurrency=concurrency), runs))
        for index, rate in enumerate(args.rate_list):
            offsets = poisson_schedule(rate, args.rate_seconds, random.Random(args.seed + 1000 * (index + 1)))
            load = functools.partial(run_open_loop, send, clip_sets["mix"], offsets)
            point = f"rate:{rate:g}"
            if args.rate_files:
                load = functools.partial(run_beside_files, send, clip_sets["mix"], offsets,
                                         clip_sets["long"][0], args.rate_files)
                point += f"+long:{args.rate_files}"
            run = measured_run(config, model, solo, load)
            run.update(offered=len(offsets), achieved_rate=run["req_per_s"])
            emit(point_record(dict(identity, kind="rate", point=point, set="mix", rate=rate,
                                   rate_seconds=args.rate_seconds, files=args.rate_files), [run]))
    if not args.keep_loaded:
        admin(config, model, "unload")
    return load_s


def main(argv=None):
    args = parse_args(argv)
    baseline = load_records(args.compare) if args.compare else None
    if args.compare_only:
        return gate(baseline, load_records(args.compare_only), args.tolerance)

    config = {"base": args.base.rstrip("/"), "timeout": args.timeout, "language": args.language,
              "stream": args.stream,
              "headers": {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}}
    clip_sets = build_clip_sets(args)
    meta = {"schema": SCHEMA, "schema_version": 1,
            "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "args": {key: value for key, value in vars(args).items() if key != "api_key"},
            "server": server_info(config),
            "clip_sets": {name: {"clips": len(clips), "audio_s": round(sum(c["audio_secs"] or 0.0 for c in clips), 1)}
                          for name, clips in clip_sets.items()},
            "model_load_s": {}}
    result = {"meta": meta, "records": []}

    def emit(record=None):
        if record is not None:
            result["records"].append(record)
            print(table_line(record), flush=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=1)

    print(TABLE_HEADER, flush=True)
    for model in filter(None, (name.strip() for name in args.models.split(","))):
        meta["model_load_s"][model] = benchmark_model(config, args, clip_sets, model, emit)
        emit()
    return 0 if baseline is None else gate(baseline, result["records"], args.tolerance)


if __name__ == "__main__":
    sys.exit(main())

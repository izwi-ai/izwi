#!/usr/bin/env python3
"""Unit tests for run-asr-service-benchmark.py: clip sets, statistics,
Prometheus counter deltas, parity, the Poisson schedule, the compare gate,
and end-to-end runs against a local fake server that can corrupt a response
whenever requests overlap, the way a batching bug would."""
import contextlib
import http.server
import importlib.util
import io
import json
import pathlib
import random
import tempfile
import threading
import time
import unittest
import unittest.mock
import wave
import zlib

spec = importlib.util.spec_from_file_location(
    "asr_service_benchmark", pathlib.Path(__file__).with_name("run-asr-service-benchmark.py"))
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)

MODEL = "fake-asr"


def write_wav(path, rate, secs, channels=1, seed=0):
    """Seeded 16-bit noise, so any two cuts of it differ."""
    rng = random.Random(seed)
    frames = b"".join(rng.randint(-9000, 9000).to_bytes(2, "little", signed=True)
                      for _ in range(int(rate * secs) * channels))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(frames)


class AudioDir(unittest.TestCase):
    """A directory of three clips: 8 s at 16 kHz, 6 s at 8 kHz, 3 s stereo."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = pathlib.Path(self.tmp.name)
        write_wav(self.dir / "b-eight.wav", 16_000, 8.0, seed=1)
        write_wav(self.dir / "a-six.wav", 8_000, 6.0, seed=2)
        write_wav(self.dir / "c-stereo.wav", 16_000, 3.0, channels=2, seed=3)
        (self.dir / "notes.txt").write_text("not audio")
        self.sources = bench.read_sources(self.dir)


class ClipSets(AudioDir):
    def test_sources_are_the_wavs_in_name_order(self):
        self.assertEqual([source["name"] for source in self.sources], ["a-six", "b-eight", "c-stereo"])

    def test_mix_is_deterministic_under_the_seed(self):
        first = bench.build_clip_set("mix", self.sources, 4, 23)
        again = bench.build_clip_set("mix", self.sources, 4, 23)
        other = bench.build_clip_set("mix", self.sources, 4, 24)
        self.assertEqual(first, again)
        self.assertNotEqual([clip["trim_secs"] for clip in first], [clip["trim_secs"] for clip in other])
        self.assertEqual(len(first), 12, "every clip, four times")
        built = [f"mix/{name}#{repeat}" for repeat in range(4) for name in ("a-six", "b-eight", "c-stereo")]
        self.assertCountEqual([clip["id"] for clip in first], built)
        self.assertNotEqual([clip["id"] for clip in first], built, "shuffled")

    def test_repeats_are_trimmed_differently_and_the_first_pass_is_whole(self):
        clips = bench.build_clip_set("mix", self.sources, 4, 23)
        whole = {"mix/a-six#0": 6.0, "mix/b-eight#0": 8.0, "mix/c-stereo#0": 3.0}
        for clip in clips:
            if clip["id"] in whole:
                self.assertEqual((clip["trim_secs"], clip["audio_secs"]), (0.0, whole[clip["id"]]))
            else:
                self.assertTrue(0.0 < clip["trim_secs"] <= bench.MAX_TRIM_SECONDS, clip["trim_secs"])
        trims = [clip["trim_secs"] for clip in clips if clip["id"].startswith("mix/b-eight#")]
        self.assertEqual(len(set(trims)), 4, "each repeat of a clip has its own trim")
        self.assertEqual(len({clip["wav"] for clip in clips}), 12, "no two requests carry the same samples")

    def test_clips_are_valid_wavs_of_the_source_format(self):
        for clip in bench.build_clip_set("mix", self.sources, 2, 23):
            with wave.open(io.BytesIO(clip["wav"]), "rb") as handle:
                self.assertAlmostEqual(handle.getnframes() / handle.getframerate(), clip["audio_secs"])
                self.assertEqual(handle.getnchannels(), 2 if "c-stereo" in clip["id"] else 1)
                self.assertEqual(handle.getframerate(), 8_000 if "a-six" in clip["id"] else 16_000)

    def test_short_keeps_the_head_of_each_clip(self):
        short = bench.build_clip_set("short", self.sources, 4, 23, max_seconds=5.0)
        mix = {clip["id"].split("/")[1]: clip for clip in bench.build_clip_set("mix", self.sources, 4, 23)}
        self.assertEqual(len(short), 12)
        for clip in short:
            if "c-stereo" in clip["id"]:
                self.assertLessEqual(clip["audio_secs"], 3.0, "a clip shorter than the cut is used whole")
                self.assertGreater(clip["audio_secs"], 3.0 - bench.MAX_TRIM_SECONDS)
            else:
                self.assertEqual(clip["audio_secs"], 5.0)
            full = mix[clip["id"].split("/")[1]]
            self.assertEqual(clip["trim_secs"], full["trim_secs"], "the same trims as mix")
            with wave.open(io.BytesIO(clip["wav"]), "rb") as head, wave.open(io.BytesIO(full["wav"]), "rb") as body:
                self.assertEqual(head.readframes(head.getnframes()), body.readframes(head.getnframes()))

    def test_long_clip_is_the_file_itself(self):
        clip = bench.long_clip(self.dir / "b-eight.wav")
        self.assertEqual((clip["id"], clip["audio_secs"]), ("long/b-eight", 8.0))
        self.assertEqual(clip["wav"], (self.dir / "b-eight.wav").read_bytes())

    def test_points_parse_and_reject_unknown_sets(self):
        self.assertEqual(bench.parse_points("mix:1, short:32,long:4,"), [("mix", 1), ("short", 32), ("long", 4)])
        for bad in ("5s:1", "mix", "mix:0", "mix:two"):
            with self.assertRaises(ValueError, msg=bad):
                bench.parse_points(bad)


class Statistics(unittest.TestCase):
    def test_percentile_interpolates(self):
        values = [4.0, 1.0, 3.0, 2.0]
        self.assertEqual(bench.percentile(values, 0), 1.0)
        self.assertEqual(bench.percentile(values, 50), 2.5)
        self.assertAlmostEqual(bench.percentile(values, 95), 3.85)
        self.assertEqual(bench.percentile(values, 100), 4.0)
        self.assertEqual(bench.percentile([7.0], 99), 7.0)
        self.assertIsNone(bench.percentile([], 50))

    def test_median_run_is_the_middle_by_throughput(self):
        runs = [{"audio_s_per_s": 30.0}, {"audio_s_per_s": 10.0}, {"audio_s_per_s": 20.0}]
        self.assertEqual(bench.median_run(runs), 2)
        self.assertEqual(bench.median_run(runs[:2]), 1, "the lower of two")
        self.assertEqual(bench.median_run([{"audio_s_per_s": None}]), 0)

    def test_run_summary_counts_only_completed_requests(self):
        results = [
            {"clip": "a", "audio_secs": 10.0, "latency_s": 1.0, "text": "one two"},
            {"clip": "b", "audio_secs": 20.0, "latency_s": 3.0, "text": "  "},
            {"clip": "c", "audio_secs": 30.0, "latency_s": 9.0, "error": "HTTP 503: busy"},
        ]
        run = bench.summarize_run(results, 4.0)
        self.assertEqual((run["requests"], run["completed"], run["errors"], run["empty"]), (3, 2, 1, 1))
        self.assertEqual((run["audio_s_per_s"], run["req_per_s"]), (7.5, 0.5))
        self.assertEqual((run["p50"], run["p95"], run["p99"]), (2.0, 2.9, 2.98))
        self.assertEqual(run["error"], "HTTP 503: busy")
        failed = bench.summarize_run(results[2:], 4.0)
        self.assertEqual((failed["audio_s_per_s"], failed["p95"]), (0.0, None))


def scrape_text(model, encoder_passes, encoder_rows, waits, wait_seconds, steps, rows, with_wait=True):
    lines = [
        "# TYPE izwi_asr_phase_seconds histogram",
        f'izwi_asr_phase_seconds_bucket{{model="{model}",phase="encoder",le="0.1"}} 1',
        f'izwi_asr_phase_seconds_sum{{model="{model}",phase="encoder"}} {encoder_passes * 0.25}',
        f'izwi_asr_phase_seconds_count{{model="{model}",phase="encoder"}} {encoder_passes}',
        f'izwi_asr_phase_seconds_sum{{model="{model}",phase="decode"}} {steps * 0.01}',
        f'izwi_asr_phase_seconds_count{{model="{model}",phase="decode"}} {steps}',
        'izwi_asr_phase_seconds_sum{model="another",phase="encoder"} 999',
        'izwi_asr_phase_seconds_count{model="another",phase="encoder"} 999',
        f'izwi_asr_preparation_batch_rows_sum{{model="{model}"}} {encoder_rows}',
        f'izwi_asr_preparation_batch_rows_count{{model="{model}"}} {encoder_passes}',
        f"izwi_engine_batch_rows_sum {rows}",
        f"izwi_engine_batch_rows_count {steps}",
        'izwi_engine_batch_rows_bucket{le="4"} 3',
        "izwi_engine_batch_tokens_sum 12345",
    ]
    if with_wait:
        lines += [f'izwi_asr_encoder_queue_wait_seconds_sum{{model="{model}"}} {wait_seconds}',
                  f'izwi_asr_encoder_queue_wait_seconds_count{{model="{model}"}} {waits}']
    return "\n".join(lines) + "\n"


class ServerCounters(unittest.TestCase):
    def test_counters_are_this_models_and_the_engines(self):
        counters = bench.asr_counters(scrape_text(MODEL, 4, 10, 10, 0.5, 20, 60), MODEL)
        self.assertEqual(counters, {
            "phase.encoder.sum": 1.0, "phase.encoder.count": 4.0,
            "phase.decode.sum": 0.2, "phase.decode.count": 20.0,
            "encoder_rows.sum": 10.0, "encoder_rows.count": 4.0,
            "encoder_wait.sum": 0.5, "encoder_wait.count": 10.0,
            "engine_rows.sum": 60.0, "engine_rows.count": 20.0,
        })

    def test_report_is_the_delta_between_two_scrapes(self):
        before = bench.asr_counters(scrape_text(MODEL, 4, 10, 10, 0.5, 20, 60), MODEL)
        after = bench.asr_counters(scrape_text(MODEL, 8, 42, 42, 2.1, 30, 200), MODEL)
        self.assertEqual(bench.server_report(before, after), {
            "phases": {"decode": {"seconds": 0.1, "count": 10}, "encoder": {"seconds": 1.0, "count": 4}},
            "file_stages": {},
            "encoder_passes": 4, "rows_per_pass": 8.0,
            "encoder_queue_waits": 32, "encoder_queue_wait_mean_s": 0.05,
            "engine_steps": 10, "rows_per_step": 14.0,
        })

    def test_long_file_stages_are_reported_by_stage(self):
        def scrape(files):
            return bench.asr_counters(
                f'izwi_asr_long_file_seconds_sum{{model="{MODEL}",stage="decode"}} {files * 1.5}\n'
                f'izwi_asr_long_file_seconds_count{{model="{MODEL}",stage="decode"}} {files}\n', MODEL)
        self.assertEqual(bench.server_report(scrape(2), scrape(4))["file_stages"],
                         {"decode": {"seconds": 3.0, "count": 2}})

    def test_a_missing_family_is_none_not_a_failure(self):
        before = bench.asr_counters(scrape_text(MODEL, 4, 10, 0, 0, 20, 60, with_wait=False), MODEL)
        after = bench.asr_counters(scrape_text(MODEL, 8, 42, 0, 0, 30, 200, with_wait=False), MODEL)
        report = bench.server_report(before, after)
        self.assertIsNone(report["encoder_queue_waits"])
        self.assertIsNone(report["encoder_queue_wait_mean_s"])
        self.assertEqual((report["encoder_passes"], report["engine_steps"]), (4, 10))

    def test_no_metrics_endpoint_and_an_idle_family(self):
        empty = bench.server_report({}, {})
        self.assertEqual((empty["phases"], empty["file_stages"]), ({}, {}))
        self.assertTrue(all(empty[key] is None for key in empty if key not in ("phases", "file_stages")))
        same = bench.asr_counters(scrape_text(MODEL, 4, 10, 10, 0.5, 20, 60), MODEL)
        idle = bench.server_report(same, same)
        self.assertEqual((idle["encoder_passes"], idle["rows_per_pass"]), (0, None))

    def test_host_and_gpu_summaries(self):
        self.assertEqual(bench.cpu_busy_pct((1000, 900), (2000, 1400)), 50.0)
        self.assertIsNone(bench.cpu_busy_pct(None, (2000, 1400)))
        gpu = bench.gpu_summary("40, 10, 9000, 150.5\n60, 20, 9500, 170.5\n[N/A], 1, 2, 3\n")
        self.assertEqual(gpu, {"gpu_util": 50.0, "gpu_mem_util": 15.0, "gpu_memory_mib": 9500.0, "gpu_power_w": 160})
        self.assertTrue(all(value is None for value in bench.gpu_summary("").values()))


class Parity(unittest.TestCase):
    def test_whitespace_is_normalised_and_nothing_else(self):
        solo = {"a": "Hello  world.\n", "b": "one two", "c": "three"}
        results = [{"clip": "a", "text": " Hello world. "}, {"clip": "b", "text": "One two"},
                   {"clip": "c", "error": "HTTP 500"}, {"clip": "unknown", "text": "x"}]
        self.assertEqual(bench.parity_report(solo, results),
                         {"parity_same": 1, "parity_total": 2, "parity_differing": ["b"]})

    def test_a_clip_whose_solo_request_failed_is_not_counted(self):
        report = bench.parity_report({"a": None}, [{"clip": "a", "text": "x"}])
        self.assertEqual((report["parity_same"], report["parity_total"]), (0, 0))

    def test_differing_clips_are_listed_once_and_capped(self):
        solo = {f"clip{index}": "right" for index in range(15)}
        results = [{"clip": f"clip{index % 15}", "text": "wrong"} for index in range(30)]
        report = bench.parity_report(solo, results)
        self.assertEqual((report["parity_same"], report["parity_total"]), (0, 30))
        self.assertEqual(report["parity_differing"], [f"clip{index}" for index in range(10)])

    def test_solo_pass_asks_once_per_distinct_clip(self):
        asked = []

        def send(clip):
            asked.append(clip["id"])
            return {"error": "HTTP 500"} if clip["id"] == "b" else {"text": clip["id"].upper()}

        texts = bench.solo_pass(send, [{"id": "a"}, {"id": "b"}, {"id": "a"}, {"id": "b"}])
        self.assertEqual((texts, asked), ({"a": "A", "b": None}, ["a", "b"]))

    def test_a_record_is_the_median_run_with_counts_over_all_runs(self):
        def run(rate, errors, same, differing):
            return {"audio_s_per_s": rate, "p95": 100.0 / rate, "errors": errors, "empty": 1,
                    "parity_same": same, "parity_total": 4, "parity_differing": differing}

        runs = [run(30.0, 0, 4, []), run(10.0, 2, 2, ["x", "y"]), run(20.0, 0, 3, ["y"])]
        record = bench.point_record({"model": MODEL, "point": "mix:8"}, runs)
        self.assertEqual((record["median_run"], record["audio_s_per_s"], record["p95"]), (2, 20.0, 5.0))
        self.assertEqual((record["errors"], record["empty"]), (2, 3))
        self.assertEqual((record["parity_same"], record["parity_total"]), (9, 12))
        self.assertEqual(record["parity_differing"], ["x", "y"])
        self.assertEqual(record["runs"], runs)


class Requests(unittest.TestCase):
    def test_fields_follow_the_flags(self):
        self.assertEqual(bench.request_fields("m", False, "auto", False), [("model", "m")])
        self.assertEqual(bench.request_fields("m", True, "en", True), [
            ("model", "m"), ("language", "en"), ("response_format", "verbose_json"),
            ("timestamp_granularities[]", "word"), ("stream", "true")])

    def test_stream_text_is_the_done_event(self):
        body = ('data: {"type":"transcript.text.delta","delta":"hel"}\n\n'
                'data: {"type":"transcript.text.done","text":"hello there"}\n\ndata: [DONE]\n\n')
        self.assertEqual(bench.stream_text(body), "hello there")
        for broken in ('data: {"type":"transcript.text.delta","delta":"hel"}\n\n',
                       'data: {"type":"error","error":{"message":"boom"}}\n\n'):
            with self.assertRaises(ValueError):
                bench.stream_text(broken)


class Schedule(unittest.TestCase):
    def test_poisson_schedule_is_seeded_and_bounded(self):
        offsets = bench.poisson_schedule(8.0, 60.0, random.Random(5))
        self.assertEqual(offsets, bench.poisson_schedule(8.0, 60.0, random.Random(5)))
        self.assertNotEqual(offsets, bench.poisson_schedule(8.0, 60.0, random.Random(6)))
        self.assertEqual(offsets, sorted(offsets))
        self.assertTrue(0.0 < offsets[0] and offsets[-1] < 60.0)
        self.assertTrue(480 - 4 * 480 ** 0.5 < len(offsets) < 480 + 4 * 480 ** 0.5, len(offsets))

    def test_open_loop_does_not_wait_for_responses(self):
        def send(clip):
            time.sleep(0.2)
            return {"clip": clip}

        results, wall_s, extra = bench.run_open_loop(send, ["a", "b"], [0.0, 0.01, 0.02, 0.03, 0.04])
        self.assertEqual([result["clip"] for result in results], ["a", "b", "a", "b", "a"])
        self.assertEqual(extra, {"max_in_flight": 5})
        self.assertLess(wall_s, 0.6)


def record(point, audio, p95, model=MODEL, words=False):
    return {"model": model, "point": point, "words": words, "language": "auto", "stream": False,
            "audio_s_per_s": audio, "p95": p95}


class Compare(unittest.TestCase):
    def gate(self, baseline, current, tolerance=0.05):
        out = io.StringIO()
        return bench.gate(baseline, current, tolerance, out), out.getvalue()

    def test_within_tolerance_passes(self):
        status, text = self.gate([record("mix:8", 100.0, 1.0), record("mix:32", 200.0, 2.0)],
                                 [record("mix:8", 95.0, 1.5), record("mix:32", 230.0, 1.8)])
        self.assertEqual(status, 0)
        self.assertIn("mix:8 words=0: audio s/s 100.00 -> 95.00 (-5.0%), p95 1.000 -> 1.500 s (+50.0%)", text)
        self.assertIn("(+15.0%)", text)
        self.assertNotIn("REGRESSION", text)

    def test_a_loss_beyond_tolerance_exits_non_zero(self):
        baseline = [record("mix:8", 100.0, 1.0), record("mix:32", 200.0, 2.0)]
        status, text = self.gate(baseline, [record("mix:8", 101.0, 1.0), record("mix:32", 189.9, 2.0)])
        self.assertEqual(status, bench.REGRESSION_EXIT)
        self.assertEqual(text.count("REGRESSION"), 1)
        self.assertEqual(self.gate(baseline, [record("mix:32", 189.9, 2.0)], tolerance=0.06)[0], 0)
        self.assertEqual(self.gate(baseline, [record("mix:8", None, None)])[0], bench.REGRESSION_EXIT)

    def test_records_match_on_model_point_and_words(self):
        baseline = [record("mix:8", 100.0, 1.0), record("mix:8", 50.0, 1.0, words=True),
                    record("mix:8", 10.0, 1.0, model="other")]
        rows, unmatched = bench.compare_records(baseline, [record("mix:8", 49.0, 1.0, words=True),
                                                           record("rate:4", 80.0, 1.0)], 0.05)
        self.assertEqual([(row["key"], row["regressed"]) for row in rows], [(f"{MODEL} mix:8 words=1", False)])
        self.assertEqual(unmatched, [f"{MODEL} mix:8 words=0", f"{MODEL} rate:4 words=0", "other mix:8 words=0"])

    def test_nothing_to_compare_is_not_a_pass(self):
        status, text = self.gate([record("mix:8", 100.0, 1.0)], [record("mix:32", 100.0, 1.0)])
        self.assertEqual(status, bench.NO_MATCH_EXIT)
        self.assertIn("0 records matched", text)

    def test_compare_only_reads_two_saved_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name, audio in (("baseline", 100.0), ("slower", 90.0), ("same", 99.0)):
                paths.append(pathlib.Path(tmp) / f"{name}.json")
                paths[-1].write_text(json.dumps({"meta": {}, "records": [record("mix:8", audio, 1.0)]}))
            (pathlib.Path(tmp) / "old.json").write_text("[]")
            with contextlib.redirect_stdout(io.StringIO()):
                slower = bench.main(["--compare", str(paths[0]), "--compare-only", str(paths[1])])
                same = bench.main(["--compare", str(paths[0]), "--compare-only", str(paths[2])])
                loose = bench.main(["--compare", str(paths[0]), "--compare-only", str(paths[1]),
                                    "--tolerance", "0.2"])
            self.assertEqual((slower, same, loose), (bench.REGRESSION_EXIT, 0, 0))
            with self.assertRaises(ValueError):
                bench.load_records(pathlib.Path(tmp) / "old.json")


class FakeServer(http.server.ThreadingHTTPServer):
    """Deterministic transcription with the admin, health and metrics routes.
    With `corrupt_overlap`, a request that runs beside another gets a wrong
    answer."""

    daemon_threads = True

    def __init__(self, corrupt_overlap):
        super().__init__(("127.0.0.1", 0), FakeHandler)
        self.corrupt_overlap = corrupt_overlap
        self.lock = threading.Lock()
        self.in_flight = 0
        self.transcribed = 0
        self.admin_calls = []
        self.forms = []


class FakeHandler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def reply(self, payload, status=200):
        self.send_response(status)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/v1/health":
            self.reply(json.dumps({"version": "9.9.9", "runtime": {"build_git_sha": "abc1234"}}).encode())
        elif self.path == "/internal/metrics/prometheus":
            done = self.server.transcribed
            self.reply(scrape_text(MODEL, done, done, done, done * 0.002, done * 3, done * 6).encode())
        else:
            self.reply(b"", 404)

    def do_POST(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        server = self.server
        if self.path.startswith("/v1/admin/models/"):
            server.admin_calls.append(self.path)
            return self.reply(b"{}")
        with server.lock:
            server.in_flight += 1
            overlapped = server.in_flight > 1
        time.sleep(0.02)
        boundary = self.headers["Content-Type"].split("boundary=")[1].encode()
        head, payload = body.split(b"filename=", 1)
        audio = payload.split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n--" + boundary + b"--", 1)[0]
        text = f"clip {len(audio)} {zlib.crc32(audio)}"
        if server.corrupt_overlap and overlapped:
            text += " extra"
        with server.lock:
            server.in_flight -= 1
            server.transcribed += 1
            server.forms.append(head)
        if b'name="stream"' in head:
            return self.reply(f'data: {json.dumps({"type": "transcript.text.done", "text": text})}\n\n'.encode())
        self.reply(json.dumps({"text": text, "words": [], "duration": 90.0}).encode())


@contextlib.contextmanager
def fake_server(corrupt_overlap=False):
    server = FakeServer(corrupt_overlap)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield server, f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


class EndToEnd(AudioDir):
    def run_bench(self, base, *extra):
        out = self.dir / "result.json"
        argv = ["--base", base, "--models", MODEL, "--out", str(out), "--audio-dir", str(self.dir),
                "--repeats", "2", "--runs", "2", "--points", "mix:1,mix:4,short:4", *extra]
        table = io.StringIO()
        with contextlib.redirect_stdout(table), contextlib.redirect_stderr(io.StringIO()):
            status = bench.main(argv)
        return status, json.loads(out.read_text()), table.getvalue()

    def test_points_rates_parity_and_counters(self):
        with fake_server() as (server, base):
            status, result, table = self.run_bench(base, "--rates", "40", "--rate-seconds", "0.5",
                                                   "--long-file", str(self.dir / "b-eight.wav"),
                                                   "--points", "mix:1,mix:4,short:4,long:3")
        self.assertEqual(status, 0)
        meta = result["meta"]
        self.assertEqual(meta["server"], {"version": "9.9.9", "build_git_sha": "abc1234"})
        self.assertEqual((meta["schema"], meta["args"]["seed"], meta["clip_sets"]["mix"]["clips"]),
                         (bench.SCHEMA, 23, 6))
        self.assertNotIn("api_key", meta["args"])
        self.assertTrue(meta["started_at"])
        self.assertEqual(server.admin_calls, [f"/v1/admin/models/{MODEL}/load", f"/v1/admin/models/{MODEL}/unload"])
        records = result["records"]
        self.assertEqual([(r["words"], r["point"]) for r in records],
                         [(words, point) for words in (False, True)
                          for point in ("mix:1", "mix:4", "short:4", "long:3", "rate:40")])
        self.assertEqual(len(table.splitlines()), 1 + len(records), "a header and one line per record")
        for entry in records:
            self.assertEqual((entry["errors"], entry["empty"]), (0, 0), entry["error"])
            self.assertEqual(entry["parity_same"], entry["parity_total"])
            self.assertEqual(entry["parity_differing"], [])
            self.assertGreater(entry["audio_s_per_s"], 0)
            self.assertTrue(entry["p50"] <= entry["p95"] <= entry["p99"])
            for run in entry["runs"]:
                self.assertEqual(run["server"]["encoder_passes"], run["completed"])
                self.assertEqual(run["server"]["encoder_queue_wait_mean_s"], 0.002)
                self.assertEqual((run["server"]["engine_steps"], run["server"]["rows_per_step"]),
                                 (3 * run["completed"], 2.0))
        closed, rate = records[1], records[4]
        self.assertEqual((closed["kind"], closed["set"], closed["concurrency"], closed["requests"]),
                         ("closed", "mix", 4, 6))
        self.assertEqual((len(closed["runs"]), closed["parity_total"]), (2, 12))
        self.assertEqual(closed["audio_s_per_s"], closed["runs"][closed["median_run"]]["audio_s_per_s"])
        self.assertEqual((records[3]["requests"], records[3]["audio_s"]), (3, 24.0), "long:3 is three copies")
        self.assertEqual((rate["kind"], rate["rate"], rate["requests"]), ("rate", 40.0, rate["offered"]))
        self.assertGreater(rate["max_in_flight"], 0)
        self.assertEqual(rate["achieved_rate"], rate["req_per_s"])
        self.assertTrue(any(b"timestamp_granularities[]" in form for form in server.forms))
        self.assertFalse(any(b'name="language"' in form for form in server.forms))

    def test_rates_beside_long_files_of_any_format(self):
        song = self.dir / "talk.mp3"
        song.write_bytes(b"\xff\xfb" + bytes(500))
        with fake_server() as (server, base), unittest.mock.patch.object(bench, "FILES_LEAD_SECONDS", 0.0):
            status, result, table = self.run_bench(base, "--words", "0", "--points", "long:1", "--rates", "40",
                                                   "--rate-seconds", "0.5", "--rate-files", "2",
                                                   "--long-file", str(song))
        self.assertEqual(status, 0)
        long, rate = result["records"]
        self.assertEqual((long["point"], long["audio_s"]), ("long:1", 90.0), "the server says how long it is")
        self.assertEqual((rate["point"], rate["files"], rate["files_failed"]), ("rate:40+long:2", 2, 0))
        self.assertEqual(rate["requests"], rate["offered"], "the files are not among the requests")
        self.assertGreaterEqual(rate["files_done"], 2)
        self.assertGreater(rate["file_max"], 0)
        self.assertIn("files ", table)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            bench.parse_args(["--models", MODEL, "--out", "x", "--audio-dir", "x", "--rates", "1",
                              "--rate-files", "1"])

    def test_overlap_corruption_shows_as_parity_differences(self):
        with fake_server(corrupt_overlap=True) as (_, base):
            status, result, _ = self.run_bench(base, "--words", "0")
        self.assertEqual(status, 0)
        solo_like, loaded = result["records"][0], result["records"][1]
        self.assertEqual(solo_like["parity_same"], solo_like["parity_total"], "mix:1 never overlaps")
        self.assertLess(loaded["parity_same"], loaded["parity_total"])
        self.assertTrue(loaded["parity_differing"])
        self.assertTrue(all(clip.startswith("mix/") for clip in loaded["parity_differing"]))

    def test_stream_language_keep_loaded_and_the_gate_after_a_run(self):
        baseline = self.dir / "baseline.json"
        baseline.write_text(json.dumps({"meta": {}, "records": [
            dict(record("mix:1", 1e9, 1.0), language="en", stream=True)]}))
        with fake_server() as (server, base):
            status, result, table = self.run_bench(base, "--words", "0", "--stream", "--language", "en",
                                                   "--keep-loaded", "--points", "mix:1", "--runs", "1",
                                                   "--compare", str(baseline))
        self.assertEqual(status, bench.REGRESSION_EXIT, "the baseline is unreachably fast")
        self.assertIn("REGRESSION", table)
        self.assertEqual(server.admin_calls, [f"/v1/admin/models/{MODEL}/load"])
        self.assertTrue(all(b'name="stream"' in form and b'name="language"' in form for form in server.forms))
        self.assertEqual(result["records"][0]["parity_same"], 6)

    def test_an_unreachable_server_is_recorded_not_raised(self):
        with fake_server() as (_, base):
            pass
        status, result, _ = self.run_bench(base, "--words", "0", "--points", "mix:2", "--runs", "1",
                                           "--timeout", "2")
        self.assertEqual(status, 0)
        entry = result["records"][0]
        self.assertEqual((entry["completed"], entry["errors"], entry["parity_total"]), (0, 6, 0))
        self.assertEqual((entry["audio_s_per_s"], entry["p95"]), (0.0, None))
        self.assertEqual(result["meta"]["server"], {"version": None, "build_git_sha": None})
        self.assertIsNone(entry["server"]["encoder_passes"])


if __name__ == "__main__":
    unittest.main()

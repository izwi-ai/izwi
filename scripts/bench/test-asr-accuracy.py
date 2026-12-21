#!/usr/bin/env python3
"""Unit tests for run-asr-accuracy.py: normalisation, edit distance, corpus
readers, group records, the compare gate, and an end-to-end run against a
local fake server that answers with each utterance's reference, except where
a test tells it to drop a word."""
import contextlib
import http.server
import importlib.util
import io
import json
import pathlib
import tempfile
import threading
import unittest
import wave

spec = importlib.util.spec_from_file_location(
    "asr_accuracy", pathlib.Path(__file__).with_name("run-asr-accuracy.py"))
accuracy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(accuracy)

MODEL = "fake-asr"


def write_wav(path, marker, seconds=1.0):
    """A 16 kHz mono file whose first two bytes identify it to the fake server."""
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(marker.to_bytes(2, "little") + bytes(2 * int(16000 * seconds) - 2))


def write_flac_header(path, marker, rate=16000, samples=32000):
    """Enough of a FLAC file for its length to be read; the marker follows the header."""
    info = bytearray(34)
    info[10], info[11], info[12] = rate >> 12, (rate >> 4) & 0xFF, ((rate & 0xF) << 4) | 0x00
    info[13] = (samples >> 32) & 0x0F
    info[14:18] = (samples & 0xFFFFFFFF).to_bytes(4, "big")
    path.write_bytes(b"fLaC" + bytes([0x80, 0, 0, 34]) + bytes(info) + marker.to_bytes(2, "little"))


def build_corpora(root):
    """Two LibriSpeech utterances and two languages of FLEURS; returns marker -> reference."""
    texts = {}
    chapter = root / "librispeech" / "LibriSpeech" / "test-clean" / "12" / "34"
    chapter.mkdir(parents=True)
    lines = []
    for index, reference in enumerate(["HE HOPED THERE WOULD BE STEW", "DON'T STOP NOW"]):
        name = f"12-34-{index:04d}"
        write_flac_header(chapter / f"{name}.flac", 100 + index)
        texts[100 + index] = reference
        lines.append(f"{name} {reference}")
    (chapter / "12-34.trans.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for language, base, sentences in (("de_de", 200, ["Guten Morgen, Welt!", "Es regnet heute."]),
                                      ("ja_jp", 300, ["今日は晴れです。", "ありがとう"])):
        audio = root / "fleurs" / language / "test"
        audio.mkdir(parents=True)
        rows = []
        for index, sentence in enumerate(sentences):
            write_wav(audio / f"{base + index}.wav", base + index)
            texts[base + index] = sentence
            rows.append(f"{index}\t{base + index}.wav\t{sentence}\t{sentence.lower()}\tx\t16000\tFEMALE")
        rows.append("9\tmissing.wav\tno audio for this row\tx\tx\t1\tMALE")
        (root / "fleurs" / language / "test.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return texts


class Scoring(unittest.TestCase):
    def test_normalize_folds_case_and_drops_punctuation(self):
        self.assertEqual(accuracy.normalize("  Hello,   WORLD! "), "hello world")
        self.assertEqual(accuracy.normalize("well-known 3.5%"), "well known 3 5")

    def test_normalize_joins_across_apostrophes(self):
        self.assertEqual(accuracy.normalize("DON'T"), accuracy.normalize("don’t"))
        self.assertEqual(accuracy.normalize("don't"), "dont")

    def test_normalize_composes_and_keeps_letters_of_any_script(self):
        self.assertEqual(accuracy.normalize("Café"), "café")
        self.assertEqual(accuracy.normalize("Ｆｕｌｌ　ｗｉｄｔｈ"), "full width")
        self.assertEqual(accuracy.normalize("今日は、晴れ。"), "今日は 晴れ")

    def test_units_are_words_or_characters(self):
        self.assertEqual(accuracy.units("Guten Morgen!", False), ["guten", "morgen"])
        self.assertEqual(accuracy.units("今日は、晴れ", True), list("今日は晴れ"))

    def test_edit_distance_counts_each_kind_of_error(self):
        reference = "the cat sat on the mat".split()
        self.assertEqual(accuracy.edit_distance(reference, reference), 0)
        self.assertEqual(accuracy.edit_distance(reference, "the cat sat on a mat".split()), 1)
        self.assertEqual(accuracy.edit_distance(reference, "the cat on the mat".split()), 1)
        self.assertEqual(accuracy.edit_distance(reference, "the big cat sat on the mat".split()), 1)
        self.assertEqual(accuracy.edit_distance(reference, []), 6)
        self.assertEqual(accuracy.edit_distance([], reference), 6)

    def test_language_names_map_to_request_codes_and_units(self):
        self.assertEqual(accuracy.language_code("cmn_hans_cn"), "zh")
        self.assertEqual(accuracy.language_code("es_419"), "es")
        self.assertEqual(accuracy.language_code("en"), "en")
        chars = {"cmn", "ja"}
        self.assertTrue(accuracy.scored_by_char("ja_jp", chars))
        self.assertTrue(accuracy.scored_by_char("cmn_hans_cn", chars))
        self.assertFalse(accuracy.scored_by_char("ko_kr", chars))


class Corpora(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.texts = build_corpora(self.root)

    def test_librispeech_pairs_each_listed_id_with_its_flac(self):
        found = accuracy.librispeech_utterances(self.root / "librispeech")
        self.assertEqual([item["id"] for item in found], ["librispeech/12-34-0000", "librispeech/12-34-0001"])
        self.assertEqual(found[1]["reference"], "DON'T STOP NOW")
        self.assertEqual({item["group"] for item in found}, {"librispeech"})
        self.assertAlmostEqual(accuracy.audio_seconds(found[0]["path"]), 2.0)

    def test_fleurs_reads_one_group_per_language_and_skips_rows_without_audio(self):
        found = accuracy.fleurs_utterances(self.root / "fleurs")
        self.assertEqual([item["id"] for item in found],
                         ["fleurs/de_de/200", "fleurs/de_de/201", "fleurs/ja_jp/300", "fleurs/ja_jp/301"])
        self.assertEqual(found[0]["reference"], "Guten Morgen, Welt!")
        self.assertEqual(found[2]["language"], "ja_jp")
        self.assertAlmostEqual(accuracy.audio_seconds(found[0]["path"]), 1.0)

    def test_audio_seconds_of_a_file_that_is_neither_is_zero(self):
        junk = self.root / "junk.flac"
        junk.write_bytes(b"not flac at all, but long enough to read")
        self.assertEqual(accuracy.audio_seconds(junk), 0.0)
        junk = self.root / "junk.wav"
        junk.write_bytes(b"RIFF\x00\x00\x00\x00WAVEdata")
        self.assertEqual(accuracy.audio_seconds(junk), 0.0)

    def test_wav_seconds_reads_float_files_with_extra_chunks(self):
        # 32-bit float mono at 16 kHz with a `fact` chunk before the data, as FLEURS ships.
        path = self.root / "float.wav"
        fmt = (3).to_bytes(2, "little") + (1).to_bytes(2, "little") + (16000).to_bytes(4, "little") \
            + (64000).to_bytes(4, "little") + (4).to_bytes(2, "little") + (32).to_bytes(2, "little") + bytes(2)
        data = bytes(4 * 24000)
        path.write_bytes(b"RIFF" + bytes(4) + b"WAVE" + b"fmt " + len(fmt).to_bytes(4, "little") + fmt
                         + b"fact" + (4).to_bytes(4, "little") + (24000).to_bytes(4, "little")
                         + b"data" + len(data).to_bytes(4, "little") + data)
        self.assertAlmostEqual(accuracy.audio_seconds(path), 1.5)

    def test_sampling_is_seeded_and_per_group(self):
        many = [{"id": f"{group}/{index:03d}", "group": group} for group in ("a", "b") for index in range(50)]
        first = accuracy.sample_groups(many, 10, 7)
        self.assertEqual(first, accuracy.sample_groups(list(reversed(many)), 10, 7))
        self.assertEqual(sum(item["group"] == "a" for item in first), 10)
        self.assertEqual(sum(item["group"] == "b" for item in first), 10)
        self.assertNotEqual(first, accuracy.sample_groups(many, 10, 8))
        self.assertEqual(len(accuracy.sample_groups(many, 0, 7)), 100)


class Records(unittest.TestCase):
    UTTERANCES = [
        {"id": "g/1", "group": "g", "language": "de_de", "reference": "eins zwei drei vier", "audio_s": 2.0},
        {"id": "g/2", "group": "g", "language": "de_de", "reference": "fünf sechs", "audio_s": 1.0},
        {"id": "j/1", "group": "j", "language": "ja_jp", "reference": "ありがとう", "audio_s": 1.5},
    ]

    def test_error_rate_is_errors_over_reference_units_per_group(self):
        results = [{"id": "g/1", "text": "Eins zwei vier."}, {"id": "g/2", "text": "fünf sechs"},
                   {"id": "j/1", "text": "ありがと"}]
        german, japanese = accuracy.group_records(MODEL, self.UTTERANCES, results, {"ja"})
        self.assertEqual((german["unit"], german["utterances"], german["reference_units"], german["errors"]),
                         ("word", 2, 6, 1))
        self.assertAlmostEqual(german["error_rate"], 16.667, places=3)
        self.assertEqual(german["audio_s"], 3.0)
        self.assertEqual((japanese["unit"], japanese["reference_units"], japanese["errors"]), ("char", 5, 1))
        self.assertEqual(japanese["error_rate"], 20.0)

    def test_failed_and_empty_requests_count_every_reference_unit_as_an_error(self):
        results = [{"id": "g/1", "error": "HTTP 500"}, {"id": "g/2", "text": " "}]
        german, japanese = accuracy.group_records(MODEL, self.UTTERANCES, results, {"ja"})
        self.assertEqual((german["errors"], german["failed"], german["empty"]), (6, 1, 1))
        self.assertEqual(german["error_rate"], 100.0)
        self.assertEqual((japanese["failed"], japanese["errors"]), (1, 5))

    def test_table_line_holds_the_rate(self):
        record = accuracy.group_records(MODEL, self.UTTERANCES, [{"id": "j/1", "text": "ありがと"}], {"ja"})[1]
        self.assertIn("20.00", accuracy.table_line(record))


def result_of(rates, transcripts=None):
    return {"meta": {"schema": accuracy.SCHEMA},
            "records": [{"model": MODEL, "group": group, "unit": "word", "error_rate": rate}
                        for group, rate in rates.items()],
            "transcripts": {MODEL: transcripts or {}}}


class Compare(unittest.TestCase):
    def test_a_rise_past_the_tolerance_fails_the_gate(self):
        out = io.StringIO()
        code = accuracy.gate(result_of({"a": 5.0, "b": 8.0}), result_of({"a": 5.2, "b": 8.6}), 0.3, out)
        self.assertEqual(code, accuracy.REGRESSION_EXIT)
        self.assertIn("b (word): 8.00 -> 8.60 % (+0.60 points)", out.getvalue())
        self.assertIn("REGRESSED", out.getvalue())
        self.assertIn("2 groups matched, 1 rose", out.getvalue())

    def test_a_fall_or_a_small_rise_passes(self):
        out = io.StringIO()
        self.assertEqual(accuracy.gate(result_of({"a": 5.0, "b": 8.0}), result_of({"a": 5.3, "b": 6.0}), 0.3, out), 0)
        self.assertNotIn("REGRESSED", out.getvalue())

    def test_changed_transcripts_are_counted_after_normalisation(self):
        before = result_of({"a": 5.0}, {"a/1": "Hello, world.", "a/2": "one two", "b/1": "other group"})
        after = result_of({"a": 5.0}, {"a/1": "hello world", "a/2": "one too", "a/3": "new"})
        row = accuracy.compare_records(before, after, 0.3)[0]
        self.assertEqual((row["compared"], row["changed"]), (2, 1))

    def test_no_shared_group_is_its_own_exit(self):
        out = io.StringIO()
        self.assertEqual(accuracy.gate(result_of({"a": 5.0}), result_of({"b": 5.0}), 0.3, out),
                         accuracy.NO_MATCH_EXIT)

    def test_load_result_refuses_another_schema(self):
        with tempfile.TemporaryDirectory() as temp:
            path = pathlib.Path(temp) / "other.json"
            path.write_text(json.dumps({"meta": {"schema": "something.else"}}), encoding="utf-8")
            with self.assertRaises(SystemExit):
                accuracy.load_result(path)


class FakeServer:
    """Answers each transcription with the reference of the file sent, found by the
    file's marker bytes; `drop_last_word` names markers that lose their last word."""

    def __init__(self, texts):
        self.texts = texts
        self.drop_last_word = set()
        self.languages = []
        self.admin_calls = []
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, payload):
                body = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                self.reply({"version": "9.9.9", "build_git_sha": "abc"})

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                if "/admin/" in self.path:
                    fake.admin_calls.append(self.path.rsplit("/", 1)[-1])
                    return self.reply({})
                head, _, rest = body.partition(b'name="file"')
                payload = rest.split(b"\r\n\r\n", 1)[1]
                offset = 42 if payload[:4] == b"fLaC" else 44
                marker = int.from_bytes(payload[offset:offset + 2], "little")
                if b'name="language"' in head:
                    fake.languages.append(head.split(b'name="language"\r\n\r\n')[1].split(b"\r\n")[0].decode())
                text = fake.texts[marker]
                if marker in fake.drop_last_word:
                    text = " ".join(text.split()[:-1])
                self.reply({"text": text})

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class EndToEnd(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = pathlib.Path(self.temp.name)
        self.server = FakeServer(build_corpora(self.root))
        self.addCleanup(self.server.close)

    def run_tool(self, name, *extra):
        out = self.root / name
        argv = ["--base", self.server.base, "--models", MODEL, "--librispeech", str(self.root / "librispeech"),
                "--fleurs", str(self.root / "fleurs"), "--concurrency", "4", "--out", str(out), *extra]
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            code = accuracy.main(argv)
        return code, json.loads(out.read_text(encoding="utf-8")), printed.getvalue()

    def test_a_server_that_returns_the_references_scores_zero(self):
        code, result, printed = self.run_tool("clean.json")
        self.assertEqual(code, 0)
        self.assertEqual([record["group"] for record in result["records"]],
                         ["fleurs/de_de", "fleurs/ja_jp", "librispeech"])
        self.assertTrue(all(record["error_rate"] == 0.0 and record["failed"] == 0 for record in result["records"]))
        self.assertEqual(result["records"][1]["unit"], "char")
        self.assertEqual(result["meta"]["utterances"], 6)
        self.assertEqual(result["meta"]["server"]["version"], "9.9.9")
        self.assertEqual(len(result["transcripts"][MODEL]), 6)
        self.assertEqual(self.server.admin_calls, ["load", "unload"])
        self.assertEqual(self.server.languages, [])
        self.assertIn("librispeech", printed)

    def test_given_language_names_each_corpus_language(self):
        self.run_tool("given.json", "--language", "given", "--keep-loaded")
        self.assertEqual(sorted(self.server.languages), ["de", "de", "en", "en", "ja", "ja"])
        self.assertEqual(self.server.admin_calls, ["load"])

    def test_a_dropped_word_shows_in_the_rate_and_fails_the_compare(self):
        _, _, _ = self.run_tool("before.json")
        self.server.drop_last_word = {100}
        code, result, printed = self.run_tool("after.json", "--compare", str(self.root / "before.json"))
        libri = result["records"][2]
        self.assertEqual((libri["reference_units"], libri["errors"]), (9, 1))
        self.assertEqual(code, accuracy.REGRESSION_EXIT)
        self.assertIn("1 of 2 transcripts changed  REGRESSED", printed)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            again = accuracy.main(["--compare", str(self.root / "before.json"),
                                   "--compare-only", str(self.root / "after.json"), "--tolerance", "20"])
        self.assertEqual(again, 0)

    def test_per_group_keeps_that_many_of_each(self):
        _, result, _ = self.run_tool("sampled.json", "--per-group", "1")
        self.assertEqual([record["utterances"] for record in result["records"]], [1, 1, 1])


if __name__ == "__main__":
    unittest.main()

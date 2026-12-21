#!/usr/bin/env python3
"""Word error rate of izwi transcription under load, with a compare gate.

Sends speech with reference transcripts through `/v1/audio/transcriptions`
at a fixed concurrency and scores each transcript against its reference.
Two corpus layouts are read from disk, as their archives extract:

- `--librispeech DIR`: every `*.trans.txt` under DIR (`ID TEXT` lines) with
  its `ID.flac` beside it. One group, `librispeech`, English.
- `--fleurs DIR`: every `DIR/<language>/test.tsv` (id, file name, raw
  transcription, ...) with the audio files anywhere under that language's
  directory. One group per language, `fleurs/<language>`.

`--per-group N` keeps a seeded sample of N utterances of each group. The
requests of all groups go out in one seeded shuffled order, so encoder passes
and decode steps mix languages and lengths the way a service does.

Reference and transcript are compared after the same normalisation: NFKC,
case folded, apostrophes dropped, every other character that is not a letter,
mark or digit turned into a space. The unit is the word, or the character for
languages written without spaces (`--char-languages`). A group's error rate
is its edit distance summed over utterances divided by its reference units.
The normalisation does not rewrite numbers or spellings, so rates read
higher than published ones; they are for comparing two runs of one set.

`--compare BASELINE.json` (after a run, or with `--compare-only CURRENT.json`)
prints the change per group, counts the transcripts that changed, and exits 3
when a group's error rate rose by more than `--tolerance` percentage points.
Standard library only. See docs/dev/SERVING_BENCHMARK.md.
"""
import argparse
import csv
import datetime
import http.client
import json
import pathlib
import random
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor

SCHEMA = "izwi.asr_accuracy"
REGRESSION_EXIT = 3
NO_MATCH_EXIT = 2
DEFAULT_CHAR_LANGUAGES = "cmn,zh,yue,ja,th,lo,my,km"
AUDIO_TYPES = {".wav": "audio/wav", ".flac": "audio/flac"}
APOSTROPHES = "'’‘ʼ`´"
HTTP_ERRORS = (OSError, ValueError, http.client.HTTPException)
TABLE_HEADER = (f"{'model':28s} {'group':20s} {'unit':5s} {'utts':>5s} {'audio h':>7s} {'ref':>7s} "
                f"{'errors':>7s} {'rate %':>7s} {'failed':>6s} {'empty':>5s}")


# ------------------------------------------------------------------- scoring

def normalize(text):
    """Letters, marks and digits, case folded, single spaces between words."""
    kept = []
    for char in unicodedata.normalize("NFKC", text).casefold():
        if char in APOSTROPHES:
            continue
        kept.append(char if unicodedata.category(char)[0] in "LMN" else " ")
    return " ".join("".join(kept).split())


def units(text, by_char):
    normal = normalize(text)
    return list(normal.replace(" ", "")) if by_char else normal.split()


def edit_distance(reference, hypothesis):
    """Substitutions, deletions and insertions that turn one list into the other."""
    previous = list(range(len(hypothesis) + 1))
    for row, expected in enumerate(reference, 1):
        current = [row]
        for column, got in enumerate(hypothesis, 1):
            current.append(min(previous[column] + 1, current[column - 1] + 1,
                               previous[column - 1] + (expected != got)))
        previous = current
    return previous[-1]


def language_code(group_language):
    """The request language of a corpus language name: `cmn_hans_cn` is `zh`."""
    head = group_language.replace("-", "_").split("_")[0].lower()
    return {"cmn": "zh", "yue": "zh"}.get(head, head)


def scored_by_char(group_language, char_languages):
    return group_language.replace("-", "_").split("_")[0].lower() in char_languages


# ------------------------------------------------------------------- corpora

def flac_seconds(path):
    """Length from the STREAMINFO block; 0.0 when the file is not FLAC."""
    with open(path, "rb") as handle:
        head = handle.read(26)
    if len(head) < 26 or head[:4] != b"fLaC":
        return 0.0
    info = head[18:26]
    rate = (info[0] << 12) | (info[1] << 4) | (info[2] >> 4)
    samples = ((info[3] & 0x0F) << 32) | int.from_bytes(info[4:8], "big")
    return samples / rate if rate else 0.0


def wav_seconds(path):
    """Length from the `fmt ` and `data` chunk headers, for any sample format; 0.0 when not RIFF/WAVE."""
    byte_rate = 0
    with open(path, "rb") as handle:
        head = handle.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            return 0.0
        while True:
            chunk = handle.read(8)
            if len(chunk) < 8:
                return 0.0
            size = int.from_bytes(chunk[4:8], "little")
            if chunk[:4] == b"fmt ":
                body = handle.read(size + (size & 1))
                byte_rate = int.from_bytes(body[8:12], "little") if len(body) >= 12 else 0
            elif chunk[:4] == b"data":
                return size / byte_rate if byte_rate else 0.0
            else:
                handle.seek(size + (size & 1), 1)


def audio_seconds(path):
    return flac_seconds(path) if path.suffix.lower() == ".flac" else wav_seconds(path)


def librispeech_utterances(root):
    found = []
    for listing in sorted(pathlib.Path(root).expanduser().rglob("*.trans.txt")):
        for line in listing.read_text(encoding="utf-8").splitlines():
            name, _, reference = line.strip().partition(" ")
            audio = listing.with_name(name + ".flac")
            if name and reference and audio.is_file():
                found.append({"id": f"librispeech/{name}", "group": "librispeech", "language": "en",
                              "path": audio, "reference": reference})
    return found


def fleurs_utterances(root):
    found = []
    for listing in sorted(pathlib.Path(root).expanduser().glob("*/test.tsv")):
        language = listing.parent.name
        audio = {path.name: path for path in listing.parent.rglob("*") if path.suffix.lower() in AUDIO_TYPES}
        with open(listing, encoding="utf-8", newline="") as handle:
            for row in csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE):
                if len(row) >= 3 and row[1] in audio and row[2].strip():
                    found.append({"id": f"fleurs/{language}/{pathlib.Path(row[1]).stem}",
                                  "group": f"fleurs/{language}", "language": language,
                                  "path": audio[row[1]], "reference": row[2]})
    return found


def sample_groups(utterances, per_group, seed):
    """A seeded sample of `per_group` of each group (all of it when 0), in id order."""
    groups = {}
    for utterance in sorted(utterances, key=lambda item: item["id"]):
        groups.setdefault(utterance["group"], []).append(utterance)
    kept = []
    for name in sorted(groups):
        members = groups[name]
        if per_group and len(members) > per_group:
            members = sorted(random.Random(f"{seed}:{name}").sample(members, per_group),
                             key=lambda item: item["id"])
        kept += members
    return kept


# ------------------------------------------------------------------ requests

def multipart(fields, name, payload):
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'.encode()
             for key, value in fields]
    content_type = AUDIO_TYPES.get(pathlib.Path(name).suffix.lower(), "application/octet-stream")
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n'
                 f"Content-Type: {content_type}\r\n\r\n".encode())
    parts += [payload, f"\r\n--{boundary}--\r\n".encode()]
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def transcribe(config, model, utterance):
    """One request. Never raises: the result has `text` or `error`."""
    fields = [("model", model)]
    if config["language"] == "given":
        fields.append(("language", language_code(utterance["language"])))
    suffix = utterance["path"].suffix.lower()
    body, content_type = multipart(fields, "a" + suffix, utterance["path"].read_bytes())
    headers = dict(config["headers"], **{"Content-Type": content_type})
    request = urllib.request.Request(config["base"] + "/v1/audio/transcriptions", data=body,
                                     headers=headers, method="POST")
    result = {"id": utterance["id"]}
    try:
        with urllib.request.urlopen(request, timeout=config["timeout"]) as response:
            result["text"] = json.loads(response.read().decode("utf-8", "replace")).get("text") or ""
    except urllib.error.HTTPError as error:
        result["error"] = f"HTTP {error.code}: {error.read(200).decode('utf-8', 'replace')}"
    except HTTP_ERRORS as error:
        result["error"] = f"{type(error).__name__}: {error}"[:200]
    return result


def admin(config, model, verb):
    """POST /v1/admin/models/<model>/<verb>; a failure is printed, not raised."""
    path = f"/v1/admin/models/{urllib.parse.quote(model, safe='')}/{verb}"
    request = urllib.request.Request(config["base"] + path, headers=config["headers"], method="POST")
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            response.read()
    except HTTP_ERRORS as error:
        print(f"admin {verb} {model}: {error}", file=sys.stderr, flush=True)


def server_info(config):
    request = urllib.request.Request(config["base"] + "/v1/health", headers=config["headers"])
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            health = json.loads(response.read().decode("utf-8", "replace"))
    except HTTP_ERRORS:
        return {}
    return {key: health[key] for key in ("version", "build_git_sha") if key in health}


# ------------------------------------------------------------------- records

def group_records(model, utterances, results, char_languages):
    """One record per group: the edit distance of its transcripts over its reference units."""
    by_id = {result["id"]: result for result in results}
    records = {}
    for utterance in utterances:
        by_char = scored_by_char(utterance["language"], char_languages)
        record = records.setdefault(utterance["group"], {
            "model": model, "group": utterance["group"], "language": utterance["language"],
            "unit": "char" if by_char else "word", "utterances": 0, "audio_s": 0.0,
            "reference_units": 0, "errors": 0, "failed": 0, "empty": 0})
        result = by_id.get(utterance["id"], {"error": "not sent"})
        reference = units(utterance["reference"], by_char)
        hypothesis = units(result.get("text", ""), by_char)
        record["utterances"] += 1
        record["audio_s"] += utterance.get("audio_s", 0.0)
        record["reference_units"] += len(reference)
        record["errors"] += edit_distance(reference, hypothesis)
        record["failed"] += "error" in result
        record["empty"] += "error" not in result and not hypothesis
    for record in records.values():
        record["audio_s"] = round(record["audio_s"], 1)
        record["error_rate"] = (round(100.0 * record["errors"] / record["reference_units"], 3)
                                if record["reference_units"] else None)
    return [records[name] for name in sorted(records)]


def table_line(record):
    rate = "-" if record["error_rate"] is None else f"{record['error_rate']:.2f}"
    return (f"{record['model'][:28]:28s} {record['group'][:20]:20s} {record['unit']:5s} "
            f"{record['utterances']:5d} {record['audio_s'] / 3600:7.2f} {record['reference_units']:7d} "
            f"{record['errors']:7d} {rate:>7s} {record['failed']:6d} {record['empty']:5d}")


# ------------------------------------------------------------------- compare

def compare_records(baseline, current, tolerance):
    """Rows for the groups in both results; a row regressed when its rate rose past `tolerance` points."""
    before = {(record["model"], record["group"]): record for record in baseline["records"]}
    texts_before = baseline.get("transcripts", {})
    rows = []
    for record in current["records"]:
        old = before.get((record["model"], record["group"]))
        if old is None or old["error_rate"] is None or record["error_rate"] is None:
            continue
        mine = current.get("transcripts", {}).get(record["model"], {})
        theirs = texts_before.get(record["model"], {})
        shared = [key for key in mine if key in theirs and key.startswith(record["group"] + "/")]
        change = record["error_rate"] - old["error_rate"]
        rows.append({"model": record["model"], "group": record["group"], "unit": record["unit"],
                     "before": old["error_rate"], "after": record["error_rate"], "change": round(change, 3),
                     "compared": len(shared),
                     "changed": sum(normalize(mine[key]) != normalize(theirs[key]) for key in shared),
                     "regressed": change > tolerance})
    return rows


def gate(baseline, current, tolerance, out=None):
    out = out or sys.stdout
    rows = compare_records(baseline, current, tolerance)
    if not rows:
        print("compare: no group is in both results", file=out)
        return NO_MATCH_EXIT
    for row in rows:
        mark = "  REGRESSED" if row["regressed"] else ""
        print(f"{row['model']} {row['group']} ({row['unit']}): {row['before']:.2f} -> {row['after']:.2f} % "
              f"({row['change']:+.2f} points), {row['changed']} of {row['compared']} transcripts changed{mark}",
              file=out)
    regressed = sum(row["regressed"] for row in rows)
    print(f"compare: {len(rows)} groups matched, {regressed} rose more than {tolerance:g} points", file=out)
    return REGRESSION_EXIT if regressed else 0


def load_result(path):
    with open(path, encoding="utf-8") as handle:
        result = json.load(handle)
    if result.get("meta", {}).get("schema") != SCHEMA:
        raise SystemExit(f"{path}: not a {SCHEMA} result")
    return result


# ---------------------------------------------------------------------- main

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", default="http://127.0.0.1:8080")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--models", default="", help="comma-separated model names")
    parser.add_argument("--librispeech", default="", help="directory holding *.trans.txt and their .flac files")
    parser.add_argument("--fleurs", default="", help="directory of <language>/test.tsv with that language's audio")
    parser.add_argument("--per-group", type=int, default=200, help="utterances kept of each group; 0 keeps all")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--language", choices=("auto", "given"), default="auto",
                        help="auto: the server detects; given: each request names its corpus language")
    parser.add_argument("--char-languages", default=DEFAULT_CHAR_LANGUAGES,
                        help="language prefixes scored by character")
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--keep-loaded", action="store_true")
    parser.add_argument("--out", default="asr-accuracy.json")
    parser.add_argument("--compare", default="", help="baseline result to gate against")
    parser.add_argument("--compare-only", default="", help="gate this result against --compare; no run")
    parser.add_argument("--tolerance", type=float, default=0.3,
                        help="error-rate rise, in percentage points, that fails the gate")
    args = parser.parse_args(argv)
    if args.compare_only and not args.compare:
        parser.error("--compare-only needs --compare")
    if not args.compare_only and not (args.models and (args.librispeech or args.fleurs)):
        parser.error("a run needs --models and --librispeech or --fleurs")
    return args


def read_corpora(args):
    utterances = []
    if args.librispeech:
        utterances += librispeech_utterances(args.librispeech)
    if args.fleurs:
        utterances += fleurs_utterances(args.fleurs)
    utterances = sample_groups(utterances, args.per_group, args.seed)
    if not utterances:
        raise SystemExit("no utterance with a reference and an audio file was found")
    for utterance in utterances:
        utterance["audio_s"] = audio_seconds(utterance["path"])
    return utterances


def run_model(config, args, utterances, model):
    admin(config, model, "load")
    order = list(utterances)
    random.Random(args.seed).shuffle(order)
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        results = list(pool.map(lambda utterance: transcribe(config, model, utterance), order))
    wall = time.monotonic() - started
    if not args.keep_loaded:
        admin(config, model, "unload")
    return results, wall


def main(argv=None):
    args = parse_args(argv)
    baseline = load_result(args.compare) if args.compare else None
    if args.compare_only:
        return gate(baseline, load_result(args.compare_only), args.tolerance)

    config = {"base": args.base.rstrip("/"), "timeout": args.timeout, "language": args.language,
              "headers": {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}}
    char_languages = {name.strip().lower() for name in args.char_languages.split(",") if name.strip()}
    utterances = read_corpora(args)
    result = {"meta": {"schema": SCHEMA, "schema_version": 1,
                       "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                       "args": {key: value for key, value in vars(args).items() if key != "api_key"},
                       "server": server_info(config), "utterances": len(utterances),
                       "audio_s": round(sum(item["audio_s"] for item in utterances), 1), "wall_s": {}},
              "records": [], "transcripts": {}, "request_errors": {}}
    print(TABLE_HEADER, flush=True)
    for model in filter(None, (name.strip() for name in args.models.split(","))):
        results, wall = run_model(config, args, utterances, model)
        result["meta"]["wall_s"][model] = round(wall, 2)
        result["transcripts"][model] = {item["id"]: item["text"] for item in results if "text" in item}
        result["request_errors"][model] = [item for item in results if "error" in item][:20]
        for record in group_records(model, utterances, results, char_languages):
            result["records"].append(record)
            print(table_line(record), flush=True)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=1, ensure_ascii=False)
    return 0 if baseline is None else gate(baseline, result, args.tolerance)


if __name__ == "__main__":
    sys.exit(main())

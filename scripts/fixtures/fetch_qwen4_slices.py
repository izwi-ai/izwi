#!/usr/bin/env python3
"""Fetch the Qwen4-35B-A3B-FP8 header census and a few real tensor slices.

What it does
------------
Reads `Qwen/Qwen4-35B-A3B-FP8` at the pinned revision with HTTP range requests
(no full download; the checkpoint is 60 GB in 33 shards) and writes into
`crates/izwi-core/tests/fixtures/qwen4/`:

  tensor_census.txt
    One line per tensor group of all 33 safetensors headers:
    `count name dtype [shape]`, with every layer, expert and shard index in a
    name written as `N`. The Rust loader's census check is tested against it.
  real_slices.safetensors (about 60 KB)
    Small slices of real tensors, stored exactly as published, plus the values
    they decode to where a decode is involved (`*.expected`, F32):

      * gains and DeltaNet constants of layer 0 (raw BF16; the loader decides
        how each is applied, and the census values pin the conventions);
      * rows of one FP8 expert projection with its F32 128x128 block scales:
        `w = fp8 * weight_scale_inv[row / 128, col / 128]`;
      * the n-gram table's stored constants (`layer_multipliers`, head vocab
        sizes, head offsets, the per-tensor scale) and, for a short token
        sequence with an `<|endoftext|>` in it, the 16 hashed row ids per
        token, the FP8 rows read from the shard that holds each row, and the
        concatenated rows times the scale. The hash follows transformers'
        `Qwen4MoeTextNGramEmbedding` (u64 multiply + XOR, remainder by a
        prime, plus the head offset; a predecessor at or before an
        `<|endoftext|>` reads as `<|endoftext|>`).

Usage (needs only the Python standard library and numpy):

    python3 scripts/fixtures/fetch_qwen4_slices.py crates/izwi-core/tests/fixtures/qwen4
"""

import json
import os
import re
import struct
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np

REPO = "Qwen/Qwen4-35B-A3B-FP8"
REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"
TEXT = "model.language_model"
PLE = f"{TEXT}.layers.1.ple.ple_embedding"
EOS = 248044
SHARD_ROWS = 1_250_028
# A short sequence with an end-of-text inside, so the context reset is pinned.
NGRAM_TOKENS = [9707, EOS, 11, 1879]


def e4m3_table() -> np.ndarray:
    """All 256 FP8 E4M3 (`float8_e4m3fn`) values as F32; 0x7F and 0xFF are NaN."""
    table = np.zeros(256, dtype=np.float32)
    for byte in range(256):
        sign = -1.0 if byte & 0x80 else 1.0
        exponent = (byte >> 3) & 0xF
        mantissa = byte & 0x7
        if exponent == 0xF and mantissa == 0x7:
            value = float("nan")
        elif exponent == 0:
            value = mantissa / 8.0 * 2.0**-6
        else:
            value = (1.0 + mantissa / 8.0) * 2.0 ** (exponent - 7)
        table[byte] = sign * value
    return table


E4M3 = e4m3_table()


def url(name: str) -> str:
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
    return f"{endpoint}/{REPO}/resolve/{REVISION}/{name}"


def retrying(read):
    for attempt in range(8):
        try:
            return read()
        except OSError as error:  # connection resets and timeouts
            if attempt == 7:
                raise
            print(f"retrying after {error}", file=sys.stderr)
            time.sleep(2 * (attempt + 1))


def fetch(name: str, start: int, end: int) -> bytes:
    """Bytes `start..end` (exclusive) of a repo file."""

    def read() -> bytes:
        request = urllib.request.Request(url(name), headers={"Range": f"bytes={start}-{end - 1}"})
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read()

    data = retrying(read)
    if len(data) != end - start:
        raise SystemExit(f"{name}: short read {len(data)} of {end - start}")
    return data


def fetch_json(name: str) -> dict:
    def read() -> dict:
        with urllib.request.urlopen(url(name), timeout=60) as response:
            return json.loads(response.read())

    return retrying(read)


def header(name: str) -> tuple[dict, int]:
    length = struct.unpack("<Q", fetch(name, 0, 8))[0]
    entries = json.loads(fetch(name, 8, 8 + length))
    entries.pop("__metadata__", None)
    return entries, 8 + length


class Checkpoint:
    def __init__(self) -> None:
        index = fetch_json("model.safetensors.index.json")
        self.weight_map: dict[str, str] = index["weight_map"]
        self.headers = {name: header(name) for name in sorted(set(self.weight_map.values()))}

    def entry(self, key: str) -> tuple[str, dict, int]:
        name = self.weight_map[key]
        entries, base = self.headers[name]
        return name, entries[key], base

    def raw(self, key: str, start: int = 0, length: int | None = None) -> bytes:
        name, entry, base = self.entry(key)
        begin, end = entry["data_offsets"]
        length = end - begin - start if length is None else length
        return fetch(name, base + begin + start, base + begin + start + length)

    def rows(self, key: str, first: int, count: int, row_bytes: int) -> bytes:
        return self.raw(key, first * row_bytes, count * row_bytes)


def bf16_to_f32(raw: bytes) -> np.ndarray:
    bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
    return bits.view(np.float32)


def census(checkpoint: Checkpoint) -> list[str]:
    groups: Counter[tuple[str, str, str]] = Counter()
    for entries, _ in checkpoint.headers.values():
        for key, entry in entries.items():
            pattern = re.sub(r"\.\d+(?=\.|$)", ".N", key)
            pattern = re.sub(r"shard_\d+", "shard_N", pattern)
            shape = ", ".join(str(d) for d in entry["shape"])
            groups[(pattern, entry["dtype"], f"[{shape}]")] += 1
    total = sum(groups.values())
    lines = [
        f"# {REPO} @ {REVISION}",
        f"# count name dtype shape (all {len(checkpoint.headers)} safetensors headers, read over HTTP range requests; {total} tensors)",
    ]
    for (pattern, dtype, shape), count in sorted(groups.items()):
        lines.append(f"{count} {pattern} {dtype} {shape}")
    return lines


def ngram_rows(tokens: list[int], multipliers: list[int], sizes: list[int], offsets: list[int]) -> np.ndarray:
    """Row ids `[len(tokens), 16]` exactly as transformers computes them."""
    mask = (1 << 64) - 1
    history = [EOS, EOS] + tokens
    rows = []
    for t in range(2, len(history)):
        last_eos = max((p for p in range(t) if history[p] == EOS), default=-1)
        shifted = [history[t - s] if t - s > last_eos else EOS for s in range(3)]
        row = []
        for order in (2, 3):
            mixed = (shifted[0] * multipliers[0]) & mask
            for position in range(1, order):
                mixed ^= (shifted[position] * multipliers[position]) & mask
            for head in range(8):
                index = (order - 2) * 8 + head
                row.append(mixed % sizes[index] + offsets[index])
        rows.append(row)
    return np.array(rows, dtype=np.int64)


def write_safetensors(path: Path, tensors: dict[str, tuple[str, np.ndarray]], metadata: dict) -> None:
    entries, blobs, offset = {"__metadata__": metadata}, [], 0
    for key in sorted(tensors):
        dtype, array = tensors[key]
        blob = np.ascontiguousarray(array).tobytes()
        entries[key] = {"dtype": dtype, "shape": list(array.shape), "data_offsets": [offset, offset + len(blob)]}
        blobs.append(blob)
        offset += len(blob)
    head = json.dumps(entries, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    path.write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))


def main() -> None:
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = Checkpoint()

    lines = census(checkpoint)
    (out / "tensor_census.txt").write_text("\n".join(lines) + "\n")
    print(f"census: {len(lines) - 2} groups")

    tensors: dict[str, tuple[str, np.ndarray]] = {}

    def bf16(key: str, label: str, count: int | None = None) -> None:
        raw = checkpoint.raw(key, 0, None if count is None else 2 * count)
        tensors[label] = ("BF16", np.frombuffer(raw, dtype="<u2").copy())
        values = bf16_to_f32(raw)
        print(label, "mean", float(values.mean()), "min", float(values.min()), "max", float(values.max()))

    layer0 = f"{TEXT}.layers.0"
    bf16(f"{layer0}.attn_hyper_connection.hc_norm.weight", "layer0.attn_hc_norm", 256)
    bf16(f"{layer0}.linear_attn.A_log", "layer0.linear_attn.A_log")
    bf16(f"{layer0}.linear_attn.dt_bias", "layer0.linear_attn.dt_bias")
    bf16(f"{layer0}.linear_attn.norm.weight", "layer0.linear_attn.norm")
    bf16(f"{layer0}.linear_attn.conv1d.weight", "layer0.linear_attn.conv1d.first16", 16 * 4)
    bf16(f"{TEXT}.layers.3.self_attn.q_norm.weight", "layer3.q_norm")
    bf16(f"{TEXT}.layers.3.self_attn.indexer.k_layernorm.weight", "layer3.indexer.k_layernorm")
    bf16(f"{TEXT}.hyper_connection_mixer.hc_norm.weight", "mixer.hc_norm", 256)

    # One FP8 expert, gate and down, rows from two scale-block rows.
    for projection, columns in (("gate_proj", 2048), ("down_proj", 512)):
        key = f"{layer0}.mlp.experts.3.{projection}.weight"
        scale_raw = checkpoint.raw(f"{layer0}.mlp.experts.3.{projection}.weight_scale_inv")
        scale_columns = columns // 128
        scale = np.frombuffer(scale_raw, dtype="<f4").reshape(-1, scale_columns)
        picked = []
        for first in (0, 130):
            codes = np.frombuffer(checkpoint.rows(key, first, 2, columns), dtype=np.uint8).reshape(2, columns)
            row_ids = np.arange(first, first + 2)
            expected = E4M3[codes] * np.repeat(scale[row_ids // 128], 128, axis=1)
            picked.append((row_ids, codes, expected))
        label = f"layer0.expert3.{projection}"
        tensors[f"{label}.row_ids"] = ("I64", np.concatenate([p[0] for p in picked]).astype(np.int64))
        tensors[f"{label}.codes"] = ("F8_E4M3", np.concatenate([p[1] for p in picked]))
        tensors[f"{label}.scale_inv"] = ("F32", scale.copy())
        tensors[f"{label}.expected"] = ("F32", np.concatenate([p[2] for p in picked]).astype("<f4"))
        print(label, "scale range", float(scale.min()), float(scale.max()))

    # The n-gram table: stored constants, then the rows a short sequence hashes to.
    multipliers = np.frombuffer(checkpoint.raw(f"{PLE}.layer_multipliers"), dtype="<i8").copy()
    sizes = np.frombuffer(checkpoint.raw(f"{PLE}.ngram_heads_vocab_sizes"), dtype="<i8").copy()
    offsets = np.frombuffer(checkpoint.raw(f"{PLE}.ngram_heads_offsets"), dtype="<i8").copy()
    scale_raw = checkpoint.raw(f"{PLE}.ngram_embedding.weight_scale")
    scale = float(bf16_to_f32(scale_raw)[0])
    tensors["ngram.layer_multipliers"] = ("I64", multipliers)
    tensors["ngram.head_vocab_sizes"] = ("I64", sizes)
    tensors["ngram.head_offsets"] = ("I64", offsets)
    tensors["ngram.weight_scale"] = ("BF16", np.frombuffer(scale_raw, dtype="<u2").copy())
    print("multipliers", multipliers.tolist(), "scale", scale)

    row_ids = ngram_rows(NGRAM_TOKENS, multipliers.tolist(), sizes.tolist(), offsets.tolist())
    codes = np.zeros((len(NGRAM_TOKENS), 16, 128), dtype=np.uint8)
    for t in range(len(NGRAM_TOKENS)):
        for head in range(16):
            row = int(row_ids[t, head])
            shard, local = divmod(row, SHARD_ROWS)
            key = f"{PLE}.ngram_embedding.shard_{shard}.weight"
            codes[t, head] = np.frombuffer(checkpoint.rows(key, local, 1, 128), dtype=np.uint8)
    expected = (E4M3[codes] * np.float32(scale)).reshape(len(NGRAM_TOKENS), 16 * 128)
    tensors["ngram.token_ids"] = ("I64", np.array(NGRAM_TOKENS, dtype=np.int64))
    tensors["ngram.row_ids"] = ("I64", row_ids)
    tensors["ngram.codes"] = ("F8_E4M3", codes)
    tensors["ngram.expected"] = ("F32", expected.astype("<f4"))
    print("ngram rows", row_ids.tolist())

    for key, (_, array) in tensors.items():
        if key.endswith(".expected") and not np.isfinite(array).all():
            raise SystemExit(f"{key}: non-finite decoded values")
    write_safetensors(
        out / "real_slices.safetensors",
        tensors,
        {"repo": REPO, "revision": REVISION, "ngram_tokens": json.dumps(NGRAM_TOKENS)},
    )
    print("wrote", out / "real_slices.safetensors")


if __name__ == "__main__":
    main()

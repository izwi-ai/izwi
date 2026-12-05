#!/usr/bin/env python3
"""Generate the Qwen4 golden-parity fixture: a tiny random model and its outputs.

Builds a tiny random `Qwen4MoeForConditionalGeneration` with transformers
(pinned commit fbdb715c, which carries `qwen4_moe`), writes it in the
**published** `Qwen/Qwen4-35B-A3B-FP8` checkpoint layout and records reference
outputs of the reference model in F64:

  * routed experts as FP8 E4M3 with F32 `weight_scale_inv` block scales, one
    tensor per expert and projection (block 16x16 here, so the 32x64 tiny
    experts span several blocks; the published block is 128x128);
  * the n-gram table split into `shard_N` tensors with one BF16 per-tensor
    `weight_scale`, FP8 rows;
  * every other tensor BF16, names as published, two shard files and an index;
  * an MTP head under `mtp.` in the published names (transformers' main model
    does not load it; its golden comes from `--mtp`, see below).

The reference runs in F64 on exactly the values the checkpoint stores (the
dequantized experts and table, the BF16-rounded dense tensors). The written
checkpoint is loaded back with transformers' own loader (FP8 dequantized at
load) and must reproduce the in-memory model bit for bit, so the layout is
transformers' reading, not ours.

The tiny geometry exercises every mechanism: 8 layers (3 DeltaNet + 1 QSA,
twice), the PLE at layer index 1 with 4 hashed heads, the 4-stream gated
residual with rank 16, an indexer budget of 8 tokens (2 blocks of 4) so the
sparse selection acts from 12 tokens on (with top-k ties broken by block
index, see `select_topk_indices` below), an `<|endoftext|>`-like token inside
the sequence so the n-gram context resets, partial interleaved M-RoPE, a
2-block ViT and an image prompt.

Outputs in `golden.safetensors`:
  text.input_ids, text.logits, text.layer.{L} (each decoder layer's 4-stream
  output), text.mixer (final mixer output), text.ngram_rows,
  text.cached_logits (the same logits through transformers' cache, prefill of
  13 tokens then one token at a time),
  image.input_ids, image.pixel_values, image.grid_thw, image.position_ids,
  image.features, image.logits.

With `--mtp` the script rebuilds the same model, checks that the checkpoint
in the folder is byte for byte the one it would write, and records the MTP
head's outputs in `golden_mtp.safetensors`. transformers does not wire the
head, so the reference composes it as the published engines do: the input of
position `i` is the main model's 4-stream residual before the final mixer at
`i` (one zero-centred RMSNorm over all four streams, then `fc_hidden` per
stream) plus `fc_embedding` of the normed embedding of token `i + 1`; one
indexed-attention + MoE layer with its gated residuals (no PLE) and the head's
mixer feed the shared LM head. A chained draft takes the head's own residual
before its mixer as the hidden input.

  mtp.next_token   the main model's greedy token after the text
  mtp.logits       the head's logits at every position of the text (position
                   `i` predicts token `i + 2`; the last uses mtp.next_token)
  mtp.chain_token  the head's greedy draft at the last position
  mtp.chain_logits the chained draft's logits (position = text length)

Usage (needs torch and transformers at the pinned commit):

    python3 scripts/fixtures/generate_qwen4_golden.py crates/izwi-core/tests/fixtures/qwen4_golden
    python3 scripts/fixtures/generate_qwen4_golden.py --mtp crates/izwi-core/tests/fixtures/qwen4_golden

The Rust tests are in `qwen4::tests`.
"""

import copy
import json
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

import transformers.models.qwen4_moe.modeling_qwen4_moe as qwen4_modeling
from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration
from transformers.masking_utils import create_compression_mask
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextDecoderLayer

# QSA block selection uses `topk`, whose order among equal scores is up to the
# platform's kernel. Equal scores are real: a block whose index score clips to
# zero in every head ties with every other such block. The fixture uses the
# reference's deterministic mode (a stable sort: ties go to the lower block),
# which is the rule the Rust selection implements.
_select_topk_indices = qwen4_modeling.select_topk_indices
qwen4_modeling.select_topk_indices = lambda scores, budget, deterministic=False: _select_topk_indices(
    scores, budget, deterministic=True
)

SEED = 20261205
VOCAB = 320
EOS = 300
IMAGE_PAD, VIDEO_PAD, VISION_START, VISION_END = 310, 311, 308, 309
TOTAL_TOKENS = 40
PROMPT_TOKENS = 13
BLOCK = 16
HIDDEN = 64
HC = 4

TEXT_CONFIG = {
    "model_type": "qwen4_moe_text",
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": EOS,
    "eos_token_id": EOS,
    "dtype": "bfloat16",
    "full_attention_interval": 4,
    "hc_count": HC,
    "hc_lowrank": 16,
    "head_dim": 32,
    "heads_per_ngram": 2,
    "hidden_act": "silu",
    "hidden_size": HIDDEN,
    "indexer_budget": 8,
    "indexer_compress_ratio": 4,
    "indexer_head_dim": 16,
    "indexer_kv_heads": 1,
    "indexer_n_heads": 2,
    "initializer_range": 0.02,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 3 + ["full_attention"],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 16,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_value_head_dim": 16,
    "make_ngram_vocab_size_divisible_by": 64,
    "max_position_embeddings": 4096,
    "moe_intermediate_size": 32,
    "mtp": {"hybrid": True, "layer_types": ["full_attention"], "num_hidden_layers": 1},
    "mtp_num_hidden_layers": 1,
    "ngram_size": 3,
    "ngram_vocab_size_base": 1000,
    "num_attention_heads": 4,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "num_hidden_layers": 8,
    "num_key_value_heads": 2,
    "output_gate_type": "sigmoid",
    "partial_rotary_factor": 0.25,
    "ple_conv_kernel_size": 4,
    "ple_embed_dim": 32,
    "ple_layer_ids": [2],
    "rms_norm_eps": 1e-06,
    "rope_parameters": {
        "mrope_interleaved": True,
        "mrope_section": [2, 1, 1],
        "partial_rotary_factor": 0.25,
        "rope_theta": 10000,
        "rope_type": "default",
    },
    "shared_expert_intermediate_size": 32,
    "split_ngram_parts": 4,
    "tie_word_embeddings": False,
    "vocab_size": VOCAB,
}
VISION_CONFIG = {
    "model_type": "qwen4_moe_vision",
    "deepstack_visual_indexes": [],
    "depth": 2,
    "hidden_act": "gelu_pytorch_tanh",
    "hidden_size": 32,
    "in_channels": 3,
    "initializer_range": 0.02,
    "intermediate_size": 64,
    "num_heads": 2,
    "num_position_embeddings": 16,
    "out_hidden_size": HIDDEN,
    "patch_size": 16,
    "spatial_merge_size": 2,
    "temporal_patch_size": 2,
}


def model_config() -> dict:
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "image_token_id": IMAGE_PAD,
        "video_token_id": VIDEO_PAD,
        "vision_start_token_id": VISION_START,
        "vision_end_token_id": VISION_END,
        "language_model_only": False,
        "tie_word_embeddings": False,
        "text_config": TEXT_CONFIG,
        "vision_config": VISION_CONFIG,
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [BLOCK, BLOCK],
            "weight_per_tensor": False,
            "act_per_tensor": False,
            "modules_to_convert": ["ple.ple_embedding.ngram_embedding"],
            # Everything but the routed experts and the n-gram table stays BF16;
            # the published list names every such module, this one the same set
            # by suffix (transformers matches either way).
            "modules_to_not_convert": [
                "lm_head",
                "embed_tokens",
                "hyper_connection_mixer",
                "attn_hyper_connection",
                "mlp_hyper_connection",
                "linear_attn",
                "self_attn",
                "mlp.gate",
                "shared_expert",
                "shared_expert_gate",
                "ple.conv1d",
                "ple.key_proj",
                "ple.value_proj",
                "visual",
                "mtp",
            ],
        },
    }


# ---------------------------------------------------------------- init + rounding


def reinit(model: torch.nn.Module, generator: torch.Generator) -> None:
    """Weights with enough spread that every mechanism moves the logits."""

    def normal(shape, std):
        return torch.randn(shape, generator=generator, dtype=torch.float64) * std

    for name, param in model.named_parameters():
        shape = param.shape
        if name.endswith("A_log"):
            value = torch.rand(shape, generator=generator, dtype=torch.float64) * 4.0 - 2.0
        elif name.endswith("dt_bias"):
            value = normal(shape, 0.5)
        elif "linear_attn.norm" in name:
            value = 1.0 + normal(shape, 0.1)
        elif "norm" in name and len(shape) == 1:
            value = normal(shape, 0.1)
        elif name.endswith("conv1d.weight"):
            value = normal(shape, 0.5)
        elif "embed_tokens" in name or "ngram_embedding" in name:
            value = normal(shape, 1.0)
        elif "visual" in name and ("bias" in name or "norm" in name):
            value = normal(shape, 0.05) + (1.0 if name.endswith("norm1.weight") or name.endswith("norm2.weight") or "ln_q.weight" in name or "norm.weight" in name else 0.0)
        elif "pos_embed" in name:
            value = normal(shape, 0.5)
        elif name.endswith("lm_head.weight"):
            # Wide enough logits that greedy picks are well separated.
            value = normal(shape, 4.0 * shape[1] ** -0.5)
        elif len(shape) == 3:  # stacked experts [E, out, in]
            value = normal(shape, shape[-1] ** -0.5)
        elif len(shape) >= 2:
            fan_in = int(np.prod(shape[1:]))
            value = normal(shape, fan_in**-0.5)
        else:
            value = normal(shape, 0.1)
        with torch.no_grad():
            param.copy_(value)


def bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(torch.float64)


def bf16_bits(x: torch.Tensor) -> np.ndarray:
    return x.to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(np.uint16)


def fp8_block(w: torch.Tensor) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """FP8 E4M3 codes, F32 block scales and the dequantized values of `[out, in]`."""
    rows, columns = w.shape
    sr, sc = -(-rows // BLOCK), -(-columns // BLOCK)
    scale = torch.ones(sr, sc, dtype=torch.float32)
    for i in range(sr):
        for j in range(sc):
            block = w[i * BLOCK : (i + 1) * BLOCK, j * BLOCK : (j + 1) * BLOCK]
            amax = float(block.abs().max())
            scale[i, j] = amax / 448.0 if amax > 0 else 1.0
    expanded = scale.to(torch.float64).repeat_interleave(BLOCK, 0)[:rows].repeat_interleave(BLOCK, 1)[:, :columns]
    codes = (w / expanded).clamp(-448, 448).to(torch.float8_e4m3fn)
    # The product is formed in F32, as every reader does (transformers' `Fp8Dequantize`,
    # Izwi's kernels): an E4M3 value times an F32 scale can need more than 24 bits.
    deq = (codes.to(torch.float32) * expanded.to(torch.float32)).to(torch.float64)
    return codes.view(torch.uint8).numpy(), scale.numpy(), deq


def fp8_tensor(w: torch.Tensor) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """FP8 E4M3 codes, the BF16 per-tensor scale and the dequantized values."""
    scale = bf16(torch.tensor([float(w.abs().max()) / 448.0], dtype=torch.float64))
    codes = (w / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    deq = codes.to(torch.float64) * scale
    return codes.view(torch.uint8).numpy(), bf16_bits(scale), deq


# ---------------------------------------------------------------- checkpoint writer


class Writer:
    def __init__(self) -> None:
        self.files: dict[str, dict[str, tuple[str, np.ndarray]]] = {}

    def put(self, file: str, key: str, dtype: str, array: np.ndarray) -> None:
        self.files.setdefault(file, {})[key] = (dtype, np.ascontiguousarray(array))

    def write(self, out: Path) -> None:
        weight_map, total = {}, 0
        for file, tensors in sorted(self.files.items()):
            entries, blobs, offset = {"__metadata__": {"format": "pt"}}, [], 0
            for key in sorted(tensors):
                dtype, array = tensors[key]
                blob = array.tobytes()
                entries[key] = {"dtype": dtype, "shape": list(array.shape), "data_offsets": [offset, offset + len(blob)]}
                blobs.append(blob)
                offset += len(blob)
                weight_map[key] = file
            total += offset
            head = json.dumps(entries, separators=(",", ":")).encode()
            head += b" " * (-len(head) % 8)
            (out / file).write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))
        index = {"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))}
        (out / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")


FILE_MAIN = "model-00001-of-00002.safetensors"
FILE_EXTRA = "model-00002-of-00002.safetensors"


def quantize_and_write(model, mtp: torch.nn.Module, writer: Writer) -> None:
    """Round every tensor to its published form, write it, and keep the rounded value."""
    parts = TEXT_CONFIG["split_ngram_parts"]
    state = {**{k: v for k, v in model.state_dict().items()}, **{f"mtp.layers.0.{k}": v for k, v in mtp.layer.state_dict().items()}}
    for extra in ("fc_embedding", "fc_hidden", "pre_fc_norm_embedding", "pre_fc_norm_hidden"):
        for k, v in getattr(mtp, extra).state_dict().items():
            state[f"mtp.{extra}.{k}"] = v
    for k, v in mtp.hyper_connection_mixer.state_dict().items():
        state[f"mtp.hyper_connection_mixer.{k}"] = v

    rounded: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        value = value.detach()
        file = FILE_EXTRA if key.startswith("mtp.") or "ngram_embedding" in key else FILE_MAIN
        if value.dtype == torch.int64:
            writer.put(file, key, "I64", value.numpy())
            continue
        if key.endswith("mlp.experts.gate_up_proj"):
            prefix = key[: -len("gate_up_proj")]
            intermediate = value.shape[1] // 2
            deq_all = torch.empty_like(value)
            for e in range(value.shape[0]):
                for name, rows in (("gate_proj", slice(0, intermediate)), ("up_proj", slice(intermediate, None))):
                    codes, scale, deq = fp8_block(value[e, rows])
                    writer.put(file, f"{prefix}{e}.{name}.weight", "F8_E4M3", codes)
                    writer.put(file, f"{prefix}{e}.{name}.weight_scale_inv", "F32", scale)
                    deq_all[e, rows] = deq
            rounded[key] = deq_all
            continue
        if key.endswith("mlp.experts.down_proj"):
            prefix = key[: -len("down_proj")]
            deq_all = torch.empty_like(value)
            for e in range(value.shape[0]):
                codes, scale, deq = fp8_block(value[e])
                writer.put(file, f"{prefix}{e}.down_proj.weight", "F8_E4M3", codes)
                writer.put(file, f"{prefix}{e}.down_proj.weight_scale_inv", "F32", scale)
                deq_all[e] = deq
            rounded[key] = deq_all
            continue
        if key.endswith("ngram_embedding.weight"):
            prefix = key[: -len("weight")]
            codes, scale_bits, deq = fp8_tensor(value)
            per = value.shape[0] // parts
            assert per * parts == value.shape[0]
            for k in range(parts):
                writer.put(file, f"{prefix}shard_{k}.weight", "F8_E4M3", codes[k * per : (k + 1) * per])
            writer.put(file, f"{prefix}weight_scale", "BF16", scale_bits)
            rounded[key] = deq
            continue
        writer.put(file, key, "BF16", bf16_bits(value))
        rounded[key] = bf16(value)

    with torch.no_grad():
        for name, param in list(model.named_parameters()) + [
            (f"mtp.layers.0.{n}", p) for n, p in mtp.layer.named_parameters()
        ] + [(f"mtp.{n}", p) for n, p in mtp.named_parameters() if not n.startswith("layer.")]:
            if name in rounded:
                param.copy_(rounded[name])
            else:
                raise SystemExit(f"no rounded value for {name}")


class MtpHead(torch.nn.Module):
    """The published MTP head's tensors (wired in `--mtp`, not by transformers' main model)."""

    def __init__(self, config, mixer_cls) -> None:
        super().__init__()
        text = copy.deepcopy(config.text_config)
        text.layer_types = ["indexed_attention"]
        text.ple_layer_ids = []
        text.num_hidden_layers = 1
        self.layer = Qwen4MoeTextDecoderLayer(text, 0)
        h = text.hidden_size
        self.fc_embedding = torch.nn.Linear(h, h, bias=False)
        self.fc_hidden = torch.nn.Linear(h, h, bias=False)
        self.pre_fc_norm_embedding = torch.nn.Module()
        self.pre_fc_norm_embedding.weight = torch.nn.Parameter(torch.zeros(h))
        self.pre_fc_norm_hidden = torch.nn.Module()
        self.pre_fc_norm_hidden.weight = torch.nn.Parameter(torch.zeros(HC * h))
        self.hyper_connection_mixer = mixer_cls(text, use_combine=False)


# ---------------------------------------------------------------- reference outputs


def ngram_rows(tokens: list[int], ple) -> np.ndarray:
    multipliers = ple.layer_multipliers.tolist()
    sizes = ple.ngram_heads_vocab_sizes.tolist()
    offsets = ple.ngram_heads_offsets.tolist()
    heads = TEXT_CONFIG["heads_per_ngram"]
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
            for head in range(heads):
                index = (order - 2) * heads + head
                row.append(mixed % sizes[index] + offsets[index])
        rows.append(row)
    return np.array(rows, dtype=np.int64)


def f32(x: torch.Tensor) -> tuple[str, np.ndarray]:
    return "F32", x.detach().to(torch.float32).contiguous().numpy()


def build():
    """The seeded model and MTP head, rounded to the values the checkpoint stores, and their writer."""
    torch.manual_seed(SEED)
    generator = torch.Generator().manual_seed(SEED)

    config_dict = model_config()
    hf_config = Qwen4MoeConfig(**{k: v for k, v in config_dict.items() if k != "quantization_config"})
    hf_config._attn_implementation = "eager"
    hf_config.text_config._attn_implementation = "eager"
    model = Qwen4MoeForConditionalGeneration(hf_config).to(torch.float64).eval()
    mtp = MtpHead(hf_config, type(model.model.language_model.hyper_connection_mixer)).to(torch.float64).eval()
    reinit(model, generator)
    reinit(mtp, generator)

    writer = Writer()
    quantize_and_write(model, mtp, writer)
    # The grouped expert matmul has no F64 kernel; the per-expert loop is the reference.
    configs = [model.config, model.config.text_config, model.config.vision_config]
    configs += [m.config for m in mtp.modules() if hasattr(m, "config")]
    for config in configs:
        config._experts_implementation = "eager"
    return config_dict, model, mtp, writer


def text_ids() -> list[int]:
    rng = np.random.default_rng(SEED)
    ids = rng.integers(0, 300, size=TOTAL_TOKENS).tolist()
    ids[17] = EOS
    return ids


def zero_centred_rms(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + weight)


def mtp_golden(out: Path) -> None:
    """The MTP head's outputs for the checkpoint in `out` (see the module docstring)."""
    config_dict, model, mtp, writer = build()
    with tempfile.TemporaryDirectory() as scratch:
        writer.write(Path(scratch))
        for name in sorted(p.name for p in Path(scratch).iterdir()):
            if (Path(scratch) / name).read_bytes() != (out / name).read_bytes():
                raise SystemExit(f"{name} in {out} is not the checkpoint this script writes")
    print("the checkpoint in", out, "is the seeded model")

    text = model.model.language_model
    cfg = text.config
    head_cfg = copy.deepcopy(cfg)
    head_cfg.layer_types = ["indexed_attention"]
    head_cfg.ple_layer_ids = []
    head_cfg.num_hidden_layers = 1
    hidden = cfg.hidden_size
    ids = text_ids()
    recorded = {}
    handle = text.layers[-1].register_forward_hook(lambda _m, _i, output: recorded.__setitem__("streams", output))
    with torch.no_grad():
        main_out = model(input_ids=torch.tensor([ids]), use_cache=False)
    handle.remove()
    streams = recorded["streams"]
    next_token = int(main_out.logits[0, -1].argmax())

    def fuse(h: torch.Tensor, tokens: list[int]) -> torch.Tensor:
        e = text.embed_tokens(torch.tensor([tokens]))
        en = zero_centred_rms(e, mtp.pre_fc_norm_embedding.weight, cfg.rms_norm_eps)
        hn = zero_centred_rms(h, mtp.pre_fc_norm_hidden.weight, cfg.rms_norm_eps)
        n = h.shape[1]
        r = mtp.fc_embedding(en).unsqueeze(-2) + mtp.fc_hidden(hn.view(1, n, HC, hidden))
        return r.flatten(-2)

    def run(r: torch.Tensor):
        n = r.shape[1]
        position_ids = torch.arange(n).view(1, 1, -1).expand(3, 1, -1)
        position_embeddings = text.rotary_emb(r, position_ids)
        mask = create_compression_mask(config=head_cfg, inputs_embeds=r, attention_mask=None, cache=None)
        x = mtp.layer(r, position_embeddings=position_embeddings, attention_mask=mask)
        return x, model.lm_head(mtp.hyper_connection_mixer(x))

    with torch.no_grad():
        fused = fuse(streams, ids[1:] + [next_token])
        x, logits = run(fused)
        chain_token = int(logits[0, -1].argmax())
        _, chained = run(torch.cat([fused, fuse(x[:, -1:], [chain_token])], dim=1))
        # The chain adds a position; the positions before it are unchanged.
        assert float((chained[0, :-1] - logits[0]).abs().max()) < 1e-9

    golden = {
        "mtp.next_token": ("I64", np.array([next_token], dtype=np.int64)),
        "mtp.logits": f32(logits[0]),
        "mtp.chain_token": ("I64", np.array([chain_token], dtype=np.int64)),
        "mtp.chain_logits": f32(chained[0, -1:]),
    }
    write_golden(out / "golden_mtp.safetensors", golden)
    print("wrote", out / "golden_mtp.safetensors", "next", next_token, "draft", chain_token)


def write_golden(path: Path, golden: dict[str, tuple[str, np.ndarray]]) -> None:
    entries, blobs, offset = {"__metadata__": {"seed": str(SEED), "transformers": "fbdb715c41eba47b8e507e3688f55a375be27b0e"}}, [], 0
    for key in sorted(golden):
        dtype, array = golden[key]
        blob = np.ascontiguousarray(array).tobytes()
        entries[key] = {"dtype": dtype, "shape": list(array.shape), "data_offsets": [offset, offset + len(blob)]}
        blobs.append(blob)
        offset += len(blob)
    head = json.dumps(entries, separators=(",", ":")).encode()
    head += b" " * (-len(head) % 8)
    path.write_bytes(struct.pack("<Q", len(head)) + head + b"".join(blobs))


def main() -> None:
    if sys.argv[1] == "--mtp":
        mtp_golden(Path(sys.argv[2]))
        return
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    config_dict, model, mtp, writer = build()
    writer.write(out)
    (out / "config.json").write_text(json.dumps(config_dict, indent=2) + "\n")
    print("checkpoint written:", sorted(p.name for p in out.iterdir()))

    # The written checkpoint, read back by transformers' own loader, must be the model.
    from transformers import FineGrainedFP8Config

    loaded = Qwen4MoeForConditionalGeneration.from_pretrained(
        out,
        dtype=torch.float64,
        quantization_config=FineGrainedFP8Config(weight_block_size=(BLOCK, BLOCK), dequantize=True),
    ).eval()
    reference_state = model.state_dict()
    loaded_state = loaded.state_dict()

    def same(key: str) -> bool:
        if key not in loaded_state:
            return False
        got = loaded_state[key]
        if key.endswith("ngram_embedding.weight") and got.dtype == torch.float8_e4m3fn:
            # transformers keeps the table in FP8 and scales the gathered rows.
            scale = loaded_state[key[: -len("weight")] + "weight_scale"].to(torch.float64)
            got = got.to(torch.float64) * scale
        return torch.equal(reference_state[key].to(torch.float64), got.to(torch.float64))

    mismatched = [k for k in reference_state if not same(k)]
    if mismatched:
        for k in mismatched[:20]:
            got = loaded_state.get(k)
            diff = None if got is None else float((reference_state[k].double() - got.double()).abs().max())
            print("MISMATCH", k, diff)
        raise SystemExit(f"{len(mismatched)} tensors differ after transformers' load")
    print("transformers reads the written checkpoint back exactly")

    golden: dict[str, tuple[str, np.ndarray]] = {}
    rng = np.random.default_rng(SEED)
    ids = rng.integers(0, 300, size=TOTAL_TOKENS).tolist()
    ids[17] = EOS
    assert ids == text_ids()
    input_ids = torch.tensor([ids])
    with torch.no_grad():
        full = model(input_ids=input_ids, output_hidden_states=True, use_cache=False)
    logits = full.logits[0]
    golden["text.input_ids"] = ("I64", np.array(ids, dtype=np.int64))
    golden["text.logits"] = f32(logits)
    hidden = full.hidden_states
    print("hidden states recorded:", len(hidden), tuple(hidden[0].shape))
    for index, state in enumerate(hidden):
        golden[f"text.hidden.{index}"] = f32(state[0])
    text_model = model.model.language_model
    with torch.no_grad():
        recorded = {}

        def keep(name):
            def hook(_module, _inputs, output):
                recorded[name] = output

            return hook

        handles = [text_model.hyper_connection_mixer.register_forward_hook(keep("mixer"))]
        model(input_ids=input_ids, use_cache=False)
        for handle in handles:
            handle.remove()
    golden["text.mixer"] = f32(recorded["mixer"][0])

    ple = text_model.layers[1].ple.ple_embedding
    rows = ngram_rows(ids, ple)
    with torch.no_grad():
        gathered = ple.ngram_embedding.weight[torch.from_numpy(rows)].flatten(-2)
        module_out = ple(input_ids, None)[0]
    assert torch.equal(gathered, module_out), "n-gram mirror differs from the module"
    golden["text.ngram_rows"] = ("I64", rows)

    # The same sequence through transformers' cache: a prefill, then one token at a time.
    with torch.no_grad():
        step = model(input_ids=input_ids[:, :PROMPT_TOKENS], use_cache=True)
        cached = [step.logits[0]]
        cache = step.past_key_values if hasattr(step, "past_key_values") else step.cache
        for t in range(PROMPT_TOKENS, TOTAL_TOKENS):
            step = model(input_ids=input_ids[:, t : t + 1], cache=cache, use_cache=True)
            cache = step.past_key_values if hasattr(step, "past_key_values") else step.cache
            cached.append(step.logits[0])
    cached_logits = torch.cat(cached, dim=0)
    drift = float((cached_logits - logits).abs().max())
    # transformers' cached DeltaNet step runs its recurrence in F32, so the two
    # paths agree to F32 rounding, not to F64.
    print("cached vs full logits, max abs difference:", drift)
    assert drift < 1e-4, drift
    golden["text.cached_logits"] = f32(cached_logits)

    # An image prompt: 64x64 pixels = 4x4 patches of 16, merged 2x2 into 4 tokens.
    grid = torch.tensor([[1, 4, 4]])
    patches = int(grid.prod())
    pixel_values = torch.from_numpy(rng.normal(size=(patches, 3 * 2 * 16 * 16))).to(torch.float64)
    image_ids = [5, 17, VISION_START] + [IMAGE_PAD] * 4 + [VISION_END] + rng.integers(0, 300, size=6).tolist()
    image_input = torch.tensor([image_ids])
    mm_types = (image_input == IMAGE_PAD).to(torch.int32)
    with torch.no_grad():
        features = model.model.get_image_features(pixel_values=pixel_values, image_grid_thw=grid)
        features = features.pooler_output if hasattr(features, "pooler_output") else features
        if isinstance(features, (list, tuple)):
            features = torch.cat(list(features), dim=0)
        model.model.rope_deltas = None
        image_out = model(
            input_ids=image_input,
            pixel_values=pixel_values,
            image_grid_thw=grid,
            mm_token_type_ids=mm_types,
            use_cache=False,
        )
        position_ids, _ = model.model.get_rope_index(
            image_input, mm_token_type_ids=mm_types, image_grid_thw=grid, attention_mask=torch.ones_like(image_input)
        )
    golden["image.input_ids"] = ("I64", np.array(image_ids, dtype=np.int64))
    golden["image.pixel_values"] = f32(pixel_values)
    golden["image.grid_thw"] = ("I64", grid.numpy().astype(np.int64))
    golden["image.position_ids"] = ("I64", position_ids[:, 0].numpy().astype(np.int64))
    golden["image.features"] = f32(features)
    golden["image.logits"] = f32(image_out.logits[0])

    write_golden(out / "golden.safetensors", golden)
    print("wrote", out / "golden.safetensors", "logit range", float(logits.min()), float(logits.max()))


if __name__ == "__main__":
    main()

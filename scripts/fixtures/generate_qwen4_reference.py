#!/usr/bin/env python3
"""Writes the Qwen4-35B-A3B-FP8 parity reference for izwi's ignored
real-checkpoint test (`qwen4::reference_tests`).

Runs the published checkpoint with Hugging Face Transformers
(`Qwen4MoeForConditionalGeneration`, BF16 compute, the FP8 experts as
published) over a few conversations and records, per case: the prompt ids
as the published chat encoder (`encoding_qwen4.py`) and tokenizer
(`tiktoken.model`) make them, the logits after the prompt's last token, the
first 16 greedy tokens with their logits' top 5 (ids and values), and the
greedy reply.

The cases cover the default effort, thinking off, a second turn, and a
prompt of about 3,000 tokens, past the 2,051 tokens where QSA attention
turns sparse.

Needs a CUDA GPU that holds the checkpoint (80 GB) and Transformers with
`qwen4_moe` (the main branch on 2026-12-05 or a release after it):

    pip install "git+https://github.com/huggingface/transformers" torch tiktoken accelerate
    python scripts/fixtures/generate_qwen4_reference.py \\
        --model /models/Qwen4-35B-A3B-FP8 \\
        --out crates/izwi-core/tests/fixtures/qwen4/reference.json

`--dtype float32 --device cpu` computes the reference in F32 on the host
instead (about 140 GB of memory, slower): the reference to settle a
difference between a 16-bit GPU run and izwi's host trunk, since both carry
rounding of their own.

`--model` is the checkpoint folder at the pinned revision, with
`encoding_qwen4.py`, `tiktoken.model` and `tokenizer_config.json` beside the
weights. Then, on a machine with 64 GB of memory or more:

    IZWI_QWEN4_MODEL_DIR=/models/Qwen4-35B-A3B-FP8 \\
    cargo test -p izwi-core --release --lib qwen4::reference_tests -- --ignored --nocapture
"""

import argparse
import json
import pathlib
import sys

import torch
from transformers import Qwen4MoeForConditionalGeneration

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from generate_qwen4_template_goldens import Tokenizer, load_encoder  # noqa: E402

REVISION = "4d35041fcd017a5608bd83bb65388757919d029c"
STEPS = 16


def long_passage():
    """About 3,000 tokens of numbered sentences, one of them unlike the rest."""
    sentences = []
    for i in range(1, 241):
        if i == 173:
            sentences.append(f"Sentence {i}: the lighthouse keeper paints the door green.")
        else:
            sentences.append(f"Sentence {i}: the river flows past field number {i}.")
    return " ".join(sentences)


CASES = [
    {
        "name": "default_effort",
        "messages": [{"role": "user", "content": "Name the three primary colours."}],
        "options": {},
    },
    {
        "name": "thinking_off",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant. Answer briefly."},
            {"role": "user", "content": "What is the capital of Zimbabwe?"},
        ],
        "options": {"reasoning_effort": "off"},
    },
    {
        "name": "second_turn",
        "messages": [
            {"role": "user", "content": "Give me a number between one and ten."},
            {"role": "assistant", "content": "Seven."},
            {"role": "user", "content": "Now double it."},
        ],
        "options": {"reasoning_effort": "low"},
    },
    {
        "name": "sparse_context",
        "messages": [
            {
                "role": "user",
                "content": long_passage() + "\n\nWhich sentence mentions the lighthouse? Answer with its number.",
            }
        ],
        "options": {"reasoning_effort": "off"},
    },
]


def summary(logits):
    values = logits.detach().float().flatten().cpu()
    top = torch.topk(values, 5)
    return {
        "first": values[:16].tolist(),
        "mean": values.mean().item(),
        "top5": top.indices.tolist(),
        "top5_logits": top.values.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()

    published = pathlib.Path(args.model)
    tokenizer = Tokenizer(published)
    encoder = load_encoder(published).Qwen4ChatEncoder(tokenizer)
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        args.model,
        revision=REVISION,
        torch_dtype=getattr(torch, args.dtype),
        device_map=args.device,
    ).eval()

    cases = []
    for case in CASES:
        options = {"add_generation_prompt": True, **case["options"]}
        segments = encoder.encode(case["messages"], None, **options)
        ids = encoder.to_tokens(segments)
        input_ids = torch.tensor([ids], device=model.device)
        with torch.no_grad():
            prefill = model(input_ids=input_ids)
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
            )
        tokens = generated.sequences[0, len(ids):].tolist()
        steps = [summary(score[0]) for score in generated.scores[:STEPS]]
        cases.append(
            {
                "name": case["name"],
                "messages": case["messages"],
                "options": case["options"],
                "prompt_ids": ids,
                "last_logits": summary(prefill.logits[0, -1]),
                "tokens": tokens,
                "top5": [step["top5"] for step in steps],
                "top5_logits": [step["top5_logits"] for step in steps],
                "text": tokenizer.decode(tokens),
            }
        )
        print(case["name"], len(ids), "prompt tokens:", cases[-1]["text"][:80].replace("\n", " "))

    pathlib.Path(args.out).write_text(
        json.dumps(
            {
                "revision": REVISION,
                "transformers": __import__("transformers").__version__,
                "dtype": args.dtype,
                "device": args.device,
                "cases": cases,
            },
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

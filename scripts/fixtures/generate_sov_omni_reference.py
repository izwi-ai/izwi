#!/usr/bin/env python3
"""Writes the SOV-Omni-1-Mini parity reference for izwi's ignored
real-checkpoint test (`sov_omni::reference_tests`).

Runs the published model with its own remote code (Transformers, BF16, on a
CUDA GPU with at least 80 GB) over a few conversations and records, per
case: the prompt ids, the audio embeddings' summary (as the model runs them,
in BF16, and with the encoder and projector in F32), the logits after the
prompt's last token, the first 16 greedy tokens with their logits' top 5 (ids and values),
and the greedy reply.

The cases: every WAV file of a directory as a single spoken user turn, the
first two files together in one turn with text between them, and one
text-only turn.

    pip install "transformers>=5.14" torch librosa accelerate
    python scripts/fixtures/generate_sov_omni_reference.py \
        --model /models/SOV-Omni-1-Mini --audio-dir clips/ \
        --out crates/izwi-core/tests/fixtures/sov_omni/reference.json

Then on the same machine:

    IZWI_SOV_OMNI_MODEL_DIR=/models/SOV-Omni-1-Mini \
    IZWI_SOV_OMNI_AUDIO_DIR=clips/ \
    cargo test -p izwi-core --features cuda --lib sov_omni::reference_tests -- --ignored
"""

import argparse
import json
import pathlib

import librosa
import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

REVISION = "7afe5258479f60e3a1f00d44070fd8ced82f3bb4"
SYSTEM = "You are a helpful assistant. Answer briefly."
TEXT_QUESTION = "Name the three primary colours."
BETWEEN = "And this is the second recording. What do the two have in common?"


def summary(tensor):
    values = tensor.detach().float().flatten().cpu()
    return {
        "shape": list(tensor.shape),
        "mean": values.mean().item(),
        "abs_mean": values.abs().mean().item(),
        "first": values[:16].tolist(),
        # One norm per row of a matrix (per audio embedding).
        "row_norms": tensor.detach().float().norm(dim=-1).flatten().cpu().tolist()
        if tensor.dim() == 2
        else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--audio-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()

    processor = AutoProcessor.from_pretrained(
        args.model, trust_remote_code=True, revision=REVISION
    )
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model,
        trust_remote_code=True,
        revision=REVISION,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    ).eval()

    files = sorted(pathlib.Path(args.audio_dir).glob("*.wav"))
    if not files:
        raise SystemExit(f"no .wav files in {args.audio_dir}")
    audio = {
        path.name: librosa.load(path, sr=16000, mono=True)[0] for path in files
    }

    def clip(name):
        return {"type": "audio", "audio": audio[name]}

    # A case is (name, the files it uses in order, the user turn's parts).
    turns = [(name, [name], [clip(name)]) for name in audio]
    if len(files) >= 2:
        first, second = files[0].name, files[1].name
        turns.append(
            (
                "two_clips",
                [first, second],
                [clip(first), {"type": "text", "text": BETWEEN}, clip(second)],
            )
        )
    turns.append(("text_only", [], [{"type": "text", "text": TEXT_QUESTION}]))

    cases = []
    for name, used, parts in turns:
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": parts},
        ]
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(model.device, dtype=model.dtype)
        with torch.no_grad():
            embeddings = exact = None
            if used:
                audio = {
                    "audio_values": inputs["audio_values"],
                    "audio_lens": inputs["audio_lens"],
                    "audio_token_len": inputs["audio_token_len"],
                }
                embeddings = torch.cat(model._encode_audio(**audio), dim=0)
                # The same encoder and projector in F32: BF16 moves some
                # embeddings by several percent, and this is the measure of
                # how far a correct BF16 run may sit from another.
                model.audio_tower.float()
                model.multi_modal_projector.float()
                audio["audio_values"] = audio["audio_values"].float()
                exact = torch.cat(model._encode_audio(**audio), dim=0)
                model.audio_tower.to(torch.bfloat16)
                model.multi_modal_projector.to(torch.bfloat16)
            prefill = model(**inputs)
            generated = model.generate(
                **inputs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
            )
        prompt_len = inputs["input_ids"].shape[1]
        tokens = generated.sequences[0, prompt_len:].tolist()
        top5 = [
            torch.topk(score[0].float(), 5).indices.tolist()
            for score in generated.scores[:16]
        ]
        top5_logits = [
            torch.topk(score[0].float(), 5).values.tolist()
            for score in generated.scores[:16]
        ]
        cases.append(
            {
                "name": name,
                "files": used,
                "system": SYSTEM,
                # The user turn as izwi's server passes it on: each clip is
                # the audio placeholder, text parts as written.
                "user": "".join(
                    "<|audio|>" if part["type"] == "audio" else part["text"]
                    for part in parts
                ),
                "prompt_ids": inputs["input_ids"][0].tolist(),
                "audio_embeddings": None if embeddings is None else summary(embeddings),
                "audio_embeddings_f32": None if exact is None else summary(exact),
                "last_logits": summary(prefill.logits[0, -1]),
                "tokens": tokens,
                "top5": top5,
                "top5_logits": top5_logits,
                "text": processor.decode(tokens, skip_special_tokens=True).strip(),
            }
        )
        print(name, cases[-1]["text"][:80])

    pathlib.Path(args.out).write_text(
        json.dumps({"revision": REVISION, "cases": cases}, indent=1) + "\n"
    )


if __name__ == "__main__":
    main()

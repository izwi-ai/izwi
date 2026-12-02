#!/usr/bin/env python3
"""Generate a Kokoro-82M reference with upstream's code, for the parity test
`kokoro_local_matches_the_upstream_reference_if_env_set`.

The reference is hexgrad/kokoro (Apache-2.0): its `KModel` run in F32 on the
CPU, from phoneme tokens, with the sine source's random phase zeroed and its
noise replaced by one fixed draw saved in the reference. izwi's test injects
the same noise, then compares token ids, predicted durations (exactly), the
F0 and noise curves, the sine source and the waveform. (Zeroing the noise
instead leaves the source's STFT phase undefined in silent stretches, where
any two FFTs disagree.)

Needs torch, transformers and safetensors, the upstream sources and the
model directory izwi downloads (config.json, kokoro-v1_0.pth, voices/):

  git clone https://github.com/hexgrad/kokoro /tmp/kokoro-src
  python3 scripts/fixtures/generate_kokoro_reference.py \\
      --kokoro-src /tmp/kokoro-src/kokoro \\
      --model-dir "$IZWI_MODELS_DIR/Kokoro-82M" \\
      --phonemes "həlˈO wˈɜɹld." --voice af_heart \\
      --out /tmp/kokoro-reference.safetensors

`--kokoro-src` is the directory holding model.py, modules.py and
istftnet.py. `--phonemes` is the phoneme string izwi feeds the model for the
text (`KokoroPreparedRequest::phonemes`); upstream's own G2P (misaki) is not
part of this reference. Then run the test with IZWI_KOKORO_MODEL_DIR and
IZWI_KOKORO_REFERENCE set.
"""
import argparse
import importlib
import json
import pathlib
import sys
import types


def load_upstream(src: pathlib.Path):
    """Import upstream's model module without its pipeline (which needs misaki)."""
    package = types.ModuleType('kokoro')
    package.__path__ = [str(src)]
    sys.modules['kokoro'] = package
    try:
        import loguru  # noqa: F401
    except ImportError:
        stub = types.ModuleType('loguru')
        stub.logger = types.SimpleNamespace(
            debug=lambda *a, **k: None, info=lambda *a, **k: None, warning=lambda *a, **k: None)
        sys.modules['loguru'] = stub
    try:
        import attr  # noqa: F401  (an unused import of upstream's custom_stft.py)
    except ImportError:
        stub = types.ModuleType('attr')
        stub.attr = None
        sys.modules['attr'] = stub
    return importlib.import_module('kokoro.model')


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--kokoro-src', required=True, type=pathlib.Path)
    parser.add_argument('--model-dir', required=True, type=pathlib.Path)
    parser.add_argument('--phonemes', required=True)
    parser.add_argument('--voice', default='af_heart')
    parser.add_argument('--speed', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=7, help='seed of the injected source noise')
    parser.add_argument('--out', required=True, type=pathlib.Path)
    args = parser.parse_args()

    import torch
    from safetensors.torch import save_file

    model_module = load_upstream(args.kokoro_src)
    config = json.loads((args.model_dir / 'config.json').read_text(encoding='utf-8'))
    model = model_module.KModel(
        repo_id='hexgrad/Kokoro-82M',
        config=str(args.model_dir / 'config.json'),
        model=str(args.model_dir / 'kokoro-v1_0.pth'),
    ).eval()

    # Upstream drops characters outside the vocabulary.
    ids = [config['vocab'][p] for p in args.phonemes if p in config['vocab']]
    if len(ids) + 2 > model.context_length:
        sys.exit(f'{len(ids) + 2} tokens exceed the context length {model.context_length}')
    input_ids = torch.LongTensor([[0, *ids, 0]])
    pack = torch.load(args.model_dir / 'voices' / f'{args.voice}.pt', weights_only=True)
    ref_s = pack[len(args.phonemes) - 1].reshape(1, -1).float()

    # The sine source's only random draws: the initial phase (`torch.rand`,
    # zeroed) and the additive noise (`torch.randn_like`, replaced by one
    # fixed draw that is saved for izwi to inject). The noise of the unused
    # `noi_source` branch is zeroed.
    torch.rand = lambda *size, **kw: torch.zeros(*size)
    drawn = {}

    def fixed_noise(like, **_kw):
        if like.shape[-1] == 9 and 'noise' not in drawn:
            drawn['noise'] = torch.randn(like.shape, generator=torch.Generator().manual_seed(args.seed))
            return drawn['noise']
        return torch.zeros_like(like)

    torch.randn_like = fixed_noise

    with torch.no_grad():
        # `KModel.forward_with_tokens`, keeping the intermediates.
        lengths = torch.full((1,), input_ids.shape[-1], dtype=torch.long)
        text_mask = torch.arange(lengths.max()).unsqueeze(0).expand(1, -1).type_as(lengths)
        text_mask = torch.gt(text_mask + 1, lengths.unsqueeze(1))
        bert_dur = model.bert(input_ids, attention_mask=(~text_mask).int())
        d_en = model.bert_encoder(bert_dur).transpose(-1, -2)
        s = ref_s[:, 128:]
        d = model.predictor.text_encoder(d_en, s, lengths, text_mask)
        x, _ = model.predictor.lstm(d)
        duration = torch.sigmoid(model.predictor.duration_proj(x)).sum(axis=-1) / args.speed
        pred_dur = torch.round(duration).clamp(min=1).long().squeeze()
        indices = torch.repeat_interleave(torch.arange(input_ids.shape[1]), pred_dur)
        aln = torch.zeros((input_ids.shape[1], indices.shape[0]))
        aln[indices, torch.arange(indices.shape[0])] = 1
        aln = aln.unsqueeze(0)
        f0, noise = model.predictor.F0Ntrain(d.transpose(-1, -2) @ aln, s)
        t_en = model.text_encoder(input_ids, lengths, text_mask)
        captured = {}
        hook = model.decoder.generator.m_source.register_forward_hook(
            lambda _module, _inputs, output: captured.update(source=output[0]))
        audio = model.decoder(t_en @ aln, f0, noise, ref_s[:, :128]).squeeze()
        hook.remove()

    save_file(
        {
            'input_ids': input_ids.to(torch.int64),
            'ref_s': ref_s.contiguous(),
            'duration': duration.squeeze(0).float().contiguous(),
            'pred_dur': pred_dur.to(torch.int64),
            'f0': f0.squeeze(0).float().contiguous(),
            'noise': noise.squeeze(0).float().contiguous(),
            'source_noise': drawn['noise'].reshape(-1, 9).float().contiguous(),
            'harmonic_source': captured['source'].reshape(-1).float().contiguous(),
            'audio': audio.float().contiguous(),
            'phonemes_utf8': torch.tensor(list(args.phonemes.encode('utf-8')), dtype=torch.uint8),
            'voice_utf8': torch.tensor(list(args.voice.encode('utf-8')), dtype=torch.uint8),
            'speed': torch.tensor([args.speed], dtype=torch.float32),
        },
        str(args.out),
    )
    print(f'wrote {args.out}: {len(ids)} tokens, {int(pred_dur.sum())} frames, '
          f'{audio.numel()} samples ({audio.numel() / 24000:.2f} s)')


if __name__ == '__main__':
    main()

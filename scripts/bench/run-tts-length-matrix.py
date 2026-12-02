#!/usr/bin/env python3
"""TTS latency by text length against a running izwi-server (Python stdlib only).

One request at a time, for four English texts (about 3, 11, 23 and 44 s of
speech), buffered and streamed. Each point is the median of N requests after
one warm-up request, with the same seed every time:

  wall_ms         request sent to last byte
  first_audio_ms  request sent to the first 100 ms of audio (streamed: the
                  first chunk; buffered: the whole response)
  x_realtime      seconds of audio per second of wall time

  run-tts-length-matrix.py --base http://127.0.0.1:8080 --model Kokoro-82M \
      --voice af_heart --out target/tts-length/kokoro.json
  run-tts-length-matrix.py compare OLD.json NEW.json

`compare` prints a Markdown table of two runs. The model must already be
loaded. Use run-tts-concurrency.py for throughput under concurrent requests.
"""
import argparse
import json
import statistics
import sys
import time
import urllib.request

PARAGRAPH = (
    'Speech models turn text into sound in several steps, and each step has its own cost. '
    'The first step reads the words and decides how long every sound should last. '
    'The second step draws the melody of the voice, rising for a question and falling at the '
    'end of a thought. The last step paints the waveform itself, twenty four thousand samples '
    'for every second you hear.')
TEXTS = {
    'short': 'The quick brown fox jumps over the lazy dog.',
    'medium': '. '.join(PARAGRAPH.split('. ')[:2]) + '.',
    'long': PARAGRAPH,
    'xlong': PARAGRAPH + ' ' + PARAGRAPH,
}
WAV_HEADER_BYTES = 44
FIRST_AUDIO_BYTES = 4800  # 100 ms of 24 kHz mono s16.
BYTES_PER_SECOND = 48000


def synthesize(base, body, timeout):
    request = urllib.request.Request(
        base + '/v1/audio/speech', data=json.dumps(body).encode(),
        headers={'Content-Type': 'application/json'})
    started = time.perf_counter()
    first_audio, total = None, 0
    with urllib.request.urlopen(request, timeout=timeout) as response:
        while True:
            block = response.read(4096)
            if not block:
                break
            total += len(block)
            if first_audio is None and total >= WAV_HEADER_BYTES + FIRST_AUDIO_BYTES:
                first_audio = time.perf_counter() - started
    wall = time.perf_counter() - started
    return {'wall': wall, 'first_audio': first_audio or wall,
            'audio_s': max(total - WAV_HEADER_BYTES, 0) / BYTES_PER_SECOND}


def run(args):
    points = {}
    for name, text in TEXTS.items():
        if args.texts and name not in args.texts:
            continue
        for stream in (False, True):
            body = {'model': args.model, 'input': text, 'response_format': 'wav', 'seed': args.seed}
            if args.voice:
                body['voice'] = args.voice
            if stream:
                body['stream_format'] = 'audio'
            synthesize(args.base, body, args.timeout)  # Warm-up, not measured.
            records = [synthesize(args.base, body, args.timeout) for _ in range(args.iterations)]
            walls = sorted(record['wall'] for record in records)
            wall = statistics.median(walls)
            audio = records[0]['audio_s']
            point = {
                'chars': len(text),
                'audio_s': round(audio, 2),
                'wall_ms': round(wall * 1000, 1),
                'wall_min_ms': round(walls[0] * 1000, 1),
                'wall_max_ms': round(walls[-1] * 1000, 1),
                'first_audio_ms': round(
                    statistics.median(record['first_audio'] for record in records) * 1000, 1),
                'x_realtime': round(audio / wall, 1) if wall else 0.0,
            }
            key = f"{name}-{'stream' if stream else 'buffered'}"
            points[key] = point
            print(key, json.dumps(point), flush=True)
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as handle:
            json.dump({'model': args.model, 'voice': args.voice, 'iterations': args.iterations,
                       'points': points}, handle, indent=1)


def compare(args):
    old, new = (json.load(open(path, encoding='utf-8'))['points'] for path in (args.old, args.new))
    print('| text | mode | audio s | old ms | new ms | speed-up | old first audio ms | new first audio ms |')
    print('|---|---|---|---|---|---|---|---|')
    for key, after in new.items():
        before = old.get(key)
        if not before:
            continue
        name, mode = key.rsplit('-', 1)
        print(f"| {name} | {mode} | {after['audio_s']} | {before['wall_ms']} | {after['wall_ms']} | "
              f"{before['wall_ms'] / after['wall_ms']:.2f}x | {before['first_audio_ms']} | "
              f"{after['first_audio_ms']} |")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == 'compare':
        parser = argparse.ArgumentParser(description='Compare two length-matrix runs.')
        parser.add_argument('command')
        parser.add_argument('old')
        parser.add_argument('new')
        return compare(parser.parse_args())
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--base', default='http://127.0.0.1:8080')
    parser.add_argument('--model', required=True)
    parser.add_argument('--voice')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--iterations', type=int, default=5)
    parser.add_argument('--texts', type=lambda v: v.split(','), help='subset of short,medium,long,xlong')
    parser.add_argument('--timeout', type=float, default=1800)
    parser.add_argument('--out')
    run(parser.parse_args())


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Write a manifest of synthetic clips for CPU tests of the schedule.

The clips are low-level noise, so they carry no speech; their durations
follow a seeded draw near LibriSpeech test-clean's spread (about 2 to
20 s, median about 6 s). Use them only against a stand-in engine, where
the audio is not decoded, to test the client and the schedule.

Usage: synthetic_manifest.py OUT_DIR [--count 600] [--seed 0]
"""

from __future__ import annotations

import argparse
import hashlib
import math
import random
import wave
from pathlib import Path

from asrbench.manifest import write_manifest

RATE = 16_000


def main() -> None:
    """Write OUT_DIR/clips/*.wav and OUT_DIR/manifest.json."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--count", type=int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--tail-ms",
        type=int,
        default=None,
        help="end every clip this long after a 160 ms boundary",
    )
    args = parser.parse_args()
    draw = random.Random(args.seed)
    clips_dir = args.out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    clips = []
    for index in range(args.count):
        seconds = min(20.0, max(2.0, math.exp(draw.gauss(math.log(6.0), 0.55))))
        if args.tail_ms is not None:
            seconds = math.floor(seconds / 0.16) * 0.16 + args.tail_ms / 1000
        frames = int(round(seconds * RATE))
        samples = (draw.randint(-64, 64) for _ in range(frames))
        pcm = b"".join(v.to_bytes(2, "little", signed=True) for v in samples)
        clip_id = f"synthetic-{index:04d}"
        path = clips_dir / f"{clip_id}.wav"
        with wave.open(str(path), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(RATE)
            handle.writeframes(pcm)
        clips.append(
            {
                "id": clip_id,
                "audio": f"clips/{clip_id}.wav",
                "pcm_sha256": "sha256:" + hashlib.sha256(pcm).hexdigest(),
                "duration_s": round(frames / RATE, 6),
                "reference": "synthetic",
            }
        )
    write_manifest(
        args.out_dir / "manifest.json",
        manifest_id=f"synthetic-{args.count}-seed{args.seed}"
        + ("" if args.tail_ms is None else f"-tail{args.tail_ms}"),
        language="en-US",
        clips=clips,
        note="Synthetic noise for CPU tests of the client; no speech.",
    )


if __name__ == "__main__":
    main()

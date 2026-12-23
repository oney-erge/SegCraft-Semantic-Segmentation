"""Measure how many frames per second SegCraft handles, always in the same way.

    python scripts/benchmark.py street.mp4 --models everyday objects-fast --seconds 10

Every model runs twice on the same part of the video, and the second run counts, because the first one also waits for the
disk and for the GPU to start up. The time covers everything after loading the model file: decoding, the model, painting
and encoding both result videos. Close other programs that use the GPU first. Use the public-domain video that
assets/CREDITS.md names to compare with other people.
"""

from __future__ import annotations

import argparse
import tempfile

import segcraft
from segcraft.runtime import collect, describe
from segcraft.video import read_info


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure frames per second on a video.")
    parser.add_argument("video")
    parser.add_argument("--models", nargs="+", default=["everyday", "objects-fast"])
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    info = read_info(args.video)
    print(describe(collect()), f"Video: {info.width}x{info.height}, {info.fps:g} frames per second", sep="\n", end="\n\n")
    print("| Model | Frames | Frames per second | Device |\n|---|---|---|---|")
    for model in args.models:
        with tempfile.TemporaryDirectory() as folder:
            for _ in range(2):
                result = segcraft.predict(args.video, model=model, output=folder, max_seconds=args.seconds, device=args.device)
        print(f"| {model} | {result['frames']} | {result['per_second']:.1f} | {result['device']} |", flush=True)


if __name__ == "__main__":
    main()

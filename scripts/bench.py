#!/usr/bin/env python
"""Bench one or more codecs over a directory of audio files."""
from __future__ import annotations

import argparse
from pathlib import Path

from sta.codecs import build, list_codecs
from sta.runner import benchmark


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--codec", required=True,
                   help=f"one of: {','.join(list_codecs())}")
    p.add_argument("--audio-dir", required=True)
    p.add_argument("--ext", default="wav")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--bandwidth", type=float, default=None,
                   help="kbps target (encodec only)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    paths = sorted(Path(args.audio_dir).glob(f"*.{args.ext}"))
    if args.limit:
        paths = paths[: args.limit]
    if not paths:
        raise SystemExit(f"no .{args.ext} files in {args.audio_dir}")

    kw = {}
    if args.codec == "encodec" and args.bandwidth is not None:
        kw["bandwidth"] = args.bandwidth
    codec = build(args.codec, **kw)
    print(f"benchmarking {codec} on {len(paths)} files")
    agg = benchmark(codec, paths, out_dir=args.out_dir)
    for k, v in agg.items():
        if isinstance(v, float):
            print(f"  {k:>22s} = {v:.4f}")
        else:
            print(f"  {k:>22s} = {v}")


if __name__ == "__main__":
    main()

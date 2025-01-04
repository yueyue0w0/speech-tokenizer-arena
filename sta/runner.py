"""Run a codec across a directory of wav files and collect metrics."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterable

import numpy as np

from .codecs.base import BaseCodec
from .io import load_audio
from .metrics import (si_sdr, mel_l1, codebook_utilization,
                      codebook_entropy)
from .types import AudioClip


def benchmark(
    codec: BaseCodec,
    audio_paths: Iterable[str | Path],
    target_sr: int | None = None,
    out_dir: str | Path | None = None,
) -> dict:
    """Encode every clip, decode if supported, score, return aggregate dict."""
    if target_sr is None:
        target_sr = codec.expected_sample_rate

    rows = []
    t0 = time.time()
    for p in audio_paths:
        clip = load_audio(p, target_sr=target_sr)
        tokens = codec.encode(clip)
        row = {
            "name": clip.name,
            "duration_sec": clip.duration(),
            "raw_bps": float(tokens.raw_bits_per_second or codec.bits_per_second()),
            "codebook_util": codebook_utilization(tokens),
            "codebook_entropy_bits": codebook_entropy(tokens),
        }
        if codec.supports_decode():
            recon = codec.decode(tokens)
            row["si_sdr_db"] = si_sdr(clip.waveform, recon.waveform)
            row["mel_l1"] = mel_l1(clip.waveform, recon.waveform,
                                   sr=clip.sample_rate)
        rows.append(row)

    aggregate = {
        "codec": codec.name,
        "n_clips": len(rows),
        "elapsed_sec": time.time() - t0,
        "mean_raw_bps": float(np.mean([r["raw_bps"] for r in rows])) if rows else 0,
        "mean_codebook_util": float(np.mean([r["codebook_util"] for r in rows])) if rows else 0,
    }
    if rows and "si_sdr_db" in rows[0]:
        aggregate["mean_si_sdr_db"] = float(np.mean([r["si_sdr_db"] for r in rows]))
        aggregate["mean_mel_l1"] = float(np.mean([r["mel_l1"] for r in rows]))

    if out_dir:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with (out_dir / "per_clip.jsonl").open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        (out_dir / "aggregate.json").write_text(
            json.dumps(aggregate, indent=2))
    return aggregate

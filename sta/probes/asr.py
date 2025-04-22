"""ASR WER probe.

Compare WER on:
  - original audio
  - decoded audio (codec roundtrip)

The user supplies an ASR callable: (waveform: np.ndarray, sr: int) -> str.
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np

from ..codecs.base import BaseCodec
from ..io import load_audio


def _wer(ref: str, hyp: str) -> float:
    r = ref.lower().split()
    h = hyp.lower().split()
    if not r:
        return 0.0 if not h else 1.0
    # standard DP edit distance
    dp = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        dp[i][0] = i
    for j in range(len(h) + 1):
        dp[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i-1] == h[j-1] else 1
            dp[i][j] = min(dp[i-1][j] + 1, dp[i][j-1] + 1, dp[i-1][j-1] + cost)
    return dp[len(r)][len(h)] / len(r)


def asr_wer_probe(
    codec: BaseCodec,
    audio_paths: Iterable[str],
    transcripts: dict[str, str],
    asr_fn: Callable[[np.ndarray, int], str],
) -> dict:
    """Returns dict with WER on original vs roundtripped audio."""
    if not codec.supports_decode():
        raise ValueError(f"codec {codec.name} does not support decode")

    orig_wers, recon_wers = [], []
    for p in audio_paths:
        clip = load_audio(p, target_sr=codec.expected_sample_rate)
        if clip.name not in transcripts:
            continue
        ref = transcripts[clip.name]
        orig_wers.append(_wer(ref, asr_fn(clip.waveform, clip.sample_rate)))
        recon = codec.decode(codec.encode(clip))
        recon_wers.append(_wer(ref, asr_fn(recon.waveform, clip.sample_rate)))

    return {
        "n": len(orig_wers),
        "orig_wer": float(np.mean(orig_wers)) if orig_wers else 0.0,
        "recon_wer": float(np.mean(recon_wers)) if recon_wers else 0.0,
        "delta": float(np.mean(recon_wers) - np.mean(orig_wers)) if orig_wers else 0.0,
    }

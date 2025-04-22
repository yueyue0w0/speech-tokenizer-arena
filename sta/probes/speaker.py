"""Speaker similarity probe.

For each pair (clip, decoded clip), compute cosine similarity between
speaker embeddings. Higher = the codec preserves speaker identity better.
"""
from __future__ import annotations

from typing import Callable, Iterable

import numpy as np

from ..codecs.base import BaseCodec
from ..io import load_audio


def _eer_from_pairs(scores: list[float], labels: list[int]) -> float:
    """Compute EER from same/different pair scores. Crude implementation."""
    pairs = sorted(zip(scores, labels), reverse=True)
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    tp = fp = 0
    best = 1.0
    for s, lab in pairs:
        if lab == 1:
            tp += 1
        else:
            fp += 1
        far = fp / max(n_neg, 1)
        frr = 1 - tp / max(n_pos, 1)
        if abs(far - frr) < best:
            best = abs(far - frr)
    return float((far + frr) / 2)


def speaker_eer_probe(
    codec: BaseCodec,
    audio_paths: Iterable[str],
    speaker_labels: dict[str, str],
    embed_fn: Callable[[np.ndarray, int], np.ndarray],
) -> dict:
    """Mean cosine sim between original and decoded for same speaker."""
    if not codec.supports_decode():
        raise ValueError(f"codec {codec.name} does not support decode")
    sims = []
    for p in audio_paths:
        clip = load_audio(p, target_sr=codec.expected_sample_rate)
        if clip.name not in speaker_labels:
            continue
        recon = codec.decode(codec.encode(clip))
        a = embed_fn(clip.waveform, clip.sample_rate)
        b = embed_fn(recon.waveform, clip.sample_rate)
        a = a / (np.linalg.norm(a) + 1e-8)
        b = b / (np.linalg.norm(b) + 1e-8)
        sims.append(float(np.dot(a, b)))
    return {"n": len(sims),
            "mean_self_cosine": float(np.mean(sims)) if sims else 0.0}

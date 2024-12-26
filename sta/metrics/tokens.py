"""Token-side metrics: bitrate, codebook utilization, entropy."""
from __future__ import annotations

import numpy as np

from ..types import TokenizedAudio


def codebook_utilization(tokens: TokenizedAudio) -> float:
    """Fraction of unique codes used out of the codebook size."""
    used = len(np.unique(tokens.codes))
    return used / max(tokens.codebook_size, 1)


def per_codebook_utilization(tokens: TokenizedAudio) -> list[float]:
    out = []
    for cb in range(tokens.n_codebooks):
        used = len(np.unique(tokens.codes[cb]))
        out.append(used / max(tokens.codebook_size, 1))
    return out


def codebook_entropy(tokens: TokenizedAudio, eps: float = 1e-12) -> float:
    """Entropy of the code distribution in bits.

    Closer to log2(codebook_size) is better — indicates uniform usage.
    """
    flat = tokens.codes.flatten()
    counts = np.bincount(flat, minlength=tokens.codebook_size).astype(np.float64)
    p = counts / max(counts.sum(), 1)
    return float(-np.sum(p * np.log2(p + eps)))


def effective_bits_per_second(tokens: TokenizedAudio,
                              duration_sec: float) -> float:
    """Approximate bps using the actual entropy of the codes."""
    h_bits = codebook_entropy(tokens)
    return tokens.n_codebooks * tokens.frame_rate * h_bits

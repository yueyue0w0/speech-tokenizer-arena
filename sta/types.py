"""Common types used across the arena."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class AudioClip:
    """A single mono audio clip."""
    waveform: np.ndarray  # shape (T,), float32 in [-1, 1]
    sample_rate: int
    name: str = ""
    meta: dict = field(default_factory=dict)

    def duration(self) -> float:
        return len(self.waveform) / self.sample_rate

    def __post_init__(self) -> None:
        if self.waveform.ndim != 1:
            raise ValueError(f"expected mono waveform, got shape {self.waveform.shape}")
        if self.waveform.dtype != np.float32:
            self.waveform = self.waveform.astype(np.float32)


@dataclass
class TokenizedAudio:
    """Output of a codec/tokenizer."""
    codes: np.ndarray            # shape (n_codebooks, T_codes) for RVQ
    sample_rate: int             # original sample rate of the source
    frame_rate: float            # codes per second per codebook
    n_codebooks: int
    codebook_size: int
    raw_bits_per_second: Optional[float] = None
    meta: dict = field(default_factory=dict)

    def num_tokens(self) -> int:
        return int(self.codes.size)
